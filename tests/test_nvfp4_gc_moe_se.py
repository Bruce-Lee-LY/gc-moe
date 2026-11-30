"""Compare fused MXFP8 shared experts in NVFP4 GC and NVFP4 Mega MoE."""

from unittest.mock import patch
from weakref import ref

import torch
import torch.distributed as dist

if __package__:
    from .test_nvfp4_gc_moe import _stage_shared, capture, main
else:
    from test_nvfp4_gc_moe import _stage_shared, capture, main

import gc_moe
from gc_moe.jit_kernels.impls import sm100_nvfp4_nvfp4_gc_moe as jit
from gc_moe.runtime import nvfp4_gc_moe as runtime


def check_shared_intermediate_128(device):
    """Check 4D routed W2, shared scale layouts and captured weight lifetimes."""
    h, i, tokens = 256, 128, 3
    world = dist.get_world_size()
    buf = gc_moe.get_symm_buffer_for_gc_moe_nvfp4(dist.group.WORLD, world, tokens, 1, h, i, 1)
    owner = runtime.get_context(num_ranks=world)
    address = buf.buffer.data_ptr()
    try:
        def routed(rows, k, gsf_shape):
            return (torch.zeros(1, rows, k // 2, dtype=torch.int8, device=device),
                    torch.full((1, rows, k // 64), 0x38383838, dtype=torch.int32, device=device),
                    torch.ones(gsf_shape, device=device))

        idx = torch.arange(i, device=device)
        rows = torch.arange(h, device=device)
        rank = dist.get_rank()
        peer = (rank + 1) % world
        gate_up = routed(2 * i, h, (1, 2))
        down_proj = routed(h, i, (1,))
        # Each gate sums 24 inputs. Alternate K16 groups produce 24*x or
        # 48*x. With up=0 the OAI SwiGLU preserves these values in FP32.
        double_gate = (idx // 16) % 2 == 1
        gate_up[0][0, :i, :12] = torch.where(double_gate, 0x44, 0x22).to(torch.int8)[:, None]
        # Each W2 row selects one E2M1 nibble. The two output halves have
        # opposite signs, and the expert's global scale identifies its rank.
        cols = rows % i
        codes = torch.where(rows < i, 2, 10)
        down_proj[0][0, rows, cols // 2] = (codes << (4 * (cols % 2))).to(torch.int8)
        down_proj[2].fill_(rank + 1)
        routed_w = gc_moe.transform_weights_for_gc_moe_nvfp4(gate_up, down_proj)
        assert routed_w[1][0].shape == (1, i // 128, h, 64)
        w1 = torch.zeros(2 * i, h, device=device)
        w1[idx, idx], w1[i + idx, idx] = 32, 1
        w2 = torch.zeros(h, i, device=device)
        w2[rows, rows % i] = 1
        w1, w2 = w1.to(torch.float8_e4m3fn), w2.to(torch.float8_e4m3fn)
        x = torch.tensor([1, 2, 1], device=device).view(tokens, 1)
        buf.x[:tokens].fill_(0x22)  # Two E2M1 ones per packed byte.
        buf.x_sf[:tokens].fill_(0x38383838)  # Four E4M3 ones.
        buf.x_gsf[:tokens].copy_(x.flatten())
        buf.topk_weights[:tokens].fill_(1)
        buf.topk_idx[:tokens].fill_(-1)
        routed_expected = (x * torch.where(double_gate[cols], 48, 24)
                           * torch.where(rows < i, 1, -1) * (peer + 1))
        _, shared_m = gc_moe.get_block_m_for_gc_moe_nvfp4(world, world, buf.num_max_tokens_per_rank, tokens, 1)
        _stage_shared(buf, x.expand(tokens, h).to(torch.float8_e4m3fn),
                      torch.full((tokens, h // 128), 0x7f7f7f7f, device=device, dtype=torch.int32), shared_m)
        for recipe in ((1, 1, 32), (1, 128, 128)):
            if recipe[2] == 128:
                producer = torch.cuda.Stream(device=device)
                with torch.cuda.stream(producer):
                    sf1 = torch.tensor([[127, 0, 127, 0], [126, 0, 126, 0]], device=device, dtype=torch.uint8)[:, ::2]
                    sf2 = torch.tensor([[126, 0], [127, 0]], device=device, dtype=torch.uint8)[:, :1]
                torch.cuda.current_stream(device).wait_stream(producer)
                down = torch.where(rows < i, 0.5, 1.0)
            else:
                sf1 = torch.full((2 * i, h // 128), 0x7f7f7f7f, device=device, dtype=torch.int32)
                sf1[i:].fill_(0x7e7e7e7e)
                down = torch.where(rows % 3 == 0, 0.5, 1.0)
                sf2 = torch.where(rows % 3 == 0, 0x7e7e7e7e, 0x7f7f7f7f).to(torch.int32).view(h, 1)
            if recipe[2] == 32:
                shared_w = gc_moe.transform_weights_for_gc_moe_nvfp4((w1, sf1), (w2, sf2))
                assert shared_w[1][1].stride() == (1, h)
            else:
                assert not sf1.is_contiguous() and not sf2.is_contiguous()
                recorded = set()
                record_stream = torch.Tensor.record_stream

                def track_stream(tensor, stream):
                    if stream == torch.cuda.current_stream(device):
                        recorded.add(id(tensor))
                    return record_stream(tensor, stream)

                with patch.object(torch.Tensor, 'record_stream', track_stream):
                    shared_w = gc_moe.transform_weights_for_gc_moe_nvfp4(
                        (w1, sf1), (w2, sf2), 'swiglu_oai')
                assert {id(sf1), id(sf2)} <= recorded
                del sf1, sf2
                assert shared_w[1][1].numel() == 2
            expected = (32 * x * (1 + 0.5 * x) * down).to(torch.bfloat16)

            def launch(y, weights=routed_w):
                gc_moe.nvfp4_nvfp4_gc_moe(y, *weights, buf, *shared_w,
                                          activation='swiglu_oai', shared_recipe=recipe)

            outputs = [torch.empty_like(expected) for _ in range(4)]
            if recipe[2] == 32:
                with patch.object(owner, 'launch', wraps=owner.launch) as run:
                    launch(outputs[0][:0])
                binaries, _ = run.call_args.args
                assert [binary.role for binary in binaries] == [1, 2, 3]
            with patch.object(runtime, '_MAX_CACHED_GRAPHS', 2):
                launch(outputs[0])
                with patch.object(jit, '_compiler_identity', side_effect=AssertionError('unexpected warm JIT lookup')):
                    graph = capture(lambda: launch(outputs[0]))
                    for y in outputs[1:]:
                        launch(y)
                    assert sum(key[0] == address for key in owner.graphs) <= 2
                    outputs[0].zero_()
                    graph.replay()
                    for y in outputs:
                        torch.testing.assert_close(y, expected, rtol=0, atol=0)
                    buf.topk_idx[:tokens].fill_(peer)
                    fused_expected = (expected.float() + routed_expected).to(torch.bfloat16)
                    launch(outputs[1])
                    graph.replay()
                    torch.testing.assert_close(outputs[1], fused_expected, rtol=0, atol=0)
                    torch.testing.assert_close(outputs[0], fused_expected, rtol=0, atol=0)
                    buf.topk_idx[:tokens].fill_(-1)
                    del graph

            old_scales = []
            for _ in range(3):
                gsf = routed_w[0][2].clone()
                launch(outputs[0], ((*routed_w[0][:2], gsf), routed_w[1]))
                old_scales.append(ref(gsf))
            del gsf
            buf.release_cached_weights()
            assert all(scale() is None for scale in old_scales)
            assert buf.buffer.data_ptr() == address and all(key[0] != address for key in owner.graphs)
            launch(outputs[0])
            torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize(device)
        buf.destroy()
    assert all(key[0] != address for key in owner.graphs)


if __name__ == '__main__':
    main(shared=True, shared_boundary_check=check_shared_intermediate_128)
