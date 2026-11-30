"""Compare NVFP4 MoE backends from the same BF16 weights, activations and routes."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist

import gc_moe


DECODE_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
QUANT_ROWS = 1024
GC = 'nvfp4_nvfp4_gc_moe'
MEGA = 'nvfp4_nvfp4_mega_moe'
FLASHINFER = 'flashinfer_nvfp4_megamoe'


# Defaults for running the Python tests directly, also used by MiniMax readiness.
MINIMAX_M31_FLASH = dict(hidden=6144, intermediate_hidden=3072, num_experts=128, num_topk=4,
                         shared_weight_gran_k=32, activation='swiglu_oai', activation_alpha=1.702,
                         activation_clamp=7.0, routed_scaling_factor=2.0)


def _model_preset(args):
    # Match the effective model settings. Shared-weight granularity has no
    # effect on a routed-only run.
    glm = dict(hidden=6144, intermediate_hidden=2048, num_experts=256, num_topk=8,
               shared_weight_gran_k=128, activation='swiglu', activation_alpha=1.0,
               activation_clamp=10.0, routed_scaling_factor=1.0)
    for name, preset in (('minimax-m3.1-flash', MINIMAX_M31_FLASH), ('glm5.2', glm)):
        if all(getattr(args, key) == value for key, value in preset.items()
               if args.shared or key != 'shared_weight_gran_k'):
            return name
    return None


def make_parser(shared, description):
    parser = argparse.ArgumentParser(description=description)
    if not shared:
        parser.add_argument('--mega-only', action='store_true',
                            help='Run the GC/Mega independent-gate/up-scale regression without FlashInfer')
    parser.add_argument('--model-name', help='Free-form model_label in the report; model_preset is inferred from the parameters')
    parser.add_argument('--hidden', type=int)
    parser.add_argument('--intermediate-hidden', type=int)
    parser.add_argument('--num-experts', type=int)
    parser.add_argument('--num-topk', type=int)
    parser.add_argument('--num-shared-experts', type=int)
    parser.add_argument('--shared-weight-gran-k', type=int, choices=(32, 128))
    parser.add_argument('--activation', choices=('swiglu', 'swiglu_oai'))
    parser.add_argument('--activation-alpha', type=float)
    parser.add_argument('--activation-clamp', type=float)
    parser.add_argument('--fast-math', type=int, choices=(0, 1), default=1)
    parser.add_argument('--routed-scaling-factor', type=float)
    parser.add_argument('--activation-gsf-multiplier', type=float, default=1.0)
    parser.add_argument('--weight-gsf-multiplier', type=float, default=1.0)
    parser.add_argument('--num-tokens-per-rank-list', default=','.join(map(str, DECODE_TOKENS)))
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=256)
    parser.add_argument('--seed', type=int, default=4803)
    parser.add_argument('--cosine-threshold', type=float, default=0.999, help='Minimum cosine for GC versus DeepGEMM Mega')
    parser.add_argument('--relative-l2-threshold', type=float, default=0.045,
                        help='Maximum relative L2 for GC versus DeepGEMM Mega')
    parser.add_argument('--output-json', type=Path)
    parser.set_defaults(shared=shared, num_shared_experts=int(shared), **MINIMAX_M31_FLASH)
    return parser


def validate_args(args):
    if args.num_shared_experts != int(args.shared):
        raise ValueError('routed entry requires zero shared experts and fused entry requires one')
    if args.num_max_tokens_per_rank <= 0:
        raise ValueError('token capacity must be positive')
    if args.hidden <= 0 or args.intermediate_hidden <= 0 or args.hidden % 256 or args.intermediate_hidden % 256:
        raise ValueError('the paired GC/Mega tests require positive H and I multiples of 256')
    if not 0 < args.num_topk <= args.num_experts:
        raise ValueError('invalid expert count or top-k')
    if not all(math.isfinite(x) and x > 0 for x in (
            args.activation_gsf_multiplier, args.weight_gsf_multiplier,
            args.routed_scaling_factor)):
        raise ValueError('the calibration and routed scaling multipliers must be finite and positive')
    if not -1 <= args.cosine_threshold <= 1:
        raise ValueError('cosine threshold must be in [-1, 1]')
    if not math.isfinite(args.relative_l2_threshold) or args.relative_l2_threshold < 0:
        raise ValueError('relative L2 threshold must be finite and nonnegative')
    return args


def test_report_preset_uses_effective_parameters():
    flash_args = ['--hidden', '6144', '--intermediate-hidden', '3072', '--num-experts', '128',
                  '--num-topk', '4', '--shared-weight-gran-k', '32', '--activation', 'swiglu_oai',
                  '--activation-alpha', '1.702', '--activation-clamp', '7', '--routed-scaling-factor', '2']
    for shared in (False, True):
        parse = make_parser(shared, '').parse_args
        flash = parse(flash_args + ['--num-shared-experts', str(int(shared))])
        assert parse([]) == flash
        assert _model_preset(flash) == 'minimax-m3.1-flash'
        assert _model_preset(parse(['--model-name', 'glm5.2'])) == 'minimax-m3.1-flash'
        assert _model_preset(parse(['--num-topk', '2', '--model-name', 'custom'])) is None
        assert _model_preset(parse(['--num-experts', '256'])) is None
        glm_args = ['--hidden', '6144', '--intermediate-hidden', '2048', '--num-experts', '256',
                    '--num-topk', '8', '--activation', 'swiglu', '--activation-alpha', '1',
                    '--activation-clamp', '10', '--routed-scaling-factor', '1']
        assert _model_preset(parse(glm_args)) == (None if shared else 'glm5.2')
        assert _model_preset(parse(glm_args + ['--shared-weight-gran-k', '128'])) == 'glm5.2'


def test_block_m_query_with_shared(monkeypatch):
    monkeypatch.delenv('GC_MOE_NVFP4_ROUTED_M', raising=False)
    monkeypatch.delenv('GC_MOE_NVFP4_SHARED_M', raising=False)
    for tokens, expected in ((0, (16, 16)), (16, (16, 16)), (17, (16, 32)),
                             (32, (16, 32)), (33, (16, 64)), (64, (32, 64)),
                             (65, (32, 128)), (128, (64, 128)), (129, (64, 128)),
                             (256, (96, 128))):
        assert gc_moe.get_block_m_for_gc_moe_nvfp4(8, 128, 256, tokens, 4) == expected

    monkeypatch.setenv('GC_MOE_NVFP4_ROUTED_M', '96')
    monkeypatch.setenv('GC_MOE_NVFP4_SHARED_M', '32')
    assert gc_moe.get_block_m_for_gc_moe_nvfp4(8, 128, 256, 64, 4) == (96, 32)


def test_dispatch_launch_order():
    from gc_moe.runtime.nvfp4_gc_moe import uses_dispatch_launch_order

    # The JIT knows the shared placement before it builds the per-role binaries.
    for shared_on_dispatch in (False, True):
        for role in (1, 4, 2, 3):
            assert not uses_dispatch_launch_order(False, role, shared_on_dispatch)
        gated_roles = [role for role in (1, 4, 2, 3)
                       if uses_dispatch_launch_order(True, role, shared_on_dispatch)]
        assert gated_roles == ([2] if shared_on_dispatch else [4, 2])


def test_shared_weight_cache_policies(monkeypatch):
    from gc_moe.jit_kernels.heuristics.nvfp4_gc_moe import get_l2_policies
    from gc_moe.layout.nvfp4_gc_moe import SHARED_M_TILES
    from gc_moe.ptx.ld_st import EVICT_FIRST, EVICT_LAST, EVICT_NORMAL

    monkeypatch.delenv('GC_MOE_NVFP4_L2_POLICY', raising=False)
    tile = min(SHARED_M_TILES)
    for tokens in (1, tile):
        assert get_l2_policies(tokens, 4, 16, tile, tile, True)[2:4] == (EVICT_FIRST, EVICT_LAST)
    assert get_l2_policies(tile + 1, 4, 16, tile, tile, True)[2:4] == (EVICT_NORMAL, EVICT_NORMAL)

    monkeypatch.setenv('GC_MOE_NVFP4_L2_POLICY', 'NFLF')
    assert get_l2_policies(1, 4, 16, tile, tile, True) == (
        EVICT_NORMAL, EVICT_FIRST, EVICT_LAST, EVICT_LAST, EVICT_FIRST)


def test_peer_parameter_layout():
    import ctypes

    from gc_moe.jit_kernels.impls.sm100_nvfp4_nvfp4_gc_moe import _SymBufferValue
    from gc_moe.layout import nvfp4_gc_moe as layout

    word_bytes = ctypes.sizeof(ctypes.c_uint64)
    assert _SymBufferValue.l1_encoded_sf.offset == layout.W1_SF_PARAM_WORD * word_bytes
    assert _SymBufferValue.l2_encoded_sf.offset == layout.W2_SF_PARAM_WORD * word_bytes
    assert _SymBufferValue.cache_policies.offset == layout.L2_POLICY_WORD * word_bytes
    assert _SymBufferValue.cache_policies.size == layout.L2_POLICY_COUNT * word_bytes
    assert _SymBufferValue.shared_w1_sf.offset == layout.SHARED_W1_SF_WORD * word_bytes
    assert _SymBufferValue.shared_w2_sf.offset == layout.SHARED_W2_SF_WORD * word_bytes
    assert ctypes.sizeof(_SymBufferValue) == layout.PEER_PARAM_WORDS * word_bytes


def test_scale_workspace_capacity():
    from gc_moe.jit_kernels.heuristics.nvfp4_gc_moe import get_ring_tokens
    from gc_moe.layout.nvfp4_gc_moe import (
        CANDIDATE_BLOCK_M, SHARED_M_TILES, NVFP4GCBufferLayout, align, ceil_div,
    )

    capacity = 1920
    ring, sf_ring = get_ring_tokens(8, 128, capacity, 4, 6144, 3072, 148)
    layout = NVFP4GCBufferLayout(8, 128, capacity, 4, 6144, 3072, ring, sf_ring, 1)
    views = layout.views
    shared_sf_rows = views['shared_l1_acts_sf'].shape[0]
    for tokens, sf_rows, tiles in ((ring, sf_ring, CANDIDATE_BLOCK_M),
                                   (capacity, shared_sf_rows, SHARED_M_TILES)):
        assert sf_rows == max(ceil_div(tokens, tile) * align(tile, 128) for tile in tiles)
    assert views['shared_l2_acts_sf'].shape[0] == shared_sf_rows
    assert layout.max_shared_blocks == ceil_div(capacity, min(SHARED_M_TILES))
    combine = views['combine_tokens']
    assert layout.nbytes == combine.offset + combine.nbytes


def initialize_distributed():
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError(f'SM100/SM103 hardware required, got {capability}')
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=10))
    return device


def check_mega_block_scales(dg, device):
    # Older builds export the same transform but require expanded int32 scales.
    w1 = torch.empty(256, 128, dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.empty(128, 128, dtype=w1.dtype, device=device)
    sf1 = torch.empty(2, 1, dtype=torch.uint8, device=device)
    sf2 = torch.empty(1, 1, dtype=torch.uint8, device=device)
    message = ('GLM-style 128x128 shared scales require native UE8M0 support in '
               f'DeepGEMM ({dg.__file__}). Build revision 3f3625d or a compatible revision.')
    try:
        p1, p2 = dg.transform_shared_weights_for_mega_moe_nvfp4((w1, sf1), (w2, sf2))
    except torch.OutOfMemoryError:
        raise
    except (AssertionError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f'{message} Transform raised {exc!r}') from exc
    for prepared, source in ((p1[1], sf1), (p2[1], sf2)):
        if (prepared.dtype != source.dtype or prepared.shape != source.shape or
                prepared.data_ptr() != source.data_ptr()):
            raise RuntimeError(message)


def load_backends(shared, shared_weight_gran_k, device):
    os.environ.setdefault('DG_PRINT_CONFIGS', '0')
    import deep_gemm
    from deep_gemm.utils import math as quant

    required = ('nvfp4_nvfp4_mega_moe', 'get_symm_buffer_for_mega_moe_nvfp4',
                'transform_weights_for_mega_moe_nvfp4')
    if shared:
        required += ('transform_shared_weights_for_mega_moe_nvfp4',)
    missing = [name for name in required if not callable(getattr(deep_gemm, name, None))]
    if missing:
        raise RuntimeError(f'DeepGEMM {deep_gemm.__file__} is missing NVFP4 APIs {missing}. '
                           'Build the NVFP4 comparison backend, e.g. revision 3f3625d.')
    if shared and shared_weight_gran_k == 128:
        check_mega_block_scales(deep_gemm, device)
    return deep_gemm, quant


def _mega_routed_scale(dg, weight, width):
    payload, scale, gsf = weight
    e, n, _ = payload.shape
    packed = dg.transform_sf_into_required_layout(scale, n, width, (1, 16), e)
    return payload, packed, gsf


def _mega_shared_scale(weight):
    payload, scale = weight
    if scale.dtype == torch.uint8:
        return weight
    packed = scale.transpose(-1, -2).contiguous().transpose(-1, -2)
    return payload, packed


def _nvfp4_activations(quant, values, gsf_multiplier):
    if gsf_multiplier == 1.0:
        return quant.per_token_cast_to_nvfp4(values, gran_k=16, use_packed_ue4m3=True)
    # Match the per-token Torch quantizer with an explicit calibration of the
    # FP32 dequant GSF before computing the SF bytes and E2M1 nibbles.
    m, k = values.shape
    groups = values.float().view(m, k // 16, 16)
    block_amax = groups.abs().amax(dim=-1)
    gsf = quant.nvfp4_global_scale(block_amax.amax(dim=-1)) * gsf_multiplier
    sf, codes = quant.cast_to_ue4m3_nearest((block_amax / 6.0) / gsf[:, None])
    scaled = (groups * ((1.0 / gsf[:, None]) / sf).unsqueeze(-1)).clamp(-6.0, 6.0)
    pair = quant._quantize_to_fp4_e2m1_nearest(scaled).view(m, k // 2, 2)
    packed = (pair[..., 0] & 0x0F) | ((pair[..., 1] & 0x0F) << 4)
    return packed, quant.pack_ue4m3_to_int(codes), gsf


def _routed_source(rows, width, amplitudes, device, generator):
    return [torch.randn((rows, width), dtype=torch.bfloat16, device=device, generator=generator)
            .mul_(amplitude / math.sqrt(width)) for amplitude in amplitudes]


def _shared_source(rows, width, device, generator):
    for start in range(0, rows, QUANT_ROWS):
        size = min(QUANT_ROWS, rows - start)
        values = torch.randn((size, width), dtype=torch.bfloat16, device=device, generator=generator)
        yield start, values.mul_(1.0 / math.sqrt(width))


def _bf16_expert(x, gate_w, up_w, down_w, args):
    x = x.float()
    gate, up = x @ gate_w.float().T, x @ up_w.float().T
    if args.activation_clamp is not None:
        # Standard SwiGLU clamps both ends of the gate. OAI only clamps its upper end.
        lower = None if args.activation == 'swiglu_oai' else -args.activation_clamp
        gate = gate.clamp(min=lower, max=args.activation_clamp)
        up = up.clamp(-args.activation_clamp, args.activation_clamp)
    if args.activation == 'swiglu_oai':
        mid = gate * torch.sigmoid(args.activation_alpha * gate) * (up + 1)
    else:
        mid = gate * torch.sigmoid(gate) * up
    return mid @ down_w.float().T


def test_bf16_expert_gate_clamp():
    x = torch.ones((1, 1), dtype=torch.bfloat16)
    gate = torch.tensor([[-4.0], [4.0]], dtype=x.dtype)
    up = torch.tensor([[3.0], [-3.0]], dtype=x.dtype)
    down = torch.eye(2, dtype=x.dtype)
    args = argparse.Namespace(activation='swiglu', activation_clamp=1.0, activation_alpha=1.702)
    expected = torch.nn.functional.silu(torch.tensor([[-1.0, 1.0]])) * torch.tensor([[1.0, -1.0]])
    torch.testing.assert_close(_bf16_expert(x, gate, up, down, args), expected)

    args.activation = 'swiglu_oai'
    oai_gate = torch.tensor([[-4.0, 1.0]])
    expected = oai_gate * torch.sigmoid(args.activation_alpha * oai_gate) * torch.tensor([[2.0, 0.0]])
    torch.testing.assert_close(_bf16_expert(x, gate, up, down, args), expected)


def _routed_weights(quant, experts, rows, width, projection_scales, multiplier, device, generator,
                    *, flashinfer_fc1=False):
    """Quantize each BF16 projection with native GSFs and optionally a shared FC1 GSF."""
    projection_rows = rows // len(projection_scales)
    data = torch.empty((experts, rows, width // 2), dtype=torch.int8, device=device)
    sf = torch.empty((experts, rows, width // 64), dtype=torch.int32, device=device)
    gsf = torch.empty((experts, len(projection_scales)), dtype=torch.float32, device=device)
    flash = None
    if flashinfer_fc1:
        flash = (torch.empty_like(data), torch.empty_like(sf),
                 torch.empty(experts, dtype=torch.float32, device=device))

    def quantize_into(values, global_scale, payload, scales):
        for start in range(0, projection_rows, QUANT_ROWS):
            end = min(start + QUANT_ROWS, projection_rows)
            q, block_sf = quant.per_block_cast_to_nvfp4(
                values[start:end], gran_k=16, use_packed_ue4m3=True, weight_gsf=global_scale)
            payload[start:end].copy_(q)
            scales[start:end].copy_(block_sf)

    for expert in range(experts):
        projections = _routed_source(projection_rows, width, projection_scales, device, generator)
        peaks = torch.stack([values.abs().amax() for values in projections])
        gsf[expert].copy_(quant.nvfp4_global_scale(peaks) * multiplier)
        if flash is not None:
            flash[2][expert].copy_(quant.nvfp4_global_scale(peaks.max()) * multiplier)
        for i, values in enumerate(projections):
            rows_i = slice(i * projection_rows, (i + 1) * projection_rows)
            quantize_into(values, gsf[expert, i], data[expert, rows_i], sf[expert, rows_i])
            if flash is not None:
                quantize_into(values, flash[2][expert], flash[0][expert, rows_i], flash[1][expert, rows_i])
        del projections, values
    return (data, sf, gsf if len(projection_scales) > 1 else gsf.squeeze(-1)), flash


def _shared_weights(quant, rows, width, device, generator, gran_k):
    data = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
    block = gran_k == 128
    sf = torch.empty((rows // 128 if block else rows, width // 128),
                     dtype=torch.uint8 if block else torch.int32, device=device)
    for start, values in _shared_source(rows, width, device, generator):
        end = start + values.size(0)
        if gran_k == 128:
            q, block_sf = quant.per_block_cast_to_fp8(values, use_ue8m0=True, gran_k=128)
            sf[start // 128:end // 128].copy_(block_sf.view(torch.int32) >> 23)
        else:
            q, scales = quant.per_token_cast_to_fp8(
                values, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True,
            )
            sf[start:end].copy_(scales)
        data[start:end].copy_(q)
    return data, sf


def _stage_shared(buf, data, sf, block_m):
    """Stage the shared FP8 rows and packed K32 scales in this backend's M tile layout."""
    tokens = data.size(0)
    buf.shared_l1_acts[:tokens].copy_(data)
    t = torch.arange(tokens, device=data.device)
    row = t % block_m
    sf_block_m = (block_m + 127) // 128 * 128
    transposed = (t // block_m * sf_block_m + row // 128 * 128 +
                  row % 32 * 4 + row % 128 // 32)
    active_rows = (tokens + block_m - 1) // block_m * sf_block_m
    buf.shared_l1_acts_sf[:active_rows].zero_()
    buf.shared_l1_acts_sf[transposed] = sf


class FlashInferRouted:
    """NVFP4 MegaMoE using prequantized weights and pre-staged inputs."""

    def __init__(self, args, device, w1, w2):
        from flashinfer.moe_ep import (
            BootstrapConfig, FleetParams, MegaConfig, MoEEpLayer, MoEEpTensors,
            MoEWeightPack, Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        )

        self.tensor_type = MoEEpTensors
        p1, sf1, g1 = w1
        p2, sf2, g2 = w2
        weights = MoEWeightPack(
            w13=p1.view(torch.uint8), w2=p2.view(torch.uint8),
            w13_scale=sf1.view(torch.float8_e4m3fn), w2_scale=sf2.view(torch.float8_e4m3fn))
        oai = args.activation == 'swiglu_oai'
        # GC/Mega multiply the SwiGLU result by 16 during K16 quantization
        # and compensate by 1/16 on the down projection.
        config = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=args.intermediate_hidden, top_k=args.num_topk,
            activation='swiglu', gate_up_clamp=args.activation_clamp,
            swiglu_alpha=args.activation_alpha if oai else None,
            swiglu_beta=1.0 if oai else None, fast_math=bool(args.fast_math),
            enable_fc1_activation_per_token_scale=True, combine_dtype='bf16',
            fc1_alpha=g1, fc2_alpha=g2 / 16,
            fc1_norm_const=torch.full_like(g2, 16))
        self.layer = MoEEpLayer(
            bootstrap=BootstrapConfig(world_size=dist.get_world_size(), rank=dist.get_rank(),
                                      device=device.index, process_group=dist.group.WORLD),
            fleet_params=FleetParams(num_experts=args.num_experts, max_tokens_per_rank=args.num_max_tokens_per_rank,
                                     token_hidden_size=args.hidden),
            weights=weights, backend=MegaConfig(megakernel=config, quantize_input=False))

    def stage(self, q, sf, gsf, ids, scores):
        batch = self.tensor_type(hidden_states=q.view(torch.uint8), scales=sf.contiguous().view(torch.float8_e4m3fn),
                                 fc1_activation_per_token_scale=gsf, topk_ids=ids.to(torch.int32), topk_weights=scores)
        self.layer.stage_inputs(batch)

    def run(self):
        return self.layer.compute_staged(output=None)


class Comparison:
    """Prepare each backend from the same BF16 projections and token stream."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.dg, self.quant = load_backends(args.shared, args.shared_weight_gran_k, device)
        if args.num_experts % self.world:
            raise ValueError('num_experts must divide across ranks')
        self.local_experts = args.num_experts // self.world
        h, i, e = args.hidden, args.intermediate_hidden, self.local_experts
        gen = torch.Generator(device=device).manual_seed(args.seed + self.rank * 997)

        use_flashinfer = not args.shared and not args.mega_only
        self.w1_source_state = gen.get_state()
        w1, flash_w1 = _routed_weights(self.quant, e, 2 * i, h, (1.0, 0.75),
                                       args.weight_gsf_multiplier, device, gen, flashinfer_fc1=use_flashinfer)
        self.w2_source_state = gen.get_state()
        w2, _ = _routed_weights(self.quant, e, h, i, (1.0,), args.weight_gsf_multiplier, device, gen)
        if torch.equal(w1[2][:, 0], w1[2][:, 1]):
            raise AssertionError('fixture must exercise independent gate and up global scales')
        self.flashinfer = FlashInferRouted(args, device, flash_w1, w2) if use_flashinfer else None
        w1, w2 = _mega_routed_scale(self.dg, w1, h), _mega_routed_scale(self.dg, w2, i)
        del flash_w1
        self.gc_w = gc_moe.transform_weights_for_gc_moe_nvfp4(w1, w2, args.activation)
        self.mega_w = self.dg.transform_weights_for_mega_moe_nvfp4(w1, w2)
        del w1, w2
        self.gc_shared = self.mega_shared = (None, None)
        self.shared_recipe = (1, 128, 128) if args.shared and args.shared_weight_gran_k == 128 else (1, 1, 32)
        if args.shared:
            self.shared_source_state = gen.get_state()
            s1 = _shared_weights(self.quant, 2 * i, h, device, gen, args.shared_weight_gran_k)
            s2 = _shared_weights(self.quant, h, i, device, gen, args.shared_weight_gran_k)
            s1, s2 = _mega_shared_scale(s1), _mega_shared_scale(s2)
            self.gc_shared = gc_moe.transform_weights_for_gc_moe_nvfp4(s1, s2, args.activation)
            self.mega_shared = self.dg.transform_shared_weights_for_mega_moe_nvfp4(s1, s2)
            if args.shared_weight_gran_k == 128:
                for original, gc, mega in zip((s1, s2), self.gc_shared, self.mega_shared):
                    assert gc[1].data_ptr() == mega[1].data_ptr() == original[1].data_ptr()
                    assert gc[1].shape == mega[1].shape == original[1].shape

        common = (dist.group.WORLD, args.num_experts, args.num_max_tokens_per_rank,
                  args.num_topk, h, i)
        self.gc = gc_moe.get_symm_buffer_for_gc_moe_nvfp4(
            *common, args.num_shared_experts, 'fp4xfp4', args.activation)
        self.mega = self.dg.get_symm_buffer_for_mega_moe_nvfp4(
            *common, activation=args.activation, num_shared_experts=args.num_shared_experts)
        self.activation = dict(activation=args.activation, activation_alpha=args.activation_alpha,
                               activation_clamp=args.activation_clamp, fast_math=bool(args.fast_math))

    def source(self, tokens, variant, masked):
        args = self.args
        gen = torch.Generator(device=self.device).manual_seed(args.seed + self.rank * 491 + variant * 37)
        features = torch.randn((tokens, args.hidden), dtype=torch.bfloat16,
                               device=self.device, generator=gen)
        magnitudes = torch.rand((tokens, 1), dtype=torch.float32, device=self.device, generator=gen)
        features = (features * (0.5 + magnitudes)).to(torch.bfloat16)
        logits = torch.randn((tokens, args.num_experts), device=self.device, generator=gen)
        scores, ids = logits.topk(args.num_topk, dim=-1)
        weights = scores.softmax(dim=-1) * args.routed_scaling_factor
        if masked:
            ids[::7, -1] = -1
        return features, ids, weights

    def bf16_references(self, requests):
        """Compute unquantized outputs for all requested inputs in one streamed weight pass."""
        args, device = self.args, self.device
        sizes = [case[self.rank] for case, _, _ in requests]
        counts = [sum(case[r] for case, _, _ in requests) for r in range(self.world)]
        if not max(counts):
            return [torch.empty((0, args.hidden), dtype=torch.bfloat16, device=device) for _ in requests]

        batches = [self.source(n, variant, masked) for n, (_, variant, masked) in zip(sizes, requests)]
        local_x, ids, scores = [torch.cat(column) for column in zip(*batches)]
        del batches

        def gather(tensor):
            padded = tensor.new_zeros((max(counts), *tensor.shape[1:]))
            padded[:tensor.size(0)].copy_(tensor)
            peers = [torch.empty_like(padded) for _ in counts]
            dist.all_gather(peers, padded)
            return torch.cat([peer[:n] for peer, n in zip(peers, counts)])

        all_x, all_ids, all_scores = map(gather, (local_x, ids, scores))
        total = torch.zeros_like(all_x, dtype=torch.float32)
        h, i = args.hidden, args.intermediate_hidden
        gate_gen = torch.Generator(device=device).set_state(self.w1_source_state)
        down_gen = torch.Generator(device=device).set_state(self.w2_source_state)
        for expert in range(self.local_experts):
            gate, up = _routed_source(i, h, (1.0, 0.75), device, gate_gen)
            down, = _routed_source(h, i, (1.0,), device, down_gen)
            rows, slots = (all_ids == self.rank * self.local_experts + expert).nonzero(as_tuple=True)
            if rows.numel():
                y = _bf16_expert(all_x[rows], gate, up, down, args)
                total.index_add_(0, rows, y * all_scores[rows, slots, None])
        dist.all_reduce(total)
        local = total.narrow(0, sum(counts[:self.rank]), counts[self.rank])
        if args.shared and local_x.size(0):
            gen = torch.Generator(device=device).set_state(self.shared_source_state)
            w1 = torch.cat([v for _, v in _shared_source(2*i, h, device, gen)])
            w2 = torch.cat([v for _, v in _shared_source(h, i, device, gen)])
            gate, up = w1.chunk(2)
            local.add_(_bf16_expert(local_x, gate, up, w2, args))
        return local.to(torch.bfloat16).split(sizes)

    def stage(self, tokens, variant=0, *, masked, activation_gsf_multiplier=None):
        args = self.args
        features, ids, weights = self.source(tokens, variant, masked)
        if not tokens:
            if self.flashinfer is not None:
                self.flashinfer.stage(self.gc.x[:0], self.gc.x_sf[:0], self.gc.x_gsf[:0],
                                      ids, weights)
            return ids

        multiplier = args.activation_gsf_multiplier if activation_gsf_multiplier is None else activation_gsf_multiplier
        q, sf, gsf = _nvfp4_activations(self.quant, features, multiplier)
        if self.flashinfer is not None:
            self.flashinfer.stage(q, sf, gsf, ids, weights)
        for buf in (self.gc, self.mega):
            buf.x[:tokens].copy_(q)
            buf.x_sf[:tokens].copy_(sf)
            buf.x_gsf[:tokens].copy_(gsf)
            buf.topk_idx[:tokens].copy_(ids)
            buf.topk_weights[:tokens].copy_(weights)

        if args.shared:
            sx, ss = self.quant.per_token_cast_to_fp8(
                features, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True,
            )
            _, gc_shared_m = gc_moe.get_block_m_for_gc_moe_nvfp4(
                self.world, args.num_experts, self.gc.num_max_tokens_per_rank, tokens, args.num_topk)
            mega_bm = self.dg.get_block_m_for_mega_moe_nvfp4(
                self.world, args.num_experts, self.mega.num_max_tokens_per_rank, tokens, args.num_topk)
            _stage_shared(self.gc, sx, ss, gc_shared_m)
            _stage_shared(self.mega, sx, ss, mega_bm)
        return ids

    def run_gc(self, y, stats=None):
        gc_moe.nvfp4_nvfp4_gc_moe(y, *self.gc_w, self.gc, *self.gc_shared,
                                 cumulative_local_expert_recv_stats=stats,
                                 shared_recipe=self.shared_recipe, **self.activation)

    def run_mega(self, y, stats=None, *, dense=False):
        self.dg.nvfp4_nvfp4_mega_moe(y, *self.mega_w, self.mega, *self.mega_shared,
                                   cumulative_local_expert_recv_stats=stats,
                                   assume_all_topk_valid=dense, **self.activation)

    def close(self):
        torch.cuda.synchronize(self.device)
        dist.barrier()
        self.gc.destroy()
        self.mega.destroy()
        if self.flashinfer is not None:
            self.flashinfer.layer.destroy()
        self.mega = None

    def metadata(self):
        return {
            'reference': 'unquantized BF16 source weights and activations, FP32 matmul/accumulation, BF16 output',
            'threshold_reference': MEGA,
            'cosine_threshold': self.args.cosine_threshold, 'relative_l2_threshold': self.args.relative_l2_threshold,
            'flashinfer_routed': self.flashinfer is not None,
            'w1_global_scale': 'per expert and projection',
            'flashinfer_w1_global_scale': 'per expert' if self.flashinfer is not None else None,
            'model_preset': _model_preset(self.args), 'model_label': self.args.model_name,
            'world_size': self.world,
            'cuda_capability': list(torch.cuda.get_device_capability(self.device)),
            'hidden': self.args.hidden, 'intermediate_hidden': self.args.intermediate_hidden,
            'experts': self.args.num_experts, 'topk': self.args.num_topk,
            'shared_experts': self.args.num_shared_experts, 'capacity': self.args.num_max_tokens_per_rank,
            'shared_weight_gran_k': self.args.shared_weight_gran_k if self.args.shared else None,
            'activation': self.activation, 'routed_scaling_factor': self.args.routed_scaling_factor,
            'activation_gsf_multiplier': self.args.activation_gsf_multiplier,
            'weight_gsf_multiplier': self.args.weight_gsf_multiplier,
            'deep_gemm': str(self.dg.__file__), 'torch_version': torch.__version__,
        }


def read_cases(args, world):
    if getattr(args, 'per_rank_tokens_list', ''):
        cases = [tuple(map(int, row.split(','))) for row in args.per_rank_tokens_list.split(';') if row]
    else:
        cases = [(int(t),) * world for t in args.num_tokens_per_rank_list.split(',') if t]
    if not cases or any(len(case) != world or min(case) < 0 or max(case) > args.num_max_tokens_per_rank
                        for case in cases):
        raise ValueError('token cases must contain exactly one count per rank, within capacity')
    return cases


def compare(y, baseline):
    if not y.numel():
        metrics = torch.tensor([0.0, 0.0, 0.0], device=y.device)
    else:
        a, b = y.float().flatten(), baseline.float().flatten()
        error = a - b
        na, nb = a.norm(), b.norm()
        cosine = torch.where(na + nb == 0, 1.0, (a @ b) / (na * nb).clamp_min(1e-30)).clamp(-1, 1)
        metrics = torch.stack((error.norm() / nb.clamp_min(1e-30), error.abs().max(), 1 - cosine))
        metrics = torch.nan_to_num(metrics, nan=torch.inf, posinf=torch.inf, neginf=torch.inf)
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    relative_l2, max_abs, cosine_loss = metrics.tolist()
    return {'relative_l2': relative_l2, 'max_abs': max_abs, 'min_cosine': 1 - cosine_loss}


def gc_mega_agree(metrics, args):
    return (all(math.isfinite(value) for value in metrics.values()) and
            metrics['min_cosine'] >= args.cosine_threshold and
            metrics['relative_l2'] <= args.relative_l2_threshold)


def write_json(path, report):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + '\n')


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def main(shared=False, shared_boundary_check=None):
    parser = make_parser(shared, __doc__)
    parser.add_argument('--case-category', choices=('default', 'boundary', 'asymmetric'), default='default')
    parser.add_argument('--per-rank-tokens-list', default='')
    args = validate_args(parser.parse_args())
    device = initialize_distributed()
    pair = None
    try:
        pair = Comparison(args, device)
        cases = read_cases(args, pair.world)
        report = dict(pair.metadata(), case_category=args.case_category,
                      graph_replay_reference='DeepGEMM Mega eager on the replay inputs', results=[])
        if args.case_category == 'boundary':
            y = torch.empty(args.hidden + 1, device=device, dtype=torch.bfloat16)[1:].view(1, args.hidden)
            try:
                pair.run_gc(y)
            except ValueError as exc:
                if 'y must be 16-byte aligned' not in str(exc):
                    raise
            else:
                raise AssertionError('accepted a contiguous output with a two-byte offset')
            report['unaligned_output_rejected'] = True
            if shared_boundary_check is not None:
                shared_boundary_check(device)
                report['shared_intermediate_128'] = True
        stats_gc = torch.zeros(pair.local_experts, device=device, dtype=torch.int32)
        stats_mega = torch.zeros_like(stats_gc)
        expected_gc = torch.zeros_like(stats_gc)
        expected_mega = torch.zeros_like(stats_mega)

        def expected_from(ids):
            cnt = torch.bincount(ids[ids >= 0], minlength=args.num_experts).to(torch.int32)
            dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
            return cnt.narrow(0, pair.rank * pair.local_experts, pair.local_experts)

        # Eager and replay use different sources. Changing activation GSF only affects quantization.
        requests = [(case, 2 * index + delta, True) for index, case in enumerate(cases) for delta in (0, 1)]
        dense_check = args.case_category == 'default'
        if dense_check:
            requests.append((cases[0], 0, False))
        refs = pair.bf16_references(requests)
        for index, case in enumerate(cases):
            tokens = case[pair.rank]
            gc_y = torch.empty((tokens, args.hidden), dtype=torch.bfloat16, device=device)
            mega_y = torch.empty_like(gc_y)
            if index == 0 and dense_check:
                pair.stage(tokens, masked=False)
                pair.run_gc(gc_y)
                pair.run_mega(mega_y, dense=True)
                report['dense_gc_vs_mega'] = compare(gc_y, mega_y)
                dense = {GC: compare(gc_y, refs[-1]), MEGA: compare(mega_y, refs[-1])}
                if pair.flashinfer is not None:
                    dense[FLASHINFER] = compare(pair.flashinfer.run(), refs[-1])
                report['dense_vs_bf16'] = dense
                report['dense_mega_vs_bf16'] = dense[MEGA]

            ids = pair.stage(tokens, 2 * index, masked=True)
            expected = expected_from(ids)
            pair.run_gc(gc_y, stats_gc)
            pair.run_mega(mega_y, stats_mega)
            eager_agreement = compare(gc_y, mega_y)
            eager = {GC: compare(gc_y, refs[2 * index]), MEGA: compare(mega_y, refs[2 * index])}
            if pair.flashinfer is not None:
                flash_y = pair.flashinfer.run()
                eager[FLASHINFER] = compare(flash_y, refs[2 * index])
                flash_graph = capture(pair.flashinfer.run)

            gc_graph = capture(lambda: pair.run_gc(gc_y, stats_gc))
            mega_graph = capture(lambda: pair.run_mega(mega_y, stats_mega))
            replay_multiplier = args.activation_gsf_multiplier * 1.125
            ids = pair.stage(tokens, 2 * index + 1, masked=True, activation_gsf_multiplier=replay_multiplier)
            replay_expected = expected_from(ids)
            gc_graph.replay()
            gc_graph.replay()
            # A fresh Mega eager launch independently checks GC's captured inputs.
            pair.run_mega(mega_y)
            replay_agreement = compare(gc_y, mega_y)
            mega_graph.replay()
            replay_vs_mega_replay = compare(gc_y, mega_y)
            target = refs[2 * index + 1]
            replay = {GC: compare(gc_y, target), MEGA: compare(mega_y, target)}
            if pair.flashinfer is not None:
                flash_graph.replay()
                replay[FLASHINFER] = compare(flash_y, target)
                del flash_graph
            del gc_graph, mega_graph

            expected_gc += expected + 2 * replay_expected
            expected_mega += expected + replay_expected
            counts_ok = (stats_gc == expected_gc).all() & (stats_mega == expected_mega).all()
            success = counts_ok.to(torch.int32)
            dist.all_reduce(success, op=dist.ReduceOp.MIN)
            results = {name: dict(eager=eager[name], graph_replay=replay[name]) for name in eager}
            record = dict(tokens_per_rank=list(case), eager=eager_agreement, graph_replay=replay_agreement,
                          graph_replay_vs_mega_replay=replay_vs_mega_replay,
                          vs_bf16=results, stats=bool(success.item()), replay_activation_gsf_multiplier=replay_multiplier)
            record['passed'] = (record['stats'] and gc_mega_agree(eager_agreement, args)
                                and gc_mega_agree(replay_agreement, args)
                                and gc_mega_agree(replay_vs_mega_replay, args))
            if index == 0 and dense_check:
                record['passed'] &= gc_mega_agree(report['dense_gc_vs_mega'], args)
            report['results'].append(record)
            if pair.rank == 0:
                print(f'{args.case_category} {case} {json.dumps(record)}', flush=True)

        if pair.rank == 0:
            write_json(args.output_json, report)
        if not all(row['passed'] for row in report['results']):
            raise AssertionError('GC versus DeepGEMM Mega accuracy or route statistics failed')
    finally:
        if pair is not None:
            pair.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
