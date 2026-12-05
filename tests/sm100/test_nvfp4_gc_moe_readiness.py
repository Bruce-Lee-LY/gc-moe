"""Eight-rank MiniMax M3.1 Flash NVFP4 routed readiness regression.

Run with torchrun --standalone --nproc-per-node=8 tests/sm100/test_nvfp4_gc_moe_readiness.py.
Use --mode eager for the control or --steps 1 for the first changed-input replay.
"""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

if __package__:
    from . import test_nvfp4_gc_moe as nvfp4
else:
    import test_nvfp4_gc_moe as nvfp4

import gc_moe
from gc_moe.layout.nvfp4_gc_moe import SIGNAL_OFFSETS


RANKS = 8
CAPACITY = 256
TOLERANCE = 0.125


def _weights(model, shared, quant, device, seed, rank):
    h, i = model.hidden, model.intermediate_hidden
    gen = torch.Generator(device=device).manual_seed(seed + rank * 104729)
    experts = model.num_experts // RANKS
    w1, _ = nvfp4._routed_weights(quant, experts, 2 * i, h, (1.0, 0.75), 1.0, device, gen)
    w2, _ = nvfp4._routed_weights(quant, experts, h, i, (1.0,), 1.0, device, gen)
    routed = gc_moe.transform_weights_for_gc_moe_nvfp4(w1, w2, model.activation)
    if not shared:
        return routed, ()
    # The shared expert has the same weights on every rank.
    gen.manual_seed(seed + 1)
    sw1 = nvfp4._shared_weights(quant, 2 * i, h, device, gen, model.shared_weight_gran_k)
    sw2 = nvfp4._shared_weights(quant, h, i, device, gen, model.shared_weight_gran_k)
    return routed, gc_moe.transform_weights_for_gc_moe_nvfp4(sw1, sw2, model.activation)


def _variant(model, shared, quant, device, tokens, seed, rank, variant):
    gen = torch.Generator(device=device).manual_seed(seed + variant * 1000003 + rank * 7919)
    x = torch.randn((tokens, model.hidden), device=device, dtype=torch.bfloat16, generator=gen)
    x.mul_(0.5 + variant).add_(0.25 if variant else -0.25)
    q, sf, gsf = nvfp4._nvfp4_activations(quant, x, 1.0)
    rows = torch.arange(tokens, device=device)[:, None]
    slots = torch.arange(model.num_topk, device=device)[None, :]
    # Keep every route on owner rank 0. Rotating the ordinary experts preserves
    # their total block count. Reserve the last two experts for one route per
    # source rank: A sends all eight to one expert; B splits them 7 and 1.
    # Both groups fit in a routed M tile, so B needs one more block than A.
    ordinary_experts = model.num_experts // RANKS - 2
    ids = (rows * 17 + slots + rank * 3 + variant * 5) % ordinary_experts
    ids[0, -1] = ordinary_experts + int(variant == 1 and rank == 0)
    scores = torch.rand(ids.shape, device=device, generator=gen) + 0.1
    scores = scores / scores.sum(dim=-1, keepdim=True) * model.routed_scaling_factor
    routed = dict(x=q, x_sf=sf, x_gsf=gsf, topk_idx=ids, topk_weights=scores)
    sx = quant.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True) if shared else ()
    return routed, sx


def _addresses(buf, weights, output):
    tensors = [buf.buffer, output, buf.x, buf.x_sf, buf.x_gsf, buf.topk_idx, buf.topk_weights,
               buf.l1_acts, buf.l1_acts_sf, buf.l2_acts, buf.l2_acts_sf]
    if buf.num_shared_experts:
        tensors.extend((buf.shared_l1_acts, buf.shared_l1_acts_sf, buf.shared_l2_acts, buf.shared_l2_acts_sf))
    tensors.extend(t for weight in weights for t in weight)
    return tuple(t.data_ptr() for t in tensors)


def _max_abs(a, b):
    error = (a.float() - b.float()).abs().max().item()
    return error if math.isfinite(error) else None


def _run(args, shared, model, device, host, buf, log):
    from deep_gemm.utils import math as quant

    rank = dist.get_rank()
    routed, shared_w = _weights(model, shared, quant, device, args.seed, rank)
    variants = [_variant(model, shared, quant, device, args.num_tokens, args.seed, rank, i) for i in range(2)]
    routed_m, shared_m = gc_moe.get_block_m_for_gc_moe_nvfp4(
        RANKS, model.num_experts, buf.num_max_tokens_per_rank, args.num_tokens, model.num_topk)
    # Derive the oracle from the staged IDs, independently of the kernel signals.
    counts = torch.stack([torch.bincount(routed_input['topk_idx'].flatten(), minlength=model.num_experts)
                          for routed_input, _ in variants])
    dist.all_reduce(counts)
    counts = counts.cpu().reshape(2, RANKS, -1)
    owner_blocks = ((counts + routed_m - 1) // routed_m).sum(dim=2)
    total_blocks = owner_blocks.sum(dim=1).tolist()
    expected_blocks = owner_blocks[:, rank].tolist()
    words = buf.buffer.view(torch.int32)
    ready = SIGNAL_OFFSETS['routed_count_ready'] // 4
    output = torch.empty((args.num_tokens, model.hidden), dtype=torch.bfloat16, device=device)
    addresses = _addresses(buf, routed + shared_w, output)

    def log_event(event, **values):
        record = dict(rank=rank, event=event, **values)
        if log is not None:
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
        return record

    def stage(variant, *, phase, step, mode='eager', shared_variant=None):
        case = dict(phase=phase, step=step, variant=variant, mode=mode)
        if shared:
            shared_variant = variant if shared_variant is None else shared_variant
            case['shared_variant'] = shared_variant
        log_event('stage_begin', **case)
        for name, source in variants[variant][0].items():
            getattr(buf, name)[:args.num_tokens].copy_(source)
        if shared:
            nvfp4._stage_shared(buf, *variants[shared_variant][1], shared_m)
        torch.cuda.synchronize(device)
        # All peers finish staging before launch. Leave operator readiness signals intact.
        dist.barrier(group=host)
        return case

    def launch():
        gc_moe.nvfp4_nvfp4_gc_moe(output, *routed, buf, *shared_w, activation=model.activation,
                                  activation_alpha=model.activation_alpha, activation_clamp=model.activation_clamp,
                                  shared_recipe=(1, 1, model.shared_weight_gran_k))

    def execute(case, graph=None):
        log_event('execute_begin', **case)
        output.fill_(float('nan'))
        if graph is None:
            launch()
        else:
            graph.replay()
        torch.cuda.synchronize(device)

    def check(ok, event, **values):
        record = log_event(event, passed=ok, **values)
        failures = [None] * RANKS
        dist.all_gather_object(failures, None if ok else record, group=host)
        if any(failures):
            raise AssertionError([failure for failure in failures if failure])

    check(not torch.equal(counts[0], counts[1]) and total_blocks[1] == total_blocks[0] + 1,
          'route_variants', expert_counts=counts[:, rank].tolist(), total_blocks=total_blocks, routed_m=routed_m)
    refs = []
    for i in range(2):
        for repeat in range(3):
            case = stage(i, phase='reference', step=repeat)
            execute(case)
            if repeat == 0:
                refs.append(output.clone())
            error = _max_abs(output, refs[i])
            check(error is not None and error <= TOLERANCE, 'eager_reference', **case, max_abs=error)
    separation = _max_abs(*refs)
    check(separation is not None and separation > 4 * TOLERANCE, 'reference_separation', max_abs=separation)
    if shared:
        # Routed A + shared B must differ from A+A and B+B on every rank.
        case = stage(0, phase='mixed', step=0, shared_variant=1)
        execute(case)
        deltas = [_max_abs(output, ref) for ref in refs]
        check(all(d is not None and d > 4 * TOLERANCE for d in deltas), 'shared_and_routed_contribute', **case,
              shared_delta=deltas[0], routed_delta=deltas[1])

    graph = None
    if args.mode == 'graph':
        case = stage(0, phase='capture', step=0, mode='graph')
        log_event('capture_begin', **case)
        graph = nvfp4.capture(launch)

    # A,B,B,A keeps the first A-to-B change. From step 2 onward the
    # expected variant is always different from the one two launches ago.
    pattern = (0, 1, 1, 0)
    for step in range(args.steps + 1):
        i = pattern[step % len(pattern)]
        case = stage(i, phase='readiness', step=step, mode=args.mode)
        execute(case, graph)
        current = _max_abs(output, refs[i])
        other = _max_abs(output, refs[1 - i])
        fixed = _addresses(buf, routed + shared_w, output) == addresses
        blocks = words[ready].item()
        check(fixed and blocks == expected_blocks[i] and current is not None and current <= TOLERANCE
              and other is not None and other > TOLERANCE, 'output', **case, addresses_unchanged=fixed,
              blocks=blocks, expected_blocks=expected_blocks[i], current_max_abs=current, other_max_abs=other)

    # Advance the idle workspace to just before uint32 wrap. Keep its bank
    # parity and the last published block count intact. Reuse the same graph.
    parity = SIGNAL_OFFSETS['recv_parity'] // 4
    pool = SIGNAL_OFFSETS['routed_pool_blocks'] // 4
    start = -2 - (words[parity].item() & 1)
    words[parity] = start
    words[ready + 1] = start
    for epoch in range(start + 1, 2):
        i = int(epoch >= 0)  # Change the routes and activations at epoch zero.
        case = stage(i, phase='rollover', step=epoch - start, mode=args.mode)
        execute(case, graph)
        current = _max_abs(output, refs[i])
        actual, published = words[parity].item(), words[ready + 1].item()
        blocks, pool_blocks = words[ready].item(), words[pool].item()
        check(actual == published == epoch and blocks == pool_blocks == expected_blocks[i] and
              current is not None and current <= TOLERANCE, 'rollover', **case,
              expected_epoch=epoch, actual_epoch=actual, published_epoch=published,
              blocks=blocks, pool_blocks=pool_blocks, expected_blocks=expected_blocks[i], max_abs=current)

    summary = dict(model='minimax-m3.1-flash', shared_experts=int(shared), mode=args.mode, world_size=RANKS,
                   tokens_per_rank=args.num_tokens, steps_completed=args.steps, launches_checked=args.steps + 1,
                   rollover_launches_checked=1 - start, routed_blocks_ab=total_blocks, passed=True)
    log_event('summary', **summary)
    if rank == 0:
        print(json.dumps(summary, allow_nan=False), flush=True)


def main(shared=False):
    parser = argparse.ArgumentParser(description='Eight-rank MiniMax M3.1 Flash NVFP4 GC MoE readiness test')
    parser.add_argument('--num-processes', type=int, choices=(RANKS,), default=RANKS)
    parser.add_argument('--num-tokens', type=int, default=64)
    parser.add_argument('--steps', type=int, default=200, help='Readiness launches after the initial A launch')
    parser.add_argument('--mode', choices=('graph', 'eager'), default='graph')
    parser.add_argument('--seed', type=int, default=20261010)
    parser.add_argument('--output-dir', type=Path, help='Optional directory for per-rank JSONL diagnostics')
    args = parser.parse_args()
    if not 1 <= args.num_tokens <= CAPACITY or args.steps < 1:
        parser.error('expected 1..256 tokens per rank and at least one input change')
    if not 0 <= args.seed < 2**63 - 2000000:
        parser.error('seed must be in [0, 2**63 - 2000000)')
    if any(int(os.environ.get(name, 0)) != RANKS for name in ('WORLD_SIZE', 'LOCAL_WORLD_SIZE')):
        parser.error('launch with torchrun and eight GPUs on one node')
    device = nvfp4.initialize_distributed()
    host = dist.new_group(backend='gloo', timeout=timedelta(minutes=5))
    buf = log = None
    try:
        model = argparse.Namespace(**nvfp4.MINIMAX_M31_FLASH)
        buf = gc_moe.get_symm_buffer_for_gc_moe_nvfp4(dist.group.WORLD, model.num_experts, CAPACITY,
                      model.num_topk, model.hidden, model.intermediate_hidden, int(shared), activation=model.activation)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            name = 'fused_se' if shared else 'routed'
            log = (args.output_dir / f'{name}_rank{dist.get_rank()}.jsonl').open('w')
        _run(args, shared, model, device, host, buf, log)
    finally:
        if log is not None:
            log.close()
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group(host)
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
