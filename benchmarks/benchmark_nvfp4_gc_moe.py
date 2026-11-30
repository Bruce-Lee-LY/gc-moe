"""Time GC, DeepGEMM Mega and routed FlashInfer Mega from the same BF16 inputs.

Report effective matmul throughput, HBM weight working-set rates, and NVLink
assignment-payload rates using the actual staged routes and transformed tensors.
"""

import json
from math import prod
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))

import torch
import torch.distributed as dist

from test_nvfp4_gc_moe import (
    GC, MEGA, FLASHINFER, Comparison, capture, compare, gc_mega_agree, initialize_distributed, make_parser, read_cases,
    validate_args, write_json,
)

def _routed_weight_storage(weights, local_experts, weight_storage):
    """Measure each operator's transformed payload, block SF and independent GSF."""
    if any(len(layer) != 3 for layer in weights):
        raise ValueError('NVFP4 weights require payload, block SF and GSF for each layer')
    storage = weight_storage(tuple(layer[:2] for layer in weights), local_experts)
    for layer, (_, _, gsf), shape in zip(storage['layers'], weights,
                                          ((local_experts, 2), (local_experts,))):
        if gsf.shape != shape or gsf.dtype != torch.float32 or not gsf.is_contiguous():
            raise ValueError(f'expected contiguous FP32 weight GSF with shape {shape}')
        itemsize = gsf.element_size()
        gsf_bytes = gsf.numel() * itemsize
        layer['gsf'] = dict(shape=list(gsf.shape), stride=list(gsf.stride()), dtype=str(gsf.dtype),
                            numel=gsf.numel(), element_size=itemsize, bytes=gsf_bytes)
        storage['total_bytes'] += gsf_bytes
    storage['bytes_per_expert'] = storage['total_bytes'] // local_experts
    return storage


def _collect_storage_by_rank(pair, weight_storage):
    """Gather both operators' actual weight and activation-buffer metadata once."""
    local = {}
    for name, weights, shared, buf in (
        (GC, pair.gc_w, pair.gc_shared, pair.gc),
        (MEGA, pair.mega_w, pair.mega_shared, pair.mega),
    ):
        local[name] = dict(
            routed_weight_storage=_routed_weight_storage(weights, pair.local_experts, weight_storage),
            shared_weight_storage=weight_storage(shared) if pair.args.shared else None,
            nvlink_bytes_per_remote_assignment=dict(
                nvfp4_packed=prod(buf.x.shape[1:]) * buf.x.element_size(),
                nvfp4_k16_scale=prod(buf.x_sf.shape[1:]) * buf.x_sf.element_size(),
                token_gsf=prod(buf.x_gsf.shape[1:]) * buf.x_gsf.element_size(),
                bf16_combine=pair.args.hidden * torch.bfloat16.itemsize,
            ),
        )
    if pair.flashinfer is not None:
        # The provider uses a different expert axis and padded scale tensors.
        # Count its actual kernel-ready storage across all uniform expert slabs.
        weights = pair.flashinfer.layer.get_transformed_weights()
        storage = weight_storage(weights)
        scalar_bytes = pair.local_experts * torch.float32.itemsize
        for leg, scalars in zip(storage['layers'], (('fc1_alpha', 'fc1_norm_const'), ('fc2_alpha',))):
            for scalar in scalars:
                leg[scalar] = dict(dtype='torch.float32', numel=pair.local_experts, bytes=scalar_bytes)
                storage['total_bytes'] += scalar_bytes
        if storage['total_bytes'] % pair.local_experts:
            raise ValueError('FlashInfer expert slabs must be uniform')
        storage['bytes_per_expert'] = storage['total_bytes'] // pair.local_experts
        local[FLASHINFER] = dict(routed_weight_storage=storage, shared_weight_storage=None,
                                 nvlink_bytes_per_remote_assignment=local[GC]['nvlink_bytes_per_remote_assignment'])
    by_rank = [None] * pair.world
    dist.all_gather_object(by_rank, local)
    return by_rank


def _throughput_workload(route_summaries, storage_by_rank, hidden, intermediate, shared_intermediate):
    """Count one resident weight slab per globally hit expert and one payload per remote route."""
    world = len(route_summaries)
    histograms = [row['expert_route_counts'] for row in route_summaries]
    incoming = [sum(counts) for counts in zip(*histograms)]
    local_experts = len(incoming) // world
    per_rank = []
    for rank, (summary, storage) in enumerate(zip(route_summaries, storage_by_rank)):
        start, end = rank * local_experts, (rank + 1) * local_experts
        owned_counts = incoming[start:end]
        hit_experts = [expert for expert in range(start, end) if incoming[expert]]
        local_assignments = sum(histograms[rank][start:end])
        received_assignments = sum(owned_counts)
        remote_from_source = sum(histograms[rank]) - local_assignments
        remote_to_owner = received_assignments - local_assignments
        tokens = summary['local_tokens']
        routed_bytes = len(hit_experts) * storage['routed_weight_storage']['bytes_per_expert']
        shared_bytes = (storage['shared_weight_storage']['total_bytes']
                        if shared_intermediate and tokens else 0)
        routed_flops = 6 * received_assignments * hidden * intermediate
        shared_flops = 6 * tokens * hidden * shared_intermediate
        payload = storage['nvlink_bytes_per_remote_assignment']
        dispatch = {key: remote_from_source * payload[key]
                    for key in ('nvfp4_packed', 'nvfp4_k16_scale', 'token_gsf')}
        combine_bytes = remote_to_owner * payload['bf16_combine']
        per_rank.append(dict(
            rank=rank, local_tokens=tokens, incoming_route_assignments=received_assignments,
            owned_expert_route_counts=owned_counts, unique_active_experts=hit_experts,
            source_remote_assignments=remote_from_source, received_remote_assignments=remote_to_owner,
            routed_weight_scale_working_set_bytes=routed_bytes,
            shared_weight_scale_working_set_bytes=shared_bytes,
            hbm_weight_scale_working_set_bytes=routed_bytes + shared_bytes,
            routed_matmul_flops=routed_flops, shared_matmul_flops=shared_flops,
            effective_matmul_flops=routed_flops + shared_flops,
            nvlink_dispatch_payload_bytes=dispatch, nvlink_combine_payload_bytes=combine_bytes,
            nvlink_injected_tx_payload_bytes=sum(dispatch.values()) + combine_bytes,
        ))

    def total(key):
        return sum(row[key] for row in per_rank)

    return dict(
        world_size=world, global_tokens=total('local_tokens'), routed_assignments=sum(incoming),
        remote_assignments=total('source_remote_assignments'),
        unique_active_experts=sum(len(row['unique_active_experts']) for row in per_rank),
        shared_active_ranks=sum(row['local_tokens'] > 0 for row in per_rank) if shared_intermediate else 0,
        hbm_weight_scale_working_set_bytes=total('hbm_weight_scale_working_set_bytes'),
        nvlink_useful_payload_bytes=total('nvlink_injected_tx_payload_bytes'),
        effective_matmul_flops=total('effective_matmul_flops'),
        per_rank=per_rank,
    )


def _throughput_definitions():
    return dict(
        denominator="Each operator's median_us, the median of maximum rank latency per event window.",
        units=dict(effective_tflops='10^12 FLOP/s', hbm_weight_scale_working_set_gbps='decimal GB/s',
                   nvlink_useful_payload_gbps='decimal GB/s', nvlink_injected_tx_payload_gbps='decimal GB/s'),
        aggregation='Aggregate uses all ranks; per_gpu_average divides aggregate by world_size.',
        effective_matmul_flops='6 * H * I per actual routed assignment and per token through the shared expert.',
        hbm_weight_scale_working_set_model=(
            'Per operator, sum transformed W1/W2 payload, block SF, and routed GSF tensor bytes. '
            'Count each globally hit expert once on its owner and shared weights once per nonempty source rank. '
            'Tensor-visible storage is counted; allocator slack and physical HBM traffic are excluded.'),
        nvlink_useful_payload=(
            'Each remote assignment contributes one packed NVFP4 row, its K16 scale bytes and token GSF, '
            'plus one returned BF16 row. Sum source dispatch and expert-owner combine TX once. '
            'Local/shared assignments and transport overhead are excluded.'),
    )


def measure(fn, args, device, use_graph, flush):
    graph = capture(fn) if use_graph else None
    repeat = graph.replay if graph is not None else fn
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.warmup):
        repeat()
    torch.cuda.synchronize(device)

    local_us = []
    for _ in range(args.iters):
        dist.barrier()
        if flush is not None:
            flush.zero_()
        torch.cuda.synchronize(device)
        start.record()
        for _ in range(args.inner_iters):
            repeat()
        end.record()
        end.synchronize()
        local_us.append(1000.0 * start.elapsed_time(end) / args.inner_iters)
    samples = torch.tensor(local_us, dtype=torch.float64, device=device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    windows = samples.tolist()
    return dict(median_us=statistics.median(windows), mean_us=statistics.mean(windows),
                min_us=min(windows), max_us=max(windows), windows_us=windows)


def main(shared=False):
    parser = make_parser(shared, __doc__)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--inner-iters', type=int, default=16)
    parser.add_argument('--cuda-graph-max-tokens-per-rank', type=int, default=256)
    parser.add_argument('--flush-l2', action='store_true')
    args = validate_args(parser.parse_args())
    if args.warmup < 0 or min(args.iters, args.inner_iters) <= 0 or args.cuda_graph_max_tokens_per_rank < 0:
        parser.error('iteration counts and graph cutoff are invalid')
    device = initialize_distributed()
    pair = None
    try:
        pair = Comparison(args, device)
        # The reference benchmark imports DeepGEMM at module load. Delay the
        # shared helper import until this rank has selected its CUDA device.
        if __package__:
            from .benchmark_gc_moe import _local_route_summary, _throughput_rates, _weight_storage
        else:
            from benchmark_gc_moe import _local_route_summary, _throughput_rates, _weight_storage
        cases = read_cases(args, pair.world)
        refs = pair.bf16_references([(case, index, False) for index, case in enumerate(cases)])
        storage_by_rank = _collect_storage_by_rank(pair, _weight_storage)
        flush = None
        if args.flush_l2:
            size = max(256 * 1024**2, torch.cuda.get_device_properties(device).L2_cache_size * 2)
            flush = torch.empty(size, dtype=torch.uint8, device=device)
        report = dict(pair.metadata(), warmup=args.warmup, iters=args.iters,
                      inner_iters=args.inner_iters, flush_l2=args.flush_l2,
                      aggregation='maximum across ranks for each event window',
                      throughput_metrics=_throughput_definitions(), weight_storage_by_rank=storage_by_rank,
                      results=[])
        for index, case in enumerate(cases):
            tokens = case[pair.rank]
            gc_y = torch.empty((tokens, args.hidden), dtype=torch.bfloat16, device=device)
            mega_y = torch.empty_like(gc_y)
            indices = pair.stage(tokens, variant=index, masked=False)
            # Use the same general router for each operator. Keep correctness
            # and all layout conversions outside the event windows.
            operators = {
                GC: lambda: pair.run_gc(gc_y),
                MEGA: lambda: pair.run_mega(mega_y),
            }
            for fn in operators.values():
                fn()
            reference = refs[index]
            agreement = compare(gc_y, mega_y)
            vs_bf16 = {GC: compare(gc_y, reference), MEGA: compare(mega_y, reference)}
            if pair.flashinfer is not None:
                operators[FLASHINFER] = pair.flashinfer.run
                vs_bf16[FLASHINFER] = compare(pair.flashinfer.run(), reference)
            if not gc_mega_agree(agreement, args):
                raise AssertionError(f'GC versus DeepGEMM Mega failed for {case}: {agreement}')

            use_graph = 0 < max(case) <= args.cuda_graph_max_tokens_per_rank
            names = tuple(operators)
            shift = index % len(names)
            order = names[shift:] + names[:shift]
            timing = {name: measure(operators[name], args, device, use_graph, flush) for name in order}

            local_routes = _local_route_summary(indices.detach().cpu().tolist(), args.num_experts)
            route_summaries = [None] * pair.world
            dist.all_gather_object(route_summaries, local_routes)
            workload = {
                name: _throughput_workload(
                    route_summaries, [rank_storage[name] for rank_storage in storage_by_rank],
                    args.hidden, args.intermediate_hidden, args.intermediate_hidden * args.num_shared_experts)
                for name in names
            }
            throughput = {name: _throughput_rates(work, timing[name]['median_us']) for name, work in workload.items()}
            for name, rates in throughput.items():
                timing[name]['effective_tflops'] = rates['aggregate']['effective_tflops']
            row = dict(tokens_per_rank=list(case), total_tokens=sum(case),
                       timing_mode='cuda_graph' if use_graph else 'eager',
                       agreement=agreement, vs_bf16=vs_bf16, timings=timing, workload=workload, throughput=throughput,
                       mega_over_gc_latency=timing[MEGA]['median_us'] / timing[GC]['median_us'])
            if FLASHINFER in timing:
                row['flashinfer_over_gc_latency'] = timing[FLASHINFER]['median_us'] / timing[GC]['median_us']
            report['results'].append(row)
            if pair.rank == 0:
                print(json.dumps(row), flush=True)
        if pair.rank == 0:
            write_json(args.output_json, report)
    finally:
        if pair is not None:
            pair.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
