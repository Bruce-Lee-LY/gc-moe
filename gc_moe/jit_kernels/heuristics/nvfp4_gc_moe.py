"""GC MoE block, ring and role-local shared-memory sizing rules."""

from __future__ import annotations

import os

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, sqrt
from struct import pack, unpack

from ...ptx.ld_st import EVICT_FIRST, EVICT_LAST, EVICT_NORMAL
from ...layout.nvfp4_gc_moe import (
    ACCUM_BARRIER_STAGES,
    CANDIDATE_BLOCK_M,
    SHARED_M_TILES,
    TOKEN_ALIGNMENT,
    COMBINE_WARPS,
    FINALIZE_THREADS,
    MAX_COMBINE_SLOTS,
    MAX_DISPATCH_PULL_BYTES,
    SharedStorageLayout,
    align,
    ceil_div,
    get_role_shared_layout,
    scale_buffer_rows,
)


SMEM_CAPACITY = 232448
BLOCK_N = 128
BLOCK_K = 128


def _f32(value):
    return unpack('f', pack('f', value))[0]


def get_block_m_for_gc_moe_nvfp4(num_ranks: int, num_experts: int,
                                 num_max_tokens_per_rank: int, num_tokens: int,
                                 num_topk: int, mma_type: str = 'fp4xfp4') -> tuple[int, int]:
    """Return (routed_m, shared_m) for the local token count. Stage shared scales using shared_m."""
    if (num_ranks <= 0 or num_experts <= 0 or num_experts % num_ranks or
            num_tokens < 0 or num_tokens > num_max_tokens_per_rank or
            num_topk <= 0 or num_topk > MAX_COMBINE_SLOTS or mma_type != 'fp4xfp4'):
        raise ValueError('invalid GC MoE block query')
    return (_get_routed_block_m(num_ranks, num_experts, num_tokens, num_topk),
            _get_shared_block_m(num_tokens))


def _get_routed_block_m(num_ranks: int, num_experts: int, num_tokens: int, num_topk: int) -> int:
    requested_m = os.getenv('GC_MOE_NVFP4_ROUTED_M')
    if requested_m:
        tile_m = int(requested_m)
        if tile_m not in CANDIDATE_BLOCK_M:
            raise ValueError('unsupported routed MMA tile')
        return tile_m
    # The C++ selector rounds each arithmetic operation to float32.
    expected = _f32(_f32(_f32(_f32(num_tokens) * _f32(num_ranks))
                                * _f32(num_topk)) / _f32(num_experts))
    if expected <= 10:
        return 16
    if expected <= 16.5:
        return 32
    block_m = 64
    if expected > 24:
        covered = _f32(expected + _f32(sqrt(expected)))
        widest, next_widest = CANDIDATE_BLOCK_M[-1], CANDIDATE_BLOCK_M[-2]
        num_blocks = ceil(_f32(covered / widest))
        # Populate one warp of independent expert M blocks when a narrower
        # legal tile can do so with at most one extra weight pass.
        blocks_per_wave = ceil_div(32, num_experts // num_ranks)
        extra = min(blocks_per_wave, num_blocks + 1, ceil(_f32(covered / next_widest)))
        num_blocks = max(num_blocks, extra)
        for candidate in (64, 96, 128, 192, 240):
            block_m = candidate
            if _f32(num_blocks * candidate) >= covered:
                break
        # The legacy count above is derived from the 240-row tile, so a
        # mid-sized estimate can leave the last block mostly padding.  Trade
        # at most one extra m-block of weight traffic for at least a full
        # tile of padded MMA rows, and only for tiles that keep the 24-warp
        # loader (block_m >= 96).
        legacy_rows = _f32(num_blocks * block_m)
        for candidate in (96, 128, 192):
            if candidate >= block_m:
                break
            candidate_blocks = ceil(_f32(covered / candidate))
            if candidate_blocks - num_blocks > 1:
                continue
            rows = _f32(candidate_blocks * candidate)
            if _f32(rows + candidate) <= legacy_rows:
                block_m = candidate
                break
    return block_m


def _get_shared_block_m(tokens: int) -> int:
    requested_m = os.getenv('GC_MOE_NVFP4_SHARED_M')
    if requested_m:
        shared_m = int(requested_m)
        if shared_m not in SHARED_M_TILES:
            raise ValueError('unsupported dense shared M tile')
        return shared_m
    return next((m for m in SHARED_M_TILES if m >= tokens), max(SHARED_M_TILES))


def get_shared_compute_plan(tokens: int, shared_m: int, hidden: int, intermediate: int,
                            dispatch_sms: int, compute_sms: int) -> tuple[int, bool]:
    """Dense shared plan: a shared-only role grid capped at one full N wave."""
    context = os.getenv('GC_MOE_NVFP4_SHARED_CONTEXT', 'compute')
    if context not in ('compute', 'dispatch'):
        raise ValueError('expected compute or dispatch for the shared GEMM context')
    on_dispatch = context == 'dispatch'
    partition = dispatch_sms if on_dispatch else compute_sms
    n_clusters = max(ceil_div(2 * intermediate, 2 * BLOCK_N), ceil_div(hidden, 2 * BLOCK_N))
    num_blocks = ceil_div(tokens, shared_m)
    # The grid is static per shape: every N cluster of the dense projection
    # owns a column strip regardless of the token count.
    grid_limit = int(os.getenv('GC_MOE_NVFP4_SHARED_SMS', str(2 * n_clusters)))
    if grid_limit < 2:
        raise ValueError('shared GEMM needs a two-CTA cluster')
    grid = min(partition // 2, grid_limit // 2, num_blocks * n_clusters) * 2
    return grid, on_dispatch


def get_l2_policies(tokens: int, topk: int, local_experts: int, routed_m: int,
                    shared_m: int, split_shared: bool) -> tuple[int, int, int, int, int]:
    """TMA eviction priorities in routed W/X, shared W1/W2/X order."""
    override = os.getenv('GC_MOE_NVFP4_L2_POLICY')
    if override:
        choices = {'F': EVICT_FIRST, 'N': EVICT_NORMAL, 'L': EVICT_LAST}
        if len(override) != 4 or any(letter not in choices for letter in override):
            raise ValueError('expected four F/N/L values for routed W/X and shared W/X')
        routed_w, routed_x, shared_w, shared_x = (choices[letter] for letter in override)
        return routed_w, routed_x, shared_w, shared_w, shared_x

    # Streaming routed weights dominate traffic when an expert typically has
    # one M tile. Keep activations resident across its N tiles in that case.
    rows_per_expert = ceil_div(tokens * topk, local_experts)
    routed_w = EVICT_NORMAL if rows_per_expert >= 2 * routed_m else EVICT_FIRST
    # When a second shared M tile streams concurrently, avoid protecting its
    # activations at the expense of both projections' active working sets.
    routed_x = EVICT_FIRST if split_shared and tokens > shared_m else EVICT_LAST
    full_shared_tile = tokens >= shared_m
    shared_x = EVICT_FIRST if full_shared_tile else EVICT_LAST
    shared_w1 = shared_w2 = EVICT_NORMAL if full_shared_tile else EVICT_FIRST
    # With one minimum-size shared tile, stream gate/up and favor the
    # smaller down projection for reuse across decode calls.
    if split_shared and shared_m == min(SHARED_M_TILES) and tokens <= shared_m:
        shared_w1, shared_w2 = EVICT_FIRST, EVICT_LAST
    return routed_w, routed_x, shared_w1, shared_w2, shared_x


def num_l1_warmup_waves(total_m_blocks: int, num_clusters: int,
                        l1_n_clusters: int, l2_n_clusters: int) -> int:
    first_l2_m = ceil_div(num_clusters, l2_n_clusters)
    first_l2_waves = ceil_div(first_l2_m * l1_n_clusters, num_clusters)
    diff = max(0, l1_n_clusters - l2_n_clusters)
    interleave = ceil_div(l1_n_clusters + (total_m_blocks - 1) * diff, num_clusters) + 1
    return max(first_l2_waves, interleave)


def num_max_live_pool_blocks(total_m_blocks: int, num_sms: int,
                             hidden: int, intermediate: int) -> int:
    if num_sms < 2 or num_sms % 2 or hidden % 256 or intermediate * 2 % 256:
        raise ValueError('invalid GC MoE cluster/ring geometry')
    clusters = num_sms // 2
    l1_n = intermediate * 2 // 256
    l2_n = hidden // 256
    l1_waves = ceil_div(total_m_blocks * l1_n, clusters)
    warmup = min(num_l1_warmup_waves(total_m_blocks, clusters, l1_n, l2_n), l1_waves)
    live_after_warmup = ceil_div(min(warmup * clusters, total_m_blocks * l1_n), l1_n)
    frontier = ceil_div(total_m_blocks * (l2_n - l1_n), l2_n) if l2_n > l1_n else 0
    wave_margin = ceil_div(clusters, min(l1_n, l2_n))
    return min(total_m_blocks, live_after_warmup + frontier + wave_margin)


def get_ring_tokens(num_ranks: int, num_experts: int, capacity: int, topk: int,
                    hidden: int, intermediate: int, num_sms: int) -> tuple[int, int]:
    local_experts = num_experts // num_ranks
    max_routed = capacity * num_ranks * min(topk, local_experts)
    largest = 0
    for bm in CANDIDATE_BLOCK_M:
        pool_blocks = ceil_div(max_routed, bm) + local_experts
        largest = max(largest, num_max_live_pool_blocks(pool_blocks, num_sms, hidden, intermediate) * bm)
    ring_tokens = align(largest, TOKEN_ALIGNMENT)
    return ring_tokens, scale_buffer_rows(ring_tokens)


@dataclass(frozen=True)
class RoleConfig:
    role: int
    block_m: int
    block_n: int
    block_k: int
    store_m_l1: int
    store_m_l2: int
    dispatch_threads: int
    threads: int
    num_stages: int
    dynamic_smem: int
    stage_bytes: int
    fixed_bytes: int
    load_m: int
    sf_block_m: int
    swizzle_acts: int
    swizzle_weights: int
    swizzle_output: int
    routing_warps: int
    pull_bytes: int
    shared_layout: SharedStorageLayout


@lru_cache(maxsize=256)
def get_role_config(role: int, block_m: int, num_experts: int,
                    hidden: int, *, local_experts: int, intermediate: int,
                    shared_only: bool = False, input_row_bytes: int = 0) -> RoleConfig:
    if role not in (1, 2, 3) or block_m not in CANDIDATE_BLOCK_M:
        raise ValueError('invalid GC role/block M')
    if input_row_bytes and (role != 1 or input_row_bytes % 16 or
                            not hidden // 2 < input_row_bytes <= MAX_DISPATCH_PULL_BYTES):
        raise ValueError('invalid routed input row size for dispatch')
    pull_bytes = input_row_bytes or hidden // 2
    while pull_bytes > MAX_DISPATCH_PULL_BYTES:
        if pull_bytes % 2:
            raise ValueError('raw-address pull must divide hidden bytes')
        pull_bytes //= 2
    store1 = 8 if block_m <= 16 else 16 if block_m <= 96 else 32 if block_m <= 192 else 24
    store2 = 8 if block_m == 240 else store1
    # Large local expert tables need 96 registers per dispatch thread.
    # Keep that path within the per-SM register budget.
    routing_warps = (24 if local_experts <= 64 else 12) if block_m >= 96 else 8
    dispatch_threads = routing_warps * 32 if role == 1 else 128
    dispatch_warps = dispatch_threads // 32
    smem_cd = align(max(2 * store1 * 64 * 2, 2 * store2 * 128 * 2), 1024)
    smem_amax = store1 * 8 * 4
    sf_block_m = align(block_m, 128)
    # get_gc_moe_config budgets dispatch/finalize SMEM with the base four
    # dispatch warps. Its JIT separately widens role1 and fixes its stages=2.
    budget_dispatch = (1024 if role == 2 else
                       align(num_experts * 4, 1024) + align(4 * pull_bytes, 1024))
    budget_barriers = (4 + 4 + COMBINE_WARPS + 4) * 8
    budget_fixed = budget_dispatch + smem_cd + smem_amax + budget_barriers + 2 * 32 + 4
    # Actual SharedStorage uses the widened role1 pull region. Keep its byte
    # count distinct from the launch allocation retained by the reference.
    actual_dispatch = (1024 if role == 2 else align(num_experts * 4, 1024) +
                       align(dispatch_warps * pull_bytes, 1024))
    actual_barriers = (dispatch_warps + 4 + COMBINE_WARPS + 4) * 8
    fixed = actual_dispatch + smem_cd + smem_amax + actual_barriers + 2 * 32 + 4
    threads = (dispatch_threads if role == 1 else
               FINALIZE_THREADS if role == 3 else 384 if shared_only else 512)
    # A wide stage has four K64 SF atoms and needs two TMEM banks and at
    # least four SMEM stages. Keep the role1/role3 launch geometry at K128.
    wide_tmem_cols = (ACCUM_BARRIER_STAGES * block_m +
                      2 * (sf_block_m + BLOCK_N) // 32 * (256 // 64))
    block_ks = (256, BLOCK_K) if (role == 2 and not shared_only and hidden > 0 and intermediate > 0 and
                                 hidden % 256 == intermediate % 256 == 0 and
                                 wide_tmem_cols <= 512) else (BLOCK_K,)
    for block_k in block_ks:
        sf_bytes = block_k // 64 * 4
        stage = ((block_m // 2 + BLOCK_N) * 128 +
                 (sf_block_m + BLOCK_N) * sf_bytes + 16)
        budget_stages = (SMEM_CAPACITY - budget_fixed) // stage
        min_stages = 4 if block_k == 256 else 2
        if budget_stages < min_stages:
            continue
        stages = 2 if role == 1 else budget_stages
        if role == 2 and block_m == 16:
            stages = min(stages, 8)
        for stages in range(stages, min_stages - 1, -1):
            shared_layout = get_role_shared_layout(
                role, block_m, num_experts, pull_bytes, stages,
                store_m_l1=store1, store_m_l2=store2, dispatch_warps=dispatch_warps,
                block_n=BLOCK_N, block_k=block_k, sf_block_m=sf_block_m)
            if shared_layout.field_end <= SMEM_CAPACITY:
                return RoleConfig(role, block_m, BLOCK_N, block_k, store1, store2,
                                  dispatch_threads, threads, stages, shared_layout.field_end,
                                  stage, fixed, block_m // 2, sf_block_m,
                                  128, 128, 64, routing_warps, pull_bytes, shared_layout)
    raise ValueError('NVFP4 role shared-storage footprint exceeds SM capacity')


def get_combine_geometry(hidden: int, slots: int, reusable_bytes: int,
                         launch_bytes: int) -> tuple[int, int, int]:
    """Reusable-prefix and per-warp combine scratch geometry.

    A chunk fetches every routed slot at once, so the scratch holds `slots`
    fetch planes per warp; the output plane aliases the first fetch plane.
    """
    if hidden <= 0 or slots <= 0 or reusable_bytes <= 0 or launch_bytes <= 0:
        raise ValueError('invalid role3 combine resources')
    # Every chunk needs at least one 16-byte value per lane (512 bytes).
    # Preserve power-of-two splits when possible, then try other divisors.
    candidates = sorted(range(1, hidden // 256 + 1),
                        key=lambda chunks: (bool(chunks & (chunks - 1)), chunks))
    for chunks in candidates:
        if hidden % chunks:
            continue
        chunk_bytes = 2 * hidden // chunks
        if chunk_bytes % 512 == 0:
            scratch_bytes = slots * COMBINE_WARPS * chunk_bytes
            if scratch_bytes <= reusable_bytes:
                break
    else:
        raise ValueError('role3 combine scratch exceeds reusable shared memory')
    if scratch_bytes + COMBINE_WARPS * 8 > launch_bytes:
        raise ValueError('role3 compact combine allocation exceeds launch shared memory')
    return chunks, chunk_bytes, chunk_bytes // 512
