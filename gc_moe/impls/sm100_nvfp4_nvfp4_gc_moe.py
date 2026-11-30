"""Persistent CuTe NVFP4 dispatch, compute and finalize roles."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import math
from cutlass import Float32, Int32, Uint8, Uint16, Uint32, Uint64

from ..comm.nvfp4_gc_barrier import (
    DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS,
    WAIT_TIMEOUT_CYCLES,
    grid_sync,
    wait_sys_u64_eq,
)
from ..common.math import (
    bf16x2_high_f32_bits,
    bf16x2_max,
    bf16x2_min,
    bits_float,
    f32_to_bf16_bits,
    f32x2_to_bf16x2_bits,
    fast_exp_neg_f32,
    fast_rcp,
    abs_f32,
    f32x2_to_e4m3x2_bits,
    e4m3x2_bits_to_f32,
    f32x2_to_e2m1x2_bits,
    fmax_f32,
    pack_bf16_pair,
    ue8m0_fp8_inv,
    ue8m0_fp8_scale_exp,
    warp_group4_max,
    warp_inclusive_sum,
)
from ..layout.nvfp4_gc_moe import (
    ACCUM_BARRIER_STAGES,
    COMBINE_WARPS,
    FINALIZE_THREADS,
    NVFP4GCBufferLayout,
    scale_buffer_rows,
    MAX_COMBINE_SLOTS,
    MAX_EXPERTS,
    MAX_EXPERTS_PER_RANK,
    MAX_RANKS,
    ROUTED_SCALE_CODE_BYTES,
    ROUTED_SCALE_HEADER_BYTES,
    ROUTED_SCALE_LEGACY_RECORD_BYTES,
    ROUTED_SCALE_PAIR_RECORD_BYTES,
    SIGNAL_OFFSETS,
    L2_POLICY_WORD,
    W1_GSF_PARAM_WORD,
    W1_SF_PARAM_WORD,
    SHARED_W1_SF_WORD,
    SHARED_W2_SF_WORD,
    W2_SF_PARAM_WORD,
    W2_GSF_PARAM_WORD,
)
from ..layout.sym_buffer import mapped_peer_base
from ..mma.sm100 import issue_nvfp4_stage
from ..ptx.ld_st import (
    atom_add_u64,
    atom_shared_add_u32,
    bulk_zero_shared,
    ld_acquire_gpu_u32,
    ld_acquire_gpu_u64,
    ld_acquire_sys_u64,
    ld_global_u32x3,
    ld_global_u32x4,
    ld_global_u64,
    ld_peer_param_u64,
    ld_shared_u32x4,
    ld_volatile_u32,
    red_gpu_add_s32,
    red_gpu_add_u32,
    red_relaxed_sys_add_u64,
    red_release_gpu_add_u32,
    red_release_gpu_xor_u64,
    st_global_u32x4,
    st_global_u64,
    st_release_gpu_u64,
    st_release_sys_u64,
    st_shared_u32x4,
    stmatrix_bf16x8_trans,
    stmatrix_fp8x4_trans_late,
)
from ..ptx.tcgen05 import (
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tmem_free_2cta,
    tmem_load_16dp256b4,
)
from ..ptx.tma import (
    bulk_g2s_1d,
    bulk_s2g_1d,
    generic_tensormap_ptr,
    global_async_proxy_fence,
    prefetch_tensormap,
    tile_g2s_2cta_2d,
    tile_g2s_2cta_4d,
    tile_s2g_2d,
    tma_store_arrive,
    tma_store_fence,
    tma_store_wait_0,
    tma_store_wait_1,
)
from ..ptx.utils import (
    accumulate_bf16_into_f32,
    assume_u32_lt,
    device_trap,
    elect_one_sync,
    fence_acq_rel_sys,
    read_clock64,
    sync_aligned,
    sync_unaligned,
    undefined_u32,
    warp_nth_set_bit,
    warpgroup_reg_alloc,
    warpgroup_reg_dealloc,
)
from ..scheduler.nvfp4_gc_moe import (
    GCBlockPhase,
    TASK_EMPTY_CONSUMERS,
    advance_expert,
    release_task_info,
    schedule_shared_only,
    schedule_tasks,
)


# A fixed small-decode floor, independent of the local expert count: 64 CTAs
# provide up to 512 combine warps before clamping to the compute SM budget.
FINALIZE_GRID_FLOOR = 64


@cute.jit
def _swiglu_pair(gate0_accum: Float32, gate1_accum: Float32,
                up0_accum: Float32, up1_accum: Float32,
                weight0: Float32, weight1: Float32,
                clamp_value: Float32, alpha: Float32,
                clamp_enabled: cutlass.Constexpr,
                oai_enabled: cutlass.Constexpr,
                fast_math: cutlass.Constexpr):
    """Reference W1 float2 SwiGLU, preserving the BF16x2 and FP32 order."""
    gate_bits = f32x2_to_bf16x2_bits(gate0_accum, gate1_accum)
    up_bits = f32x2_to_bf16x2_bits(up0_accum, up1_accum)
    if cutlass.const_expr(clamp_enabled):
        bound = Uint32(f32_to_bf16_bits(clamp_value))
        bound_pair = bound | (bound << Uint32(16))
        gate_bits = bf16x2_min(gate_bits, bound_pair)
        if cutlass.const_expr(not oai_enabled):
            gate_bits = bf16x2_max(gate_bits, bound_pair ^ Uint32(0x80008000))
        up_bits = bf16x2_max(up_bits, bound_pair ^ Uint32(0x80008000))
        up_bits = bf16x2_min(up_bits, bound_pair)
    gate0 = bits_float((gate_bits & Uint32(0xFFFF)) << Uint32(16))
    gate1 = bits_float(bf16x2_high_f32_bits(gate_bits))
    sigmoid0, sigmoid1 = gate0, gate1
    if cutlass.const_expr(oai_enabled):
        sigmoid0, sigmoid1 = cute.arch.mul_packed_f32x2(
            (gate0, gate1), (alpha, alpha), rnd='rn', ftz=False)
    if cutlass.const_expr(fast_math):
        exp0 = fast_exp_neg_f32(sigmoid0)
        exp1 = fast_exp_neg_f32(sigmoid1)
    else:
        exp0 = cute.math.exp(-sigmoid0, fastmath=False)
        exp1 = cute.math.exp(-sigmoid1, fastmath=False)
    denom0, denom1 = cute.arch.add_packed_f32x2(
        (Float32(1), Float32(1)), (exp0, exp1), rnd='rn', ftz=False)
    if cutlass.const_expr(fast_math):
        gate0, gate1 = cute.arch.mul_packed_f32x2(
            (gate0, gate1), (fast_rcp(denom0), fast_rcp(denom1)), rnd='rn', ftz=False)
    else:
        gate0 = cute.math.div(
            gate0, denom0, fastmath=False, ftz=False,
            rounding=cute.math.RoundingMode.NEAREST_EVEN)
        gate1 = cute.math.div(
            gate1, denom1, fastmath=False, ftz=False,
            rounding=cute.math.RoundingMode.NEAREST_EVEN)
    up0 = bits_float((up_bits & Uint32(0xFFFF)) << Uint32(16))
    up1 = bits_float(bf16x2_high_f32_bits(up_bits))
    if cutlass.const_expr(oai_enabled):
        up0, up1 = cute.arch.add_packed_f32x2(
            (up0, up1), (Float32(1), Float32(1)), rnd='rn', ftz=False)
    activation0, activation1 = cute.arch.mul_packed_f32x2(
        (gate0, gate1), (up0, up1), rnd='rn', ftz=False)
    return cute.arch.mul_packed_f32x2(
        (activation0, activation1), (weight0, weight1), rnd='rn', ftz=False)


@cute.jit
def sync_epilogue_warpgroup(warpgroup: Uint32) -> None:
    """Reference WG-local barrier ID 3 + warpgroup, with 128 callers."""
    sync_aligned(128, Uint32(3) + warpgroup)


@cute.jit
def _load_w2_atom(raw_values: cute.Tensor, buffer: cutlass.Constexpr,
                  atom: cutlass.Constexpr, address: Uint32) -> None:
    """Keep both 16dp halves of one 8-row W2 atom in registers."""
    first = tmem_load_16dp256b4(address)
    second = tmem_load_16dp256b4(address | Uint32(0x00100000))
    for register in cutlass.range_constexpr(4):
        raw_values[buffer, atom, register] = first[register]
        raw_values[buffer, atom, register + 4] = second[register]


@cute.jit
def _release_w2_tmem(accum_empty: cute.Pointer, stage: Uint32) -> None:
    tcgen05_before_thread_sync()
    cute.arch.mbarrier_arrive(accum_empty + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def _load_w1_atom(raw_values: cute.Tensor, buffer: cutlass.Constexpr,
                  atom: cutlass.Constexpr, address: Uint32) -> None:
    """Source-contract 16dp W1 atom: gate/up for two post channels."""
    first = tmem_load_16dp256b4(address)
    second = tmem_load_16dp256b4(address | Uint32(0x00100000))
    for register in cutlass.range_constexpr(4):
        raw_values[buffer, atom, register] = first[register]
        raw_values[buffer, atom, register + 4] = second[register]


@cute.jit
def _release_w1_tmem(accum_empty: cute.Pointer, stage: Uint32) -> None:
    tcgen05_before_thread_sync()
    cute.arch.mbarrier_arrive(accum_empty + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def _w1_pack_fp8x4(a: Float32, b: Float32,
                    c: Float32, d: Float32) -> Uint32:
    """Pack reference channel0/token0, channel0/token1, channel1/token0/1."""
    ab = f32x2_to_e4m3x2_bits(a, b)
    cd = f32x2_to_e4m3x2_bits(c, d)
    return Uint32(ab) | (Uint32(cd) << Uint32(16))


@cute.jit
def _nvfp4_k128_atoms(is_shared: Uint32, wide_routed: cutlass.Constexpr) -> Uint32:
    atoms = Uint32(1)
    if cutlass.const_expr(wide_routed):
        atoms = Uint32(1) if is_shared != Uint32(0) else Uint32(2)
    return atoms


@cute.jit
def _load_nvfp4_tma_stage(activation_map: cute.Pointer, activation_sf_map: cute.Pointer,
                         weight_map: cute.Pointer, weight_sf_map: cute.Pointer,
                         activation_smem: cute.Pointer, activation_sf_smem: cute.Pointer,
                         weight_smem: cute.Pointer, weight_sf_smem: cute.Pointer,
                         full_bar: cute.Pointer, empty_bar: cute.Pointer,
                         k_block: Uint32, stage_phase: Uint32,
                         block_idx: Uint32, n_block: Uint32, local_expert: Uint32,
                         valid_m: Uint32, shape_k: Uint32, is_shared: Uint32,
                         cta_rank: Uint32, k128_atoms: Uint32, loader_warp: cutlass.Constexpr,
                         bm: cutlass.Constexpr, sf_m: cutlass.Constexpr,
                         cache: Uint64,
                         wide_routed: cutlass.Constexpr, encoded_addr: Uint64,
                         weight_n_tiles: Uint32, tiled_weight: Uint32, scale_record_bytes: Uint32,
                         block_sf: cutlass.Constexpr, block_sf_row: Uint64,
                         raw_stage: cute.Pointer, raw_bar: cute.Pointer) -> None:
    """Stage one or two K128 payload boxes under the same 2CTA barrier."""
    cute.arch.mbarrier_wait(empty_bar, stage_phase ^ Uint32(1))
    payload_k = Uint32(128) if is_shared != Uint32(0) else Uint32(64)
    sf_atoms = Uint32(1) if is_shared != Uint32(0) else Uint32(2)
    sf_col = k_block * sf_atoms
    if cutlass.const_expr(loader_warp == 0):
        m_idx = block_idx * Uint32(bm)
        if cta_rank != Uint32(0):
            m_idx += ((valid_m + Uint32(15)) & Uint32(~15)) // Uint32(2)
        with cute.arch.elect_one():
            k_byte = k_block * payload_k
            tile_g2s_2cta_2d(activation_smem, activation_map, full_bar,
                             k_byte, m_idx, cache)
            if cutlass.const_expr(wide_routed):
                if k128_atoms == Uint32(2):
                    tile_g2s_2cta_2d(activation_smem + Uint32(bm // 2 * 64),
                                     activation_map, full_bar, k_byte + Uint32(64),
                                     m_idx, cache)
            tile_g2s_2cta_2d(activation_sf_smem, activation_sf_map, full_bar,
                             block_idx * Uint32(sf_m), sf_col, cache)
            if cta_rank == Uint32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    full_bar, Uint32(2) * k128_atoms *
                    (payload_k * Uint32(bm // 2) + sf_atoms * Uint32(sf_m * 4)))
            else:
                cute.arch.mbarrier_arrive(full_bar, peer_cta_rank_in_cluster=0)
    else:
        n_idx = n_block * Uint32(128)
        sf_expert = (shape_k // Uint32(128)) * sf_atoms
        row, first_k = n_idx, k_block
        if tiled_weight != Uint32(0):
            row = Uint32(0)
            first_k = n_block * (shape_k // Uint32(128)) + k_block
        tma_sf = encoded_addr == Uint64(0)
        if cutlass.const_expr(block_sf):
            if is_shared != Uint32(0):
                tma_sf = False
                lane = Uint32(cute.arch.lane_idx())
                src = cute.make_ptr(Uint8, block_sf_row + Uint64(k_block), cute.AddressSpace.gmem)
                word = Uint32(src[0]) * Uint32(0x01010101)
                for sf_row in cutlass.range_constexpr(4):
                    weight_sf_smem[lane * Uint32(4) + Uint32(sf_row)] = word
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
        with cute.arch.elect_one():
            if encoded_addr != Uint64(0):
                code_index = ((Uint64(local_expert) * Uint64(weight_n_tiles) + Uint64(n_block)) *
                              Uint64(shape_k // Uint32(128)) + Uint64(k_block))
                code_source = cute.make_ptr(
                    Uint8, encoded_addr + code_index * Uint64(scale_record_bytes),
                    cute.AddressSpace.gmem, assumed_align=16)
                code_bytes = k128_atoms * scale_record_bytes
                cute.arch.mbarrier_arrive_and_expect_tx(raw_bar, code_bytes)
                bulk_g2s_1d(raw_stage, code_source, code_bytes, raw_bar, cache_hint=cache)
            else:
                cute.arch.mbarrier_arrive(raw_bar)
            tile_g2s_2cta_4d(weight_smem, weight_map, full_bar,
                             Uint32(0), row, first_k, local_expert, cache)
            if cutlass.const_expr(wide_routed):
                if k128_atoms == Uint32(2):
                    tile_g2s_2cta_4d(weight_smem + Uint32(128 * 64), weight_map, full_bar,
                                     Uint32(0), row, first_k + Uint32(1), local_expert, cache)
            sf_bytes = Uint32(0)
            if tma_sf:
                sf_bytes = sf_atoms * Uint32(128 * 4)
                tile_g2s_2cta_2d(weight_sf_smem, weight_sf_map, full_bar,
                                 n_idx, local_expert * sf_expert + sf_col, cache)
            if cta_rank == Uint32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    full_bar, Uint32(2) * k128_atoms *
                    (payload_k * Uint32(128) + sf_bytes))
            else:
                cute.arch.mbarrier_arrive(full_bar, peer_cta_rank_in_cluster=0)
    cute.arch.sync_warp()


@cute.jit
def _w1_pack_fp4_unpacked(a: Float32, b: Float32, c: Float32, d: Float32) -> Uint32:
    """Give the transpose store one physical byte per FP4 element."""
    packed = f32x2_to_e2m1x2_bits(a, b) | (f32x2_to_e2m1x2_bits(c, d) << Uint32(8))
    return ((packed & Uint32(0x000F)) | ((packed & Uint32(0x00F0)) << Uint32(4)) |
            ((packed & Uint32(0x0F00)) << Uint32(8)) | ((packed & Uint32(0xF000)) << Uint32(12)))


@cute.jit
def _store_packed_fp4_w1(cd_stage: cute.Pointer, dst: cute.Pointer,
                         thread: Uint32, block_row: Uint32, valid_m: Uint32,
                         row_base: Uint32, n_block: Uint32,
                         store_rows: cutlass.Constexpr,
                         intermediate: cutlass.Constexpr) -> None:
    """Read the transposed 64-byte rows and pack four nibbles per store."""
    for batch in cutlass.range_constexpr(store_rows // 8):
        linear = thread + Uint32(batch * 128)
        row = linear // Uint32(16)
        col = (linear % Uint32(16)) * Uint32(4)
        if row + block_row < valid_m:
            bank = (col // Uint32(16)) ^ ((row % Uint32(8)) // Uint32(2))
            addr = cd_stage + row * Uint32(64) + bank * Uint32(16) + col % Uint32(16)
            unpacked = cute.recast_ptr(addr, dtype=Uint32)[0]
            packed = ((unpacked & Uint32(0x0000000F)) |
                      ((unpacked & Uint32(0x00000F00)) >> Uint32(4)) |
                      ((unpacked & Uint32(0x000F0000)) >> Uint32(8)) |
                      ((unpacked & Uint32(0x0F000000)) >> Uint32(12)))
            offset = (Uint64(row_base) + Uint64(row)) * Uint64(intermediate // 2) + \
                Uint64(n_block) * Uint64(32) + Uint64(col // Uint32(2))
            cute.recast_ptr(dst + offset, dtype=Uint16)[0] = Uint16(packed)


@cute.jit
def _load_w2_source_metadata(base: cute.Pointer, row_in_block: Uint32,
                              valid_m: Uint32, pool_token: Uint32,
                              rank_idx: Uint32, is_shared,
                              topk: cutlass.Constexpr,
                              has_shared: cutlass.Constexpr):
    """Read valid rows with fresh undefined values for inactive rows."""
    src_rank = undefined_u32()
    src_token = undefined_u32()
    topk_slot = undefined_u32()
    if row_in_block < valid_m:
        if cutlass.const_expr(has_shared):
            src_rank = rank_idx
            src_token = pool_token
            topk_slot = Uint32(topk)
            if not is_shared:
                src_rank, src_token, topk_slot = ld_global_u32x3(
                    base + pool_token * Uint32(3))
        else:
            src_rank, src_token, topk_slot = ld_global_u32x3(
                base + pool_token * Uint32(3))
    return src_rank, src_token, topk_slot


@cute.jit
def _initialize_private_combine_bar(bar: cute.Pointer) -> None:
    """Publish one warp-owned barrier before that warp's first use."""
    if elect_one_sync():
        cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.sync_warp()


class NVFP4GCMoERoleKernel:
    """Keep the role on the Python object so CuTe erases other role paths."""

    def __init__(self, role: int, dispatch_sms: int = 1, compute_sms: int = 2,
                 block_m: int = 16, hidden: int = 256,
                 intermediate: int = 128, num_tokens: int = 16,
                 num_ranks: int = 1, local_experts: int = 1,
                 shared_experts: int = 0, capacity: int = 1920,
                 shared_weight_gran_k: int = 32,
                 finalize_output: bool = False,
                 ring_tokens: int = 1920,
                 sf_ring_tokens: int | None = None,
                 topk: int = 1,
                 activation_clamp: float = math.inf,
                 fast_math: bool = True,
                 activation_oai: bool = False,
                 has_stats: bool = False,
                 nvlink_timeout_secs: int = DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS,
                 *, role_config, combine_geometry: tuple[int, int, int] | None = None,
                 routed_input_row: bool = False,
                 shared_only: bool = False,
                 dispatch_launch_order: bool = False,
                 tiled_w1: bool = False, tiled_w2: bool = False,
                 paired_sf_w1: bool = False, paired_sf_w2: bool = False):
        if role_config.role != role or role_config.block_m != block_m:
            raise ValueError('kernel role/block M differs from its host configuration')
        math_stages = role_config.num_stages
        if role not in (1, 2, 3):
            raise ValueError('role must be dispatch, compute or finalize')
        if local_experts < 1 or local_experts > MAX_EXPERTS_PER_RANK or \
                num_ranks * local_experts > MAX_EXPERTS or topk < 1 or \
                topk + bool(shared_experts) > MAX_COMBINE_SLOTS:
            raise NotImplementedError('device scheduler requires 1..512 local experts, <=2048 global experts, topk>=1 and topk+shared slot<=32')
        if num_ranks < 1 or num_ranks > MAX_RANKS or not 0 <= num_tokens <= capacity:
            raise NotImplementedError('dispatch routing requires 1..72 ranks within capacity')
        if math_stages < 2 or math_stages > 32:
            raise ValueError('GC math pipeline needs 2..32 TMA stages')
        if not 0 < nvlink_timeout_secs <= 2_147_483_647:
            raise ValueError('NVLink barrier timeout must fit positive INT_MAX seconds')
        self.role = role
        self.dispatch_sms = dispatch_sms
        self.compute_sms = compute_sms
        self.block_m = block_m
        self.num_tokens = num_tokens
        self.hidden = hidden
        self.intermediate = intermediate
        # Base grid; only role3 with finalize_output overrides it below.
        self.finalize_sms = min(compute_sms, FINALIZE_GRID_FLOOR)
        self.num_ranks = num_ranks
        self.local_experts = local_experts
        self.topk = topk
        self.has_activation_clamp = not math.isinf(activation_clamp)
        self.activation_clamp = activation_clamp if self.has_activation_clamp else 0.0
        self.fast_math = fast_math
        self.activation_oai = activation_oai
        self.has_stats = has_stats
        if shared_only and (role != 2 or shared_experts != 1 or role_config.block_k != 128):
            raise ValueError('invalid dense shared compute configuration')
        self.shared_only = shared_only
        self.dispatch_launch_order = dispatch_launch_order
        self.shared_experts = 0 if role == 2 and not shared_only else shared_experts
        self.capacity = capacity
        self.finalize_output = finalize_output
        self.shared_weight_gran_k = shared_weight_gran_k
        self.math_stages = math_stages
        self.recv_timeout_cycles = nvlink_timeout_secs * 2_000_000_000
        self.tiled_w1, self.tiled_w2 = tiled_w1, tiled_w2
        self.paired_sf_w1, self.paired_sf_w2 = paired_sf_w1, paired_sf_w2
        # Block configuration and the shared C/D storage union.
        self.store_m_l1 = role_config.store_m_l1
        self.store_m_l2 = role_config.store_m_l2
        self.cd_l1_bytes = 2 * 2 * self.store_m_l1 * 64
        self.cd_l2_bytes = 2 * self.store_m_l2 * 128 * 2
        self.cd_bytes = max(self.cd_l1_bytes, self.cd_l2_bytes)
        # float2[kNumEpilogueWarps][STORE_BLOCK_M_L1 / 2].
        self.amax_float_count = 8 * self.store_m_l1
        self.non_epi_registers = 40 if local_experts <= 64 else 72
        self.epi_registers = 208 if local_experts <= 64 else 168
        self.l1_clusters = (2 * intermediate) // 256
        self.l2_clusters = hidden // 256
        self.wide_routed = role_config.block_k == 256
        self.stage_sf_atoms = role_config.block_k // 64
        self.raw_stage_bytes = self.stage_sf_atoms * ROUTED_SCALE_LEGACY_RECORD_BYTES
        self.sfa_tmem_cols = (role_config.sf_block_m // 32) * self.stage_sf_atoms
        self.accum_stages = 2
        accum_tmem_cols = self.accum_stages * block_m
        self.sf_tmem_bank_cols = self.sfa_tmem_cols + 4 * self.stage_sf_atoms
        if self.wide_routed and (role != 2 or hidden % 256 or intermediate % 256 or
                                 math_stages < 4):
            raise ValueError('invalid routed K256 compute geometry')
        tmem_cols = accum_tmem_cols + (2 if self.wide_routed else 1) * self.sf_tmem_bank_cols
        self.tmem_cols = max(32, 1 << (tmem_cols - 1).bit_length())
        if self.tmem_cols > 512:
            raise ValueError('NVFP4 TMEM footprint exceeds 512 columns')
        if self.accum_stages > ACCUM_BARRIER_STAGES:
            raise ValueError('epilogue stages exceed the reserved accumulator barriers')
        self.sf_block_m = role_config.sf_block_m
        self.dispatch_warps = role_config.routing_warps
        dispatch_registers = 48 if local_experts <= 64 else 96
        role_registers = (
            self.dispatch_warps * 32 * dispatch_registers if role == 1 else
            (128 if shared_only else 256) * self.non_epi_registers + 256 * self.epi_registers if role == 2 else
            128 * dispatch_registers + (COMBINE_WARPS * 32) * self.epi_registers)
        if role_registers > 64512:
            raise ValueError('role register allocation exceeds the SM budget')
        self.pull_bytes = role_config.pull_bytes
        if role == 3 and finalize_output:
            if combine_geometry is None:
                raise ValueError('finalize requires host combine geometry')
            (self.combine_chunks, self.combine_chunk_bytes,
             self.combine_uint4_per_lane) = combine_geometry
            # Size fused output work independently of the expert-cleanup grid.
            self.finalize_sms = min(
                compute_sms,
                max(FINALIZE_GRID_FLOOR,
                    (num_tokens * self.combine_chunks + (COMBINE_WARPS - 1)) //
                    COMBINE_WARPS))
        self.shared_layout = role_config.shared_layout
        if sf_ring_tokens is None:
            sf_ring_tokens = scale_buffer_rows(ring_tokens)
        layout = NVFP4GCBufferLayout(num_ranks, num_ranks * local_experts, capacity, topk,
                                hidden, intermediate, ring_tokens, sf_ring_tokens,
                                shared_experts, routed_input_row=routed_input_row)
        self.input_row_bytes = layout.input_row_bytes
        self.input_x_stride = self.input_row_bytes or hidden // 2
        if role == 1 and self.input_row_bytes and self.pull_bytes != self.input_row_bytes:
            raise ValueError('routed input row does not fit the dispatch pull slab')
        self.pull_chunks = (1 if self.input_row_bytes and role == 1 else
                            hidden // 2 // self.pull_bytes)
        views = layout.views
        self.topk_offset_words = views['topk_idx'].offset // 4
        self.input_x_words = views['x'].offset // 4
        self.input_sf_words = views['x_sf'].offset // 4
        self.input_gsf_words = views['x_gsf'].offset // 4
        self.l1_gsf_words = views['l1_act_gsf'].offset // 4
        self.input_weight_words = views['topk_weights'].offset // 4
        self.l1_x_words = layout.views['l1_acts'].offset // 4
        self.l1_sf_words = layout.views['l1_acts_sf'].offset // 4
        self.l1_weight_words = layout.views['l1_topk_weights'].offset // 4
        self.l2_x_words = layout.views['l2_acts'].offset // 4
        self.l2_sf_words = layout.views['l2_acts_sf'].offset // 4
        self.shared_l2_x_words = layout.views['shared_l2_acts'].offset // 4
        self.shared_l2_sf_words = layout.views['shared_l2_acts_sf'].offset // 4
        self.shared_sf_tokens = views['shared_l1_acts_sf'].shape[0]
        self.max_shared_blocks = layout.max_shared_blocks if shared_experts else 0
        self.combine_words = layout.views['combine_tokens'].offset // 4
        self.metadata_words = layout.workspace_offsets['token_src_metadata'] // 4
        self.ring_tokens = layout.ring_tokens
        self.sf_ring_tokens = layout.sf_ring_tokens
        self.ring_blocks = layout.ring_tokens // block_m
        sf_block_m = self.sf_block_m
        sf_row_max = max((t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)
                         for t in range(block_m))
        sf_even_row_max = max((t & ~127) + (t & 31) * 4 + ((t >> 5) & 3)
                              for t in range(0, block_m, 2))
        last_ring_sf_row = (self.ring_blocks - 1) * sf_block_m
        l1_sf_local_max = ((hidden // 64 - 1) * self.sf_ring_tokens +
                           last_ring_sf_row + sf_row_max)
        routed_w1_sf_local_max = 4 * (
            (intermediate // 64 - 1) * self.sf_ring_tokens +
            last_ring_sf_row + sf_even_row_max) + 19
        self.wide_l1_sf = (l1_sf_local_max > 0xffffffff or
                           self.l1_sf_words + l1_sf_local_max > 0xffffffff)
        self.wide_routed_w1_sf = routed_w1_sf_local_max > 0xffffffff
        self.wide_shared_w1_sf = False
        if shared_experts > 0:
            last_shared_sf_row = ((capacity + block_m - 1) // block_m - 1) * sf_block_m
            shared_w1_sf_local_max = 4 * (
                (shared_experts * intermediate // 128 - 1) *
                self.shared_sf_tokens + last_shared_sf_row + sf_even_row_max) + 19
            self.wide_shared_w1_sf = shared_w1_sf_local_max > 0xffffffff

    @cute.jit
    def _paired_weight_sf(self, phase: Uint32) -> Uint32:
        paired = Uint32(int(self.paired_sf_w1))
        if cutlass.const_expr(self.paired_sf_w1 != self.paired_sf_w2):
            if phase == Uint32(GCBlockPhase.Linear2):
                paired = Uint32(int(self.paired_sf_w2))
        return paired

    @cute.jit
    def _initialize_shared_storage(self, slab: cute.Pointer,
                                    physical_warp: Uint32, lane: Uint32) -> None:
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if physical_warp == 0:
            if elect_one_sync():
                if cutlass.const_expr(self.role == 1):
                    bulk_zero_shared(
                        slab + self.shared_layout.expert_counts,
                        Uint32(((self.num_ranks * self.local_experts * 4 + 1023) //
                                1024) * 1024))
        elif physical_warp == 1:
            if cutlass.const_expr(self.role == 1):
                bars = cute.recast_ptr(slab + self.shared_layout.dispatch_bars, dtype=Uint64)
                for index in cutlass.range(
                        Int32(lane), Int32(self.dispatch_warps), Int32(32), unroll_full=True):
                    cute.arch.mbarrier_init(bars + index, 1)
            cute.arch.mbarrier_init_fence()
        elif physical_warp == 2:
            # CuTe 4.8.1's single-thread-per-CTA docstring is conservative
            # for disjoint barriers; the wrapper does not elect a lane.
            # Each object below has exactly one initializer. Every such
            # lane executes the init fence before the cluster rendezvous
            # publishes initialization to consumers. The constructor's
            # math_stages <= 32 bound keeps all stages within one warp.
            if cutlass.const_expr(self.role == 2):
                cta_rank, _, _ = cute.arch.block_in_cluster_idx()
                data_full = cute.recast_ptr(slab + self.shared_layout.data_full, dtype=Uint64)
                data_empty = cute.recast_ptr(slab + self.shared_layout.data_empty, dtype=Uint64)
                if lane < self.math_stages:
                    raw_bars = cute.recast_ptr(slab + self.shared_layout.scale_ready, dtype=Uint64)
                    cute.arch.mbarrier_init(raw_bars + lane, 1)
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(data_full + lane, 4 if self.shared_only else 12)
                    cute.arch.mbarrier_init(data_empty + lane, 1)
                accum_full = cute.recast_ptr(slab + self.shared_layout.accum_full, dtype=Uint64)
                accum_empty = cute.recast_ptr(slab + self.shared_layout.accum_empty, dtype=Uint64)
                if lane < self.accum_stages:
                    cute.arch.mbarrier_init(accum_full + lane, 1)
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(accum_empty + lane, TASK_EMPTY_CONSUMERS)
                full = cute.recast_ptr(slab + self.shared_layout.task_full, dtype=Uint64)
                empty = cute.recast_ptr(slab + self.shared_layout.task_empty, dtype=Uint64)
                if lane < 2:
                    cute.arch.mbarrier_init(full + lane, 1)
                    if cta_rank == 0:
                        cute.arch.mbarrier_init(empty + lane, TASK_EMPTY_CONSUMERS)
            elif cutlass.const_expr(self.role == 3):
                combine = cute.recast_ptr(slab + self.shared_layout.combine_bars, dtype=Uint64)
                if lane < COMBINE_WARPS:
                    cute.arch.mbarrier_init(combine + lane, 1)
            cute.arch.mbarrier_init_fence()
        elif physical_warp == 3:
            if cutlass.const_expr(self.role == 2):
                tptr = cute.recast_ptr(slab + self.shared_layout.tmem_ptr, dtype=Uint32)
                cute.arch.alloc_tmem(self.tmem_cols, tptr, is_two_cta=True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        # On the primary launch-order edge, dispatch may still be moving
        # activations. Routed acquires its counts and tiles separately, and
        # shared W1 reads prepared input. Both may overlap those transfers.
        if cutlass.const_expr(not self.dispatch_launch_order):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def _role3_dispatch(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
                        rank_idx: Uint32, tid: Uint32,
                        block: Uint32, recv_ptr: cute.Pointer, stats: cute.Tensor,
                        ready_epoch: Uint64) -> None:
        # Publish completed peer FC2 stores even with no routed tokens.
        # Epochs distinguish late old publications without resetting ready.
        if block == 0 and tid < self.num_ranks:
            dst = cute.make_ptr(
                Uint64, mapped_peer_base(peer_ptrs, Uint32(tid), self.num_ranks) +
                Uint64(SIGNAL_OFFSETS['combine_ready_grid_idx']) +
                Uint64(rank_idx * 8), cute.AddressSpace.gmem,
                assumed_align=8)
            st_release_sys_u64(dst, ready_epoch)
        # Dual-buffered receive sums: this replay consumes the generation
        # selected by the persistent parity word; the bump below flips it
        # for the next replay, and role 1 of the replay that retires this
        # generation clears it at entry.
        gen = Uint32(ready_epoch - Uint64(1)) & Uint32(1)
        recv_ptr = recv_ptr + gen * Uint32(self.local_experts * 2)
        # Role1 acquired every expert sum, including zero-count experts,
        # before publishing this summary. Normal graph completion dependencies
        # also retire every role2 ring access before this footer executes.
        pool_blocks = signals[SIGNAL_OFFSETS['routed_pool_blocks'] // 4]
        # All CTAs use the immutable role1 epoch, so block0 may flip parity
        # without a grid-wide cache-completion barrier. The next dispatch
        # clears this bank only after the entire local finalize grid ends.
        # That clear precedes count publication; all-rank sum acquires in
        # the intervening call order it before any peer can publish into
        # the same bank again. Zero-count experts must join too.
        if block == Uint32(0) and tid == Uint32(0):
            red_gpu_add_u32(
                signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4,
                Uint32(1))
        warpgroup_reg_dealloc(48 if self.local_experts <= 64 else 96)

        if block == 0:
            send_off = SIGNAL_OFFSETS['expert_send_count'] // 4
            for expert_iter in cutlass.range(
                    Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                    128, unroll_full=True):
                expert_idx = Uint32(expert_iter)
                st_global_u64(signals.iterator + send_off + expert_idx * Uint32(2),
                              Uint64(0))
            if tid // Uint32(32) == Uint32(0):
                if elect_one_sync():
                    for locality in cutlass.range(2, unroll_full=True):
                        signals[SIGNAL_OFFSETS['l1_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['l2_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['shared_l1_task_count'] // 4 + locality] = Uint32(0)
                        signals[SIGNAL_OFFSETS['shared_l2_task_count'] // 4 + locality] = Uint32(0)
            cute.arch.sync_warp()
            shared_block = Uint32(tid)
            while shared_block < Uint32(self.max_shared_blocks):
                signals[SIGNAL_OFFSETS['shared_l2_full_count'] // 4 +
                        shared_block] = Uint32(0)
                shared_block += Uint32(128)
            cute.arch.sync_warp()
        if cutlass.const_expr(self.has_stats):
            local_expert = block * Uint32(128) + tid
            while local_expert < Uint32(self.local_experts):
                received = Uint32(ld_global_u64(recv_ptr + local_expert * Uint32(2)))
                red_gpu_add_s32(stats.iterator + local_expert, Int32(received))
                local_expert += Uint32(self.finalize_sms * 128)

        # The padded expert ranges concatenate to [0,P). Modulo R, their
        # used slots are exactly [0,min(P,R)); clear each of those slots once.
        ring_block = block * Uint32(128) + tid
        while ring_block < min(pool_blocks, Uint32(self.ring_blocks)):
            signals[SIGNAL_OFFSETS['l1_full_count'] // 4 + ring_block] = Uint32(0)
            signals[SIGNAL_OFFSETS['l1_empty_count'] // 4 + ring_block] = Uint32(0)
            mask = signals.iterator + SIGNAL_OFFSETS['l2_full_mask'] // 4 + ring_block * Uint32(4)
            st_global_u64(mask, Uint64(0))
            st_global_u64(mask + Uint32(2), Uint64(0))
            signals[SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block] = Uint32(0)
            ring_block += Uint32(self.finalize_sms * 128)

        # The former tail NVLink barrier (tag 2) is gone: the receive
        # signals are dual-buffered by recv_parity, so peers' next publish
        # targets the alternate generation and ordering is carried by the
        # all-expert sum acquires in the intervening call. Selected-peer
        # ready acquires protect each source's single-buffer inputs/indices.

    @cute.jit
    def _role3_combine(self, signals: cute.Tensor, rank_idx: Uint32,
                       num_tokens: Uint32, y_out: cute.Tensor,
                       block, physical_warp, lane,
                       combine_smem: cute.Pointer,
                       combine_bars: cute.Pointer, ready_epoch: Uint64) -> None:
        combine_chunks = self.combine_chunks
        chunk_bytes = self.combine_chunk_bytes
        u4_per_lane = self.combine_uint4_per_lane
        warpgroup_reg_alloc(self.epi_registers)
        epi_warp = Uint32(physical_warp - 4)
        ready = signals.iterator + SIGNAL_OFFSETS['combine_ready_grid_idx'] // 4
        if cutlass.const_expr(not self.finalize_output):
            # No token reduction exists to carry selected-peer acquires.
            peer = epi_warp
            while peer < Uint32(self.num_ranks):
                wait_sys_u64_eq(ready + peer * 2, ready_epoch, rank_idx, peer)
                peer += Uint32(COMBINE_WARPS)
            sync_aligned(COMBINE_WARPS * 32, 2)
        if cutlass.const_expr(self.finalize_output):
            # One warp owns a token chunk. Every routed slot of the chunk is
            # fetched into its own plane under a single barrier so the
            # reduction exposes one TMA latency instead of one per slot. The
            # output plane aliases slot 0 and is retired before the next
            # chunk overwrites it.
            combine = cute.recast_ptr(
                signals.iterator, dtype=Uint8) + \
                Uint64(self.combine_words) * Uint64(4)
            output = cute.recast_ptr(y_out.iterator, dtype=Uint8)
            routes = cute.recast_ptr(
                signals.iterator + self.topk_offset_words, dtype=Uint64)
            combine_slots = self.topk + (1 if self.shared_experts > 0 else 0)
            # Keep the historical reduction order: shared slot, then routes.
            slot_of = ([self.topk] if self.shared_experts > 0 else []) + \
                list(range(self.topk))
            store_smem = combine_smem + Uint32(epi_warp * chunk_bytes)
            store_words = cute.recast_ptr(store_smem, dtype=Uint32)
            bar = combine_bars + epi_warp
            phase = Uint32(0)
            token_chunk = epi_warp * Uint32(self.finalize_sms) + block
            if cutlass.const_expr(self.shared_experts > 0):
                if token_chunk < num_tokens * Uint32(combine_chunks):
                    _initialize_private_combine_bar(bar)
            while token_chunk < num_tokens * Uint32(combine_chunks):
                token = token_chunk // Uint32(combine_chunks)
                chunk = token_chunk % Uint32(combine_chunks)
                chunk_offset = chunk * Uint32(chunk_bytes)
                lane_valid = False
                routed_peer = Uint32(0)
                if lane < self.topk:
                    routed_expert = routes[token * Uint32(self.topk) + lane]
                    lane_valid = routed_expert < \
                        Uint64(self.num_ranks * self.local_experts)
                    if lane_valid:
                        routed_peer = Uint32(routed_expert) // Uint32(self.local_experts)
                # All lanes vote; invalid routes never form a peer pointer.
                # Duplicate owners may acquire the same publication twice.
                peer_ready = not lane_valid
                wait_start = read_clock64()
                while cute.arch.vote_ballot_sync(peer_ready) != Uint32(0xffffffff):
                    if lane_valid and not peer_ready:
                        peer_ready = ld_acquire_sys_u64(
                            ready + routed_peer * Uint32(2)) == ready_epoch
                    if Uint64(read_clock64() - wait_start) >= Uint64(WAIT_TIMEOUT_CYCLES):
                        if not peer_ready:
                            cute.printf('GC token readiness timeout rank={} peer={}',
                                        rank_idx, routed_peer)
                            device_trap()
                # Transfer selected-lane acquires to the elected TMA loader.
                cute.arch.sync_warp()
                if cutlass.const_expr(self.shared_experts > 0):
                    if lane == self.topk:
                        lane_valid = True
                mask = Uint32(cute.arch.vote_ballot_sync(lane_valid))
                # Retire the previous chunk's output before any fetch plane
                # reuses the aliased slot-0 region, also when this chunk has
                # no valid route and only writes zeros. The wait is per-thread
                # and only the elected lane issued the store, so converge the
                # warp before any lane touches the plane.
                tma_store_wait_0()
                cute.arch.sync_warp()
                if mask != Uint32(0):
                    if elect_one_sync():
                        expect = Uint32(0)
                        for g in cutlass.range_constexpr(combine_slots):
                            if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                expect += Uint32(chunk_bytes)
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, expect)
                        for g in cutlass.range_constexpr(combine_slots):
                            if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                                src = combine + \
                                    (Uint64(slot_of[g]) * Uint64(self.capacity) +
                                     Uint64(token)) * Uint64(self.hidden * 2) + \
                                    Uint64(chunk_offset)
                                bulk_g2s_1d(
                                    combine_smem +
                                    (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) *
                                    Uint32(chunk_bytes), src,
                                    Uint32(chunk_bytes), bar)
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_wait(bar, phase)
                    phase ^= Uint32(1)
                reduced = cute.make_rmem_tensor((u4_per_lane * 8,), Float32)
                for index in cutlass.range_constexpr(u4_per_lane * 8):
                    reduced[index] = Float32(0)
                for g in cutlass.range_constexpr(combine_slots):
                    if ((mask >> Uint32(slot_of[g])) & Uint32(1)) != Uint32(0):
                        load_words = cute.recast_ptr(
                            combine_smem + (Uint32(slot_of[g]) * Uint32(COMBINE_WARPS) + epi_warp) *
                            Uint32(chunk_bytes), dtype=Uint32)
                        for j in cutlass.range_constexpr(u4_per_lane):
                            words = ld_shared_u32x4(
                                load_words + (j * 32 + lane) * 4)
                            for q in cutlass.range_constexpr(4):
                                packed = words[q]
                                reduced[j * 8 + q * 2] = \
                                    accumulate_bf16_into_f32(
                                        reduced[j * 8 + q * 2],
                                        Uint16(packed & Uint32(0xffff)))
                                reduced[j * 8 + q * 2 + 1] = \
                                    accumulate_bf16_into_f32(
                                        reduced[j * 8 + q * 2 + 1],
                                        Uint16(packed >> Uint32(16)))
                cute.arch.fence_view_async_shared()

                for j in cutlass.range_constexpr(u4_per_lane):
                    packed_words = cute.make_rmem_tensor((4,), Uint32)
                    for q in cutlass.range_constexpr(4):
                        packed_words[q] = pack_bf16_pair(
                            reduced[j * 8 + q * 2],
                            reduced[j * 8 + q * 2 + 1])
                    st_shared_u32x4(
                        store_words + (j * 32 + lane) * 4,
                        packed_words[0], packed_words[1],
                        packed_words[2], packed_words[3])
                cute.arch.sync_warp()
                if elect_one_sync():
                    tma_store_fence()
                    dst = output + Uint64(token) * \
                        Uint64(self.hidden * 2) + Uint64(chunk_offset)
                    bulk_s2g_1d(dst, store_smem, Uint32(chunk_bytes))
                    tma_store_arrive()
                cute.arch.sync_warp()
                token_chunk += Uint32(self.finalize_sms * COMBINE_WARPS)


    @cute.kernel
    def kernel(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
               rank_idx: Uint32, num_tokens: Uint32,
               tensor_maps=None, y_out=None, stats=None,
               activation_clamp=None, activation_alpha=None,
               tensor_map_1=None, tensor_map_2=None, tensor_map_3=None,
               tensor_map_4=None, tensor_map_5=None, tensor_map_6=None,
               tensor_map_7=None, tensor_map_8=None, tensor_map_9=None,
               tensor_map_10=None, tensor_map_11=None, tensor_map_12=None,
               tensor_map_13=None, tensor_map_14=None, tensor_map_15=None,
               tensor_map_16=None, tensor_map_17=None):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        physical_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid % 32

        if cutlass.const_expr(self.role == 1):
            # First count local routes, reserve a distinct source-index span,
            # then publish the receive count only after writing that span.
            # Route each global expert to its owner rank and local expert.
            # Each local expert has an independent receive count and a padded
            # pool-block prefix; ring slots remain shared by all experts.
            dispatch_smem = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(
                dispatch_smem.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
            expert_token_count = cute.recast_ptr(
                slab + self.shared_layout.expert_counts, dtype=Uint32)
            pull = cute.recast_ptr(slab + self.shared_layout.pull, dtype=Uint32)
            pull_bar = cute.recast_ptr(slab + self.shared_layout.dispatch_bars, dtype=Uint64)
            self._initialize_shared_storage(slab, Uint32(physical_warp), Uint32(lane))
            warpgroup_reg_dealloc(48 if self.local_experts <= 64 else 96)
            # Dual-buffered receive signals: replay N publishes and reads
            # generation parity & 1; role 3 flips the persistent parity
            # word after consuming each replay, and the replay that retires
            # a generation clears it here, so no cross-rank tail barrier is
            # needed.  Role 3 reads the epoch published below instead of a
            # grid barrier.
            parity = ld_volatile_u32(
                signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4)
            retired = (parity + Uint32(1)) & Uint32(1)
            gen = parity & Uint32(1)
            if block == Uint32(0):
                if tid == Uint32(0):
                    # The normal role1 -> role3 graph completion dependency
                    # makes this plain store visible; role3 never polls it
                    # concurrently with this dispatch.
                    signals[SIGNAL_OFFSETS['role3_epoch'] // 4] = parity + Uint32(1)
                retired_sum = signals.iterator + \
                    SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                    retired * Uint32(self.local_experts * 2)
                for retired_iter in cutlass.range(
                        Uint32(tid), Uint32(self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    st_global_u64(
                        retired_sum + Uint32(retired_iter) * Uint32(2), Uint64(0))
                retired_recv = signals.iterator + \
                    SIGNAL_OFFSETS['expert_recv_count'] // 4 + \
                    retired * Uint32(self.num_ranks * self.local_experts * 2)
                for retired_iter in cutlass.range(
                        Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    st_global_u64(
                        retired_recv + Uint32(retired_iter) * Uint32(2), Uint64(0))
            recv_ptr = signals.iterator + SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 + \
                gen * Uint32(self.local_experts * 2)
            send_ptr = signals.iterator + SIGNAL_OFFSETS['expert_send_count'] // 4
            routes = cute.make_tensor(
                cute.recast_ptr(signals.iterator + self.topk_offset_words, dtype=Uint64),
                cute.make_layout((self.capacity * self.topk,)))
            source_idx = cute.make_tensor(
                cute.recast_ptr(signals.iterator + SIGNAL_OFFSETS['size'] // 4,
                                dtype=Uint32),
                cute.make_layout((self.num_ranks * self.local_experts * self.capacity,)))
            # Reference read_topk_idx: adjacent lanes own adjacent topk
            # entries, so one warp processes floor(32 / topk) tokens per
            # iteration. Lanes past that whole-token group stay inactive.
            tokens_per_warp = 32 // self.topk
            active_route_lanes = tokens_per_warp * self.topk
            route_base = Uint32((block * self.dispatch_warps + physical_warp) *
                                tokens_per_warp)
            route_stride = self.dispatch_sms * self.dispatch_warps * tokens_per_warp
            # CTA 0 owns every route in the first input stripe, including empty input.
            single_cta_routes = num_tokens <= Uint32(self.dispatch_warps * tokens_per_warp)
            if not single_cta_routes:
                for route_iter in cutlass.range(
                        route_base, num_tokens, route_stride, unroll_full=True):
                    route_base = Uint32(route_iter)
                    route_token = route_base + Uint32(lane // self.topk)
                    token_topk = route_base * Uint32(self.topk) + Uint32(lane)
                    if lane < active_route_lanes and route_token < num_tokens:
                        expert = routes[token_topk]
                        if expert < Uint64(self.num_ranks * self.local_experts):
                            atom_shared_add_u32(expert_token_count + Uint32(expert),
                                                Uint32(1))
                    cute.arch.sync_warp()
                cute.arch.sync_threads()
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    expert_idx = Uint32(expert_iter)
                    old_send = atom_add_u64(
                        send_ptr + expert_idx * Uint32(2),
                        (Uint64(1) << 32) | Uint64(expert_token_count[expert_idx]))
                    expert_token_count[expert_idx] = Uint32(old_send)
                cute.arch.sync_threads()
            route_base = Uint32((block * self.dispatch_warps + physical_warp) *
                                tokens_per_warp)
            for route_iter in cutlass.range(
                    route_base, num_tokens, route_stride, unroll_full=True):
                route_base = Uint32(route_iter)
                route_token = route_base + Uint32(lane // self.topk)
                token_topk = route_base * Uint32(self.topk) + Uint32(lane)
                if lane < active_route_lanes and route_token < num_tokens:
                    expert = routes[token_topk]
                    if expert < Uint64(self.num_ranks * self.local_experts):
                        dst_rank = Uint32(expert) // Uint32(self.local_experts)
                        dst_local = Uint32(expert) % Uint32(self.local_experts)
                        slot = atom_shared_add_u32(
                            expert_token_count + Uint32(expert), Uint32(1))
                        dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                        dst_index = cute.make_ptr(
                            Uint32, dst_base + Uint64(SIGNAL_OFFSETS['size']) +
                            Uint64(((dst_local * Uint32(self.num_ranks) + rank_idx) *
                                    Uint32(self.capacity) +
                                    slot) *
                                   Uint32(4)), cute.AddressSpace.gmem)
                        dst_index[0] = token_topk
                cute.arch.sync_warp()
            if single_cta_routes:
                # Only CTA 0 wrote routes; its barrier imports every route store before publication.
                cute.arch.sync_threads()
            else:
                grid_sync(signals, Uint32(block), Uint32(tid), self.dispatch_sms, 0)
            if block == 0:
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    expert_idx = Uint32(expert_iter)
                    dst_rank = expert_idx // Uint32(self.local_experts)
                    dst_local = expert_idx % Uint32(self.local_experts)
                    dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                    status = Uint64(0)
                    if single_cta_routes:
                        status = (Uint64(self.dispatch_sms) << 32) | Uint64(expert_token_count[expert_idx])
                    else:
                        status = ld_global_u64(send_ptr + expert_idx * Uint32(2))
                    remote_count = cute.make_ptr(
                        Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count']) +
                        Uint64(gen * Uint32(self.num_ranks * self.local_experts * 8)) +
                        Uint64((rank_idx * Uint32(self.local_experts) + dst_local) *
                               Uint32(8)), cute.AddressSpace.gmem,
                        assumed_align=8)
                    # Value-driven skip: a zero-token expert slot already reads
                    # zero through the retired-generation clear at this role's
                    # entry (the next-but-one replay publishes into this bank),
                    # so only nonzero counts need a remote plain store.  The
                    # join fence and the relaxed reductions below are unchanged.
                    if (status & Uint64(0xffffffff)) != Uint64(0):
                        st_global_u64(remote_count, status & Uint64(0xffffffff))
                # The preceding CTA or grid barrier orders all route writes.
                # Join the peer count stores before publishing completion.
                cute.arch.sync_threads()
                fence_acq_rel_sys()
                for expert_iter in cutlass.range(
                        Uint32(tid), Uint32(self.num_ranks * self.local_experts),
                        self.dispatch_warps * 32, unroll_full=True):
                    expert_idx = Uint32(expert_iter)
                    dst_rank = expert_idx // Uint32(self.local_experts)
                    dst_local = expert_idx % Uint32(self.local_experts)
                    dst_base = mapped_peer_base(peer_ptrs, dst_rank, self.num_ranks)
                    status = Uint64(0)
                    if single_cta_routes:
                        status = (Uint64(self.dispatch_sms) << 32) | Uint64(expert_token_count[expert_idx])
                    else:
                        status = ld_global_u64(send_ptr + expert_idx * Uint32(2))
                    remote_sum = cute.make_ptr(
                        Uint64, dst_base + Uint64(SIGNAL_OFFSETS['expert_recv_count_sum']) +
                        Uint64(gen * Uint32(self.local_experts * 8)) +
                        Uint64(dst_local * Uint32(8)),
                        cute.AddressSpace.gmem, assumed_align=8)
                    red_relaxed_sys_add_u64(remote_sum, status)
            cute.arch.sync_threads()
            # Each per-expert acquire below imports every rank's route/count
            # stores, replacing the dispatch rank barrier. Include zero-token
            # experts: this join orders prior combine reads before new FC2
            # stores, and generation N's clear before N+2 can publish.
            # GCMoEScheduler::fetch_expert_recv_count: each lane caches
            # expert wave*32+lane, including zero for padded lanes.
            expert_counts = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            for wave in cutlass.range_constexpr(
                    (self.local_experts + 31) // 32):
                expert_idx = Uint32(wave * 32) + lane
                observed = Uint64(0)
                if expert_idx < Uint32(self.local_experts):
                    wait_start = read_clock64()
                    while Uint32(observed >> 32) != Uint32(
                            self.dispatch_sms * self.num_ranks):
                        # Pure acquire polling: the load that observes the
                        # terminal value is itself the exit acquire (same
                        # synchronizes-with edge as the former re-read), so
                        # no second read is needed on loop exit.
                        observed = ld_acquire_sys_u64(
                            recv_ptr + expert_idx * Uint32(2))
                        if Uint64(read_clock64() - wait_start) >= Uint64(self.recv_timeout_cycles):
                            if block == Uint32(0):
                                cute.printf(
                                    'GC recv-count timeout role=1 rank={} expert={} gen={} observed_hi={} expected={}',
                                    rank_idx, expert_idx, gen, Uint32(observed >> 32),
                                    self.dispatch_sms * self.num_ranks)
                            device_trap()
                expert_counts[wave] = Uint32(observed)
            cute.arch.sync_warp()

            if block == Uint32(0) and physical_warp == Uint32(0):
                own_pool_blocks = Uint32(0)
                for wave in cutlass.range_constexpr(
                        (self.local_experts + 31) // 32):
                    own_pool_blocks += (expert_counts[wave] +
                                        Uint32(self.block_m - 1)) // Uint32(self.block_m)
                total_pool_blocks = cute.arch.warp_redux_sync(own_pool_blocks, 'add')
                if lane == Uint32(0):
                    signals[SIGNAL_OFFSETS['routed_pool_blocks'] // 4] = total_pool_blocks
                    # The preceding warp sync joins each expert's system
                    # acquire before this local scheduler publication.
                    st_release_gpu_u64(
                        signals.iterator + SIGNAL_OFFSETS['routed_count_ready'] // 4,
                        (Uint64(parity + Uint32(1)) << 32) | Uint64(total_pool_blocks))

            # One global warp cursor traverses concatenated, unpadded expert
            # tokens; the pool-block prefix advances by each expert's padded
            # M-block count. Only the TMA and final L1 release elect a lane.
            token_idx = Uint32(block) * Uint32(self.dispatch_warps) + Uint32(physical_warp)
            current_expert = Int32(-1)
            expert_start = Uint32(0)
            expert_end = Uint32(0)
            pool_block_offset = Uint32(0)
            pull_phase = Uint32(0)
            rank_waves = (self.num_ranks + 31) // 32
            current_expert, expert_start, expert_end, pool_block_offset = \
                advance_expert(
                    expert_counts, token_idx, current_expert, expert_start,
                    expert_end, pool_block_offset, lane, self.local_experts,
                    self.block_m)
            while current_expert < Int32(self.local_experts):
                received = expert_end - expert_start
                pull_token = token_idx - expert_start
                pool_block = pool_block_offset + pull_token // self.block_m
                pool_token = pool_block * Uint32(self.block_m) + pull_token % Uint32(self.block_m)
                ring_block = pool_block % self.ring_blocks
                generation = pool_block // self.ring_blocks

                # Prefix-sum source counts in warp-sized batches. The lane
                # owning pull_token supplies both the source and its local slot.
                src_rank = Uint32(0)
                src_slot = Uint32(0)
                wave_base = Uint32(0)
                for wave in cutlass.range_constexpr(rank_waves):
                    source_rank = Uint32(wave * 32) + lane
                    count = Uint32(0)
                    if source_rank < Uint32(self.num_ranks):
                        count_ptr = (signals.iterator + SIGNAL_OFFSETS['expert_recv_count'] // 4 +
                                     gen * Uint32(self.num_ranks * self.local_experts * 2) +
                                     (source_rank * Uint32(self.local_experts) +
                                      Uint32(current_expert)) * Uint32(2))
                        count = Uint32(ld_global_u64(count_ptr))
                    end = wave_base + warp_inclusive_sum(count, lane)
                    start = end - count
                    mask = Uint32(cute.arch.vote_ballot_sync(
                        (start <= pull_token) & (pull_token < end)))
                    if mask != Uint32(0):
                        source_lane = warp_nth_set_bit(mask, Uint32(1))
                        src_rank = Uint32(wave * 32) + source_lane
                        src_slot = pull_token - cute.arch.shuffle_sync(start, source_lane)
                    if cutlass.const_expr(wave + 1 < rank_waves):
                        wave_base = cute.arch.shuffle_sync(end, 31)
                token_topk = source_idx[(Uint32(current_expert) * Uint32(self.num_ranks) +
                                         src_rank) * Uint32(self.capacity) + src_slot]
                src_token = token_topk // Uint32(self.topk)
                topk_slot = token_topk % Uint32(self.topk)
                if generation > 0:
                    empty_ptr = signals.iterator + \
                        SIGNAL_OFFSETS['l1_empty_count'] // 4 + ring_block
                    target = generation * (2 * self.intermediate // 128)
                    while ld_acquire_gpu_u32(empty_ptr) < target:
                        pass
                src_base = mapped_peer_base(peer_ptrs, src_rank, self.num_ranks)
                src_x = cute.make_ptr(
                    Uint32, src_base + Uint64(self.input_x_words * 4) +
                    Uint64(src_token) * Uint64(self.input_x_stride),
                    cute.AddressSpace.gmem, assumed_align=16)
                dst_x = cute.recast_ptr(
                    cute.recast_ptr(signals.iterator, dtype=Uint8) +
                    Uint64(self.l1_x_words) * Uint64(4) +
                    Uint64(pool_token % self.ring_tokens) * Uint64(self.hidden // 2),
                    dtype=Uint32)
                warp_pull = pull + physical_warp * (self.pull_bytes // 4)
                warp_bar = pull_bar + physical_warp
                pull_leader = elect_one_sync()
                if cutlass.const_expr(self.input_row_bytes != 0):
                    if pull_leader:
                        # The recv-count acquire precedes the async read of
                        # the source's current input row.
                        global_async_proxy_fence()
                        cute.arch.mbarrier_arrive_and_expect_tx(warp_bar, self.pull_bytes)
                        bulk_g2s_1d(warp_pull, src_x, Uint32(self.pull_bytes), warp_bar)
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_wait(warp_bar, pull_phase)
                    pull_phase ^= Uint32(1)
                    if pull_leader:
                        # The DMA and the SF loads below both read the row.
                        bulk_s2g_1d(dst_x, warp_pull, Uint32(self.hidden // 2))
                        cute.arch.cp_async_bulk_commit_group()
                else:
                    if pull_leader:
                        for chunk in cutlass.range_constexpr(self.pull_chunks):
                            byte_words = chunk * (self.pull_bytes // 4)
                            bulk_g2s_1d(warp_pull, src_x + byte_words,
                                         Uint32(self.pull_bytes), warp_bar)
                            cute.arch.mbarrier_arrive_and_expect_tx(warp_bar, self.pull_bytes)
                            if chunk + 1 < self.pull_chunks:
                                cute.arch.mbarrier_wait(warp_bar, pull_phase)
                                pull_phase ^= Uint32(1)
                                bulk_s2g_1d(dst_x + byte_words, warp_pull,
                                             Uint32(self.pull_bytes))
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0)
                    cute.arch.sync_warp()

                sf_row = ring_block * ((self.block_m + 127) // 128 * 128) + \
                    ((pull_token % self.block_m) & ~127) + \
                    ((pull_token % self.block_m) & 31) * 4 + \
                    (((pull_token % self.block_m) >> 5) & 3)
                remote_sf_base = src_base + Uint64(self.input_sf_words * 4) + \
                    Uint64(src_token) * Uint64(self.hidden // 64 * 4)
                weight = Uint32(0)
                if cutlass.const_expr(self.input_row_bytes == 0):
                    remote_weight = cute.make_ptr(
                        Uint32, src_base + Uint64(self.input_weight_words * 4) +
                        Uint64(token_topk) * Uint64(4), cute.AddressSpace.gmem)
                    weight = Uint32(remote_weight[0])
                sf_vectors = self.hidden // 256
                for q_round in cutlass.range(
                        (sf_vectors + 31) // 32, unroll_full=True):
                    q = q_round * 32 + lane
                    if q < sf_vectors:
                        if cutlass.const_expr(self.input_row_bytes != 0):
                            values = ld_shared_u32x4(
                                warp_pull + (self.input_sf_words - self.input_x_words) + q * 4)
                        else:
                            remote_vec = cute.make_ptr(
                                Uint32, remote_sf_base + Uint64(q * Uint32(16)),
                                cute.AddressSpace.gmem, assumed_align=16)
                            values = ld_global_u32x4(remote_vec)
                        for component in cutlass.range_constexpr(4):
                            sf_col = q * 4 + component
                            if cutlass.const_expr(self.wide_l1_sf):
                                l1_sf_bytes = cute.recast_ptr(
                                    signals.iterator, dtype=Uint8) + \
                                    Uint64(self.l1_sf_words) * Uint64(4)
                                sf_word = Uint64(sf_col) * \
                                    Uint64(self.sf_ring_tokens) + Uint64(sf_row)
                                cute.recast_ptr(
                                    l1_sf_bytes + sf_word * Uint64(4),
                                    dtype=Uint32)[0] = values[component]
                            else:
                                signals[self.l1_sf_words +
                                        sf_col * self.sf_ring_tokens + sf_row] = \
                                    values[component]
                # Scale bytes just written by these lanes are read by TMA.
                global_async_proxy_fence()
                cute.arch.sync_warp()
                if pull_leader:
                    if cutlass.const_expr(self.input_row_bytes != 0):
                        gsf = Uint32(warp_pull[self.input_gsf_words - self.input_x_words])
                        weight = Uint32(warp_pull[self.input_weight_words - self.input_x_words + topk_slot])
                    else:
                        remote_gsf = cute.make_ptr(
                            Uint32, src_base + Uint64(self.input_gsf_words * 4) +
                            Uint64(src_token) * Uint64(4), cute.AddressSpace.gmem)
                        gsf = remote_gsf[0]
                    signals[self.l1_gsf_words + pool_token % self.ring_tokens] = gsf
                    signals[self.l1_weight_words + pool_token % self.ring_tokens] = weight
                    signals[self.metadata_words + pool_token * 3] = src_rank
                    signals[self.metadata_words + pool_token * 3 + 1] = src_token
                    signals[self.metadata_words + pool_token * 3 + 2] = topk_slot
                    if cutlass.const_expr(self.input_row_bytes == 0):
                        # The last legacy G2S overlaps the weight and SF loads.
                        cute.arch.mbarrier_wait(warp_bar, pull_phase)
                        pull_phase ^= Uint32(1)
                        final_byte_words = (self.pull_chunks - 1) * (self.pull_bytes // 4)
                        bulk_s2g_1d(dst_x + final_byte_words, warp_pull,
                                     Uint32(self.pull_bytes))
                        cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)
                    is_last_token = token_idx == expert_end - Uint32(1)
                    full_increment = Uint32(self.block_m) - (pull_token % self.block_m) \
                        if is_last_token else Uint32(1)
                    red_release_gpu_add_u32(
                        signals.iterator + SIGNAL_OFFSETS['l1_full_count'] // 4 + ring_block,
                        Uint32(full_increment))
                cute.arch.sync_warp()
                token_idx += Uint32(self.dispatch_sms * self.dispatch_warps)
                current_expert, expert_start, expert_end, pool_block_offset = \
                    advance_expert(
                        expert_counts, token_idx, current_expert, expert_start,
                        expert_end, pool_block_offset, lane, self.local_experts,
                        self.block_m)
        elif cutlass.const_expr(self.role == 2):
            if physical_warp == 0:
                # Each descriptor has its own aligned by-value kernel
                # parameter, in the configuration's map order.
                prefetch_tensormap(tensor_maps.iterator)
                prefetch_tensormap(tensor_map_1.iterator)
                prefetch_tensormap(tensor_map_2.iterator)
                prefetch_tensormap(tensor_map_3.iterator)
                prefetch_tensormap(tensor_map_4.iterator)
                prefetch_tensormap(tensor_map_5.iterator)
                prefetch_tensormap(tensor_map_6.iterator)
                prefetch_tensormap(tensor_map_7.iterator)
                prefetch_tensormap(tensor_map_8.iterator)
                prefetch_tensormap(tensor_map_9.iterator)
                prefetch_tensormap(tensor_map_10.iterator)
                prefetch_tensormap(tensor_map_11.iterator)
                prefetch_tensormap(tensor_map_12.iterator)
                prefetch_tensormap(tensor_map_13.iterator)
                prefetch_tensormap(tensor_map_14.iterator)
                prefetch_tensormap(tensor_map_15.iterator)
                prefetch_tensormap(tensor_map_16.iterator)
                prefetch_tensormap(tensor_map_17.iterator)
            smem = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(
                smem.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
            full = cute.recast_ptr(slab + self.shared_layout.task_full, dtype=Uint64)
            empty = cute.recast_ptr(slab + self.shared_layout.task_empty, dtype=Uint64)
            task = cute.recast_ptr(slab + self.shared_layout.tasks, dtype=Uint32)
            cd_smem = slab + self.shared_layout.cd
            data_a = slab + self.shared_layout.data_a
            data_b = slab + self.shared_layout.data_b
            data_sfa = cute.recast_ptr(slab + self.shared_layout.data_sfa, dtype=Uint32)
            data_sfb = cute.recast_ptr(slab + self.shared_layout.data_sfb, dtype=Uint32)
            raw_data = slab + self.shared_layout.scale_raw
            raw_bars = cute.recast_ptr(slab + self.shared_layout.scale_ready, dtype=Uint64)
            epi_amax = cute.recast_ptr(slab + self.shared_layout.amax, dtype=Float32)
            data_full = cute.recast_ptr(slab + self.shared_layout.data_full, dtype=Uint64)
            data_empty = cute.recast_ptr(slab + self.shared_layout.data_empty, dtype=Uint64)
            accum_full = cute.recast_ptr(slab + self.shared_layout.accum_full, dtype=Uint64)
            accum_empty = cute.recast_ptr(slab + self.shared_layout.accum_empty, dtype=Uint64)
            tptr = cute.recast_ptr(slab + self.shared_layout.tmem_ptr, dtype=Uint32)
            cta_rank, _, _ = cute.arch.block_in_cluster_idx()
            self._initialize_shared_storage(slab, Uint32(physical_warp), Uint32(lane))
            # Warpgroup-uniform deallocation/allocation. The first WG
            # runs load/MMA/scheduler; the other two run epilogue.
            if physical_warp < 4 or physical_warp >= 12:
                warpgroup_reg_dealloc(self.non_epi_registers)
            else:
                warpgroup_reg_alloc(self.epi_registers)
            iteration = Uint32(0)
            l1_count_ptr = signals.iterator + SIGNAL_OFFSETS['l1_task_count'] // 4
            l2_count_ptr = signals.iterator + SIGNAL_OFFSETS['l2_task_count'] // 4
            shared_l1_count_ptr = signals.iterator + SIGNAL_OFFSETS['shared_l1_task_count'] // 4
            shared_l2_count_ptr = signals.iterator + SIGNAL_OFFSETS['shared_l2_task_count'] // 4
            expert_counts = cute.make_rmem_tensor(
                ((self.local_experts + 31) // 32,), Uint32)
            if cta_rank == 0 and physical_warp == 3:
                if cutlass.const_expr(self.shared_only):
                    schedule_shared_only(
                        task, full, empty, shared_l1_count_ptr, shared_l2_count_ptr,
                        Int32(lane), Int32(block), num_tokens, self.block_m, self.compute_sms,
                        self.hidden, self.intermediate, self.l1_clusters, self.l2_clusters)
                else:
                    # Role 3 advances parity after this compute grid ends.
                    parity = ld_volatile_u32(
                        signals.iterator + SIGNAL_OFFSETS['recv_parity'] // 4)
                    gen = parity & Uint32(1)
                    recv_ptr = (signals.iterator + SIGNAL_OFFSETS['expert_recv_count_sum'] // 4 +
                                gen * Uint32(self.local_experts * 2))
                    count_ready = signals.iterator + SIGNAL_OFFSETS['routed_count_ready'] // 4
                    epoch = parity + Uint32(1)
                    snapshot = ld_acquire_gpu_u64(count_ready)
                    wait_start = read_clock64()
                    while Uint32(snapshot >> 32) != epoch:
                        if Uint64(read_clock64() - wait_start) >= Uint64(self.recv_timeout_cycles):
                            if lane == 0:
                                cute.printf('GC recv-count timeout role=2 rank={} expected_epoch={} observed_epoch={}',
                                            rank_idx, epoch, Uint32(snapshot >> 32))
                            device_trap()
                        snapshot = ld_acquire_gpu_u64(count_ready)
                    schedule_tasks(
                        task, full, empty, recv_ptr, Uint32(snapshot),
                        l1_count_ptr, l2_count_ptr,
                        expert_counts,
                        iteration, Int32(lane),
                        self.block_m,
                        self.compute_sms,
                        self.hidden,
                        self.intermediate,
                        self.l1_clusters,
                        self.l2_clusters,
                        self.local_experts,
                        self.ring_blocks,
                    )
            # The same two-slot task stream drives both TMA producer warps
            # and the leader MMA warp. All three consume every valid phase.
            if physical_warp == 0:
                routed_hint = ld_peer_param_u64(peer_ptrs.iterator + L2_POLICY_WORD + 1)
                shared_hint = ld_peer_param_u64(peer_ptrs.iterator + L2_POLICY_WORD + 4)
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        pool_block = Uint32(task_words[task_stage * 8 + 4])
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        n_cluster = Uint32(task_words[task_stage * 8 + 3])
                        local_expert = Uint32(task_words[task_stage * 8 + 1])
                        is_shared = Uint32(1 if self.shared_only else 0)
                        stage_cache = shared_hint if is_shared != Uint32(0) else routed_hint
                        block_idx = pool_block % Uint32(self.ring_blocks)
                        if cutlass.const_expr(self.shared_experts > 0):
                            if is_shared != Uint32(0):
                                block_idx = pool_block
                        activation_map = tensor_maps.iterator
                        activation_sf_map = tensor_map_1.iterator
                        weight_map = tensor_map_2.iterator
                        weight_sf_map = tensor_map_3.iterator
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            activation_map = tensor_map_5.iterator
                            activation_sf_map = tensor_map_6.iterator
                            weight_map = tensor_map_7.iterator
                            weight_sf_map = tensor_map_8.iterator
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                activation_map = tensor_map_9.iterator
                                activation_sf_map = tensor_map_10.iterator
                                weight_map = tensor_map_11.iterator
                                weight_sf_map = tensor_map_12.iterator
                            elif task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                activation_map = tensor_map_14.iterator
                                activation_sf_map = tensor_map_15.iterator
                                weight_map = tensor_map_16.iterator
                                weight_sf_map = tensor_map_17.iterator
                        # Keep this pair generic for the entire K loop.
                        # The conversion is full-warp, before elected TMA.
                        activation_map = generic_tensormap_ptr(activation_map)
                        activation_sf_map = generic_tensormap_ptr(activation_sf_map)
                        if task_phase == Uint32(GCBlockPhase.Linear1):
                            l1_full_ptr = signals.iterator + \
                                SIGNAL_OFFSETS['l1_full_count'] // 4 + block_idx
                            required = self.block_m * \
                                (pool_block // Uint32(self.ring_blocks) + Uint32(1))
                            while ld_acquire_gpu_u32(l1_full_ptr) != required:
                                pass
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                shared_full_ptr = signals.iterator + \
                                    SIGNAL_OFFSETS['shared_l2_full_count'] // 4 + block_idx
                                while ld_acquire_gpu_u32(shared_full_ptr) != \
                                        self.l1_clusters * self.shared_experts * 2:
                                    pass
                        mask_base = signals.iterator + SIGNAL_OFFSETS['l2_full_mask'] // 4 + \
                            block_idx * Uint32(4)
                        generation = pool_block // Uint32(self.ring_blocks)
                        all_pending = Uint64(0xffffffffffffffff)
                        ready_xor = all_pending if (generation & Uint32(1)) == Uint32(0) else Uint64(0)
                        pending = all_pending
                        k128_atoms = _nvfp4_k128_atoms(is_shared, self.wide_routed)
                        k_block = Uint32(0)
                        while k_block < shape_k // Uint32(128):
                            if task_phase == Uint32(GCBlockPhase.Linear2):
                                # Ready bits are monotonic within a ring generation.
                                if cutlass.const_expr(self.intermediate > 4096):
                                    if k_block == Uint32(32):
                                        pending = all_pending
                                bit_pair = k_block % Uint32(32)
                                # A wide stage starts at an even K128 atom.
                                # Its four bits always fit in one 64-bit word.
                                required = Uint64(15 if self.wide_routed else 3) << (bit_pair * Uint32(2))
                                while (pending & required) != Uint64(0):
                                    mask_ptr = mask_base + (k_block // Uint32(32)) * Uint32(2)
                                    pending = ld_acquire_gpu_u64(mask_ptr) ^ ready_xor
                            _load_nvfp4_tma_stage(
                                activation_map, activation_sf_map, weight_map, weight_sf_map,
                                data_a + data_stage * (self.block_m // 2 * 128),
                                data_sfa + data_stage * (self.stage_sf_atoms * self.sf_block_m),
                                data_b + data_stage * (128 * 128),
                                data_sfb + data_stage * (self.stage_sf_atoms * 128),
                                data_full + data_stage, data_empty + data_stage,
                                k_block, data_phase, block_idx, n_cluster * Uint32(2) + cta_rank,
                                local_expert, valid_m, shape_k, is_shared, cta_rank, k128_atoms, 0,
                                self.block_m, self.sf_block_m,
                                stage_cache,
                                self.wide_routed, Uint64(0), Uint32(0), Uint32(0), Uint32(0),
                                False, Uint64(0),
                                raw_data + data_stage * Uint32(self.raw_stage_bytes), raw_bars + data_stage)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                            k_block += k128_atoms
                    task_iter += Uint32(1)
            elif physical_warp == 1:
                if cutlass.const_expr(self.shared_only):
                    w1_hint = ld_peer_param_u64(peer_ptrs.iterator + L2_POLICY_WORD + 2)
                    w2_hint = ld_peer_param_u64(peer_ptrs.iterator + L2_POLICY_WORD + 3)
                else:
                    w1_hint = ld_peer_param_u64(peer_ptrs.iterator + L2_POLICY_WORD)
                    w2_hint = w1_hint
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        pool_block = Uint32(task_words[task_stage * 8 + 4])
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        n_cluster = Uint32(task_words[task_stage * 8 + 3])
                        local_expert = Uint32(task_words[task_stage * 8 + 1])
                        is_shared = Uint32(1 if self.shared_only else 0)
                        stage_cache = w2_hint if task_phase == Uint32(GCBlockPhase.SharedLinear2) else w1_hint
                        block_idx = pool_block % Uint32(self.ring_blocks)
                        if cutlass.const_expr(self.shared_experts > 0):
                            if is_shared != Uint32(0):
                                block_idx = pool_block
                        activation_map = tensor_maps.iterator
                        activation_sf_map = tensor_map_1.iterator
                        weight_map = tensor_map_2.iterator
                        weight_sf_map = tensor_map_3.iterator
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            activation_map = tensor_map_5.iterator
                            activation_sf_map = tensor_map_6.iterator
                            weight_map = tensor_map_7.iterator
                            weight_sf_map = tensor_map_8.iterator
                        if cutlass.const_expr(self.shared_experts > 0):
                            if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                activation_map = tensor_map_9.iterator
                                activation_sf_map = tensor_map_10.iterator
                                weight_map = tensor_map_11.iterator
                                weight_sf_map = tensor_map_12.iterator
                            elif task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                activation_map = tensor_map_14.iterator
                                activation_sf_map = tensor_map_15.iterator
                                weight_map = tensor_map_16.iterator
                                weight_sf_map = tensor_map_17.iterator
                        weight_map = generic_tensormap_ptr(weight_map)
                        weight_sf_map = generic_tensormap_ptr(weight_sf_map)
                        block_sf_row = Uint64(0)
                        if cutlass.const_expr(self.shared_experts and self.shared_weight_gran_k == 128):
                            tile = n_cluster * Uint32(2) + Uint32(cta_rank)
                            if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                # W1 interleaves eight gate rows with eight up
                                # rows. UTCCP row lane*4+j maps to lane+32*j.
                                row = tile // Uint32(2) + ((Uint32(lane) // Uint32(8)) % Uint32(2)) * Uint32(self.intermediate // 128)
                                block_sf_row = ld_peer_param_u64(peer_ptrs.iterator + SHARED_W1_SF_WORD) + Uint64(row) * Uint64(self.hidden // 128)
                            elif task_phase == Uint32(GCBlockPhase.SharedLinear2):
                                block_sf_row = ld_peer_param_u64(peer_ptrs.iterator + SHARED_W2_SF_WORD) + Uint64(tile) * Uint64(self.intermediate // 128)
                        encoded_addr = Uint64(0)
                        if is_shared == Uint32(0):
                            if task_phase == Uint32(GCBlockPhase.Linear2):
                                encoded_addr = ld_peer_param_u64(peer_ptrs.iterator + W2_SF_PARAM_WORD)
                            else:
                                encoded_addr = ld_peer_param_u64(peer_ptrs.iterator + W1_SF_PARAM_WORD)
                        weight_n_tiles = Uint32(task_words[task_stage * 8 + 6]) // Uint32(128)
                        tiled_weight = Uint32(0)
                        if cutlass.const_expr(self.tiled_w1):
                            if task_phase == Uint32(GCBlockPhase.Linear1):
                                tiled_weight = Uint32(1)
                        if cutlass.const_expr(self.tiled_w2):
                            if task_phase == Uint32(GCBlockPhase.Linear2):
                                tiled_weight = Uint32(1)
                        record_bytes = Uint32(ROUTED_SCALE_PAIR_RECORD_BYTES) \
                            if self._paired_weight_sf(task_phase) else Uint32(2 * ROUTED_SCALE_LEGACY_RECORD_BYTES)
                        k128_atoms = _nvfp4_k128_atoms(is_shared, self.wide_routed)
                        k_block = Uint32(0)
                        while k_block < shape_k // Uint32(128):
                            _load_nvfp4_tma_stage(
                                activation_map, activation_sf_map, weight_map, weight_sf_map,
                                data_a + data_stage * (self.block_m // 2 * 128),
                                data_sfa + data_stage * (self.stage_sf_atoms * self.sf_block_m),
                                data_b + data_stage * (128 * 128),
                                data_sfb + data_stage * (self.stage_sf_atoms * 128),
                                data_full + data_stage, data_empty + data_stage,
                                k_block, data_phase, block_idx, n_cluster * Uint32(2) + cta_rank,
                                local_expert, valid_m, shape_k, is_shared, cta_rank, k128_atoms, 1,
                                self.block_m, self.sf_block_m,
                                stage_cache,
                                self.wide_routed, encoded_addr, weight_n_tiles, tiled_weight, record_bytes,
                                self.shared_experts > 0 and self.shared_weight_gran_k == 128, block_sf_row,
                                raw_data + data_stage * Uint32(self.raw_stage_bytes), raw_bars + data_stage)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                            k_block += k128_atoms
                    task_iter += Uint32(1)
            if physical_warp >= 12:
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                task_iter = Uint32(0)
                stage = Uint32(0)
                phase = Uint32(0)
                plane = Uint32(physical_warp - 12)
                running = True
                while running:
                    ts = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + ts, (task_iter // Uint32(2)) % Uint32(2))
                    op = Uint32(task_words[ts * 8])
                    running = op != Uint32(GCBlockPhase.None_)
                    if running:
                        expert = Uint32(task_words[ts * 8 + 1])
                        tile = Uint32(task_words[ts * 8 + 3]) * Uint32(2) + Uint32(cta_rank)
                        nt = Uint32(task_words[ts * 8 + 6]) // Uint32(128)
                        shape_k = Uint32(task_words[ts * 8 + 7])
                        addr = Uint64(0)
                        shared = Uint32(0)
                        if op == Uint32(GCBlockPhase.Linear1):
                            addr = ld_peer_param_u64(peer_ptrs.iterator + W1_SF_PARAM_WORD)
                        elif op == Uint32(GCBlockPhase.Linear2):
                            addr = ld_peer_param_u64(peer_ptrs.iterator + W2_SF_PARAM_WORD)
                        else:
                            shared = Uint32(1)
                        paired_sf = self._paired_weight_sf(op)
                        atoms = _nvfp4_k128_atoms(shared, self.wide_routed)
                        k = Uint32(0)
                        while k < shape_k // Uint32(128):
                            cute.arch.mbarrier_wait(data_empty + stage, phase ^ Uint32(1))
                            cute.arch.mbarrier_wait(raw_bars + stage, phase)
                            if addr != Uint64(0) and plane < atoms * Uint32(2):
                                raw_stage = raw_data + stage * Uint32(self.raw_stage_bytes)
                                code = raw_stage
                                bias = Uint32(0)
                                if paired_sf:
                                    half = plane % Uint32(2)
                                    record = raw_stage + (plane // Uint32(2)) * Uint32(ROUTED_SCALE_PAIR_RECORD_BYTES)
                                    bias = Uint32(record[half])
                                    code = record + ROUTED_SCALE_HEADER_BYTES + half * Uint32(ROUTED_SCALE_CODE_BYTES)
                                else:
                                    record = raw_stage + plane * Uint32(ROUTED_SCALE_LEGACY_RECORD_BYTES)
                                    bias = Uint32(record[0])
                                    code = record + ROUTED_SCALE_HEADER_BYTES
                                bias *= Uint32(0x01010101)
                                low = cute.recast_ptr(code, dtype=Uint64)[Uint32(lane)]
                                high = Uint32(cute.recast_ptr(code + 256, dtype=Uint32)[Uint32(lane) // Uint32(2)])
                                high >>= (Uint32(lane) % Uint32(2)) * Uint32(4)
                                dst_sf = data_sfb + (stage * Uint32(self.stage_sf_atoms) + plane) * Uint32(128) + Uint32(lane * 4)
                                for g in cutlass.range_constexpr(4):
                                    lower = (Uint32(low >> Uint64((g // 2) * 32)) >> Uint32((g % 2) * 4)) & Uint32(0x0f0f0f0f)
                                    upper = (high >> Uint32(g * 1)) & Uint32(0x01010101)
                                    dst_sf[g] = bias + (lower | (upper << Uint32(4)))
                                cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                if cta_rank == 0:
                                    cute.arch.mbarrier_arrive(data_full + stage)
                                else:
                                    cute.arch.mbarrier_arrive(data_full + stage, peer_cta_rank_in_cluster=0)
                            stage = Uint32(0) if stage == Uint32(self.math_stages - 1) else stage + Uint32(1)
                            phase ^= Uint32(stage == Uint32(0))
                            k += atoms
                    task_iter += Uint32(1)
            if cta_rank == 0 and physical_warp == 2:
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                task_iter = Uint32(0)
                data_stage = Uint32(0)
                data_phase = Uint32(0)
                sf_offset = Uint32(0)
                running = True
                while running:
                    task_stage = task_iter % Uint32(2)
                    cute.arch.mbarrier_wait(full + task_stage,
                                            (task_iter // Uint32(2)) % Uint32(2))
                    task_phase = task_words[task_stage * 8]
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    if running:
                        valid_m = Uint32(task_words[task_stage * 8 + 5])
                        shape_k = Uint32(task_words[task_stage * 8 + 7])
                        is_shared = Uint32(1 if self.shared_only else 0)
                        k128_atoms = _nvfp4_k128_atoms(is_shared, self.wide_routed)
                        num_k_stages = (shape_k // Uint32(128)) >> (k128_atoms - Uint32(1))
                        aligned_n = (valid_m + Uint32(15)) & Uint32(~15)
                        accum_stage = task_iter % Uint32(self.accum_stages)
                        accum_phase = (task_iter // Uint32(self.accum_stages)) % Uint32(2)
                        cute.arch.mbarrier_wait(accum_empty + accum_stage,
                                                accum_phase ^ Uint32(1))
                        tcgen05_after_thread_sync()
                        # Keep the wide routed unroll at eight K64 MMAs.
                        for k_iter in cutlass.range(
                                Int32(0), Int32(num_k_stages), Int32(1),
                                unroll=2 if self.wide_routed else 4):
                            k_stage = Uint32(k_iter)
                            cute.arch.mbarrier_wait(data_full + data_stage,
                                                    data_phase)
                            sfa_tmem = Uint32(self.accum_stages * self.block_m) + sf_offset
                            issue_nvfp4_stage(
                                data_b + data_stage * (128 * 128),
                                data_a + data_stage * (self.block_m // 2 * 128),
                                data_sfb + data_stage * (self.stage_sf_atoms * 128),
                                data_sfa + data_stage * (self.stage_sf_atoms * self.sf_block_m),
                                accum_stage * Uint32(self.block_m),
                                sfa_tmem + Uint32(self.sfa_tmem_cols), sfa_tmem,
                                aligned_n, k_stage, Uint32(k_stage == num_k_stages - Uint32(1)),
                                is_shared, data_empty + data_stage, accum_full + accum_stage,
                                self.sf_block_m, self.block_m // 2, self.wide_routed)
                            if cutlass.const_expr(self.wide_routed):
                                sf_offset ^= Uint32(self.sf_tmem_bank_cols)
                            data_stage = Uint32(0) if data_stage == \
                                Uint32(self.math_stages - 1) else data_stage + Uint32(1)
                            data_phase ^= Uint32(data_stage == Uint32(0))
                    task_iter += Uint32(1)
                # The terminal None task increments task_iter once. Drain
                # the final valid accumulator stage before leaving the
                # producer warp, as the reference does after its loop.
                if task_iter > Uint32(1):
                    last_valid_iter = task_iter - Uint32(2)
                    last_stage = last_valid_iter % Uint32(self.accum_stages)
                    last_phase = (last_valid_iter // Uint32(self.accum_stages)) % Uint32(2)
                    cute.arch.mbarrier_wait(accum_empty + last_stage,
                                            last_phase)
            if physical_warp >= 4 and physical_warp < 12:
                if tptr[0] != Uint32(0):
                    device_trap()
                task_words = cute.make_tensor(task, cute.make_layout((16,)))
                iteration = Uint32(0)
                running = True
                while running:
                    stage = iteration % 2
                    generation_phase = (iteration // 2) % 2
                    cute.arch.mbarrier_wait(full + stage, generation_phase)
                    task_phase = task_words[stage * 8]
                    local_expert = Uint32(task_words[stage * 8 + 1])
                    n_cluster = Uint32(task_words[stage * 8 + 3])
                    pool_block = Uint32(task_words[stage * 8 + 4])
                    valid_m = Uint32(task_words[stage * 8 + 5])
                    if task_phase != Uint32(GCBlockPhase.None_):
                        accum_stage = iteration % Uint32(self.accum_stages)
                        accum_phase = (iteration // Uint32(self.accum_stages)) % Uint32(2)
                        cute.arch.mbarrier_wait(accum_full + accum_stage,
                                                accum_phase)
                        tcgen05_after_thread_sync()
                        release_task_info(empty, Int32(stage))
                        # Match the reference's lane-0 exchange so valid-M
                        # controls the epilogue uniformly within each warp.
                        valid_m = cute.arch.shuffle_sync(valid_m, 0)
                        if physical_warp == 4 and \
                                task_phase == Uint32(GCBlockPhase.Linear2):
                            if elect_one_sync():
                                # The final MMA commit completed every K128
                                # input read. The BF16 peer scatter below uses
                                # TMEM, so L1 may now reuse the input ring.
                                ring_block = pool_block % Uint32(self.ring_blocks)
                                red_gpu_add_u32(
                                    signals.iterator +
                                    SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block,
                                    Uint32(1))
                        if task_phase == Uint32(GCBlockPhase.Linear2):
                            # The reference joins every epilogue warp after
                            # the elected routed L2 ring release.
                            cute.arch.sync_warp()
                        is_l1 = task_phase == Uint32(GCBlockPhase.Linear1)
                        if cutlass.const_expr(self.shared_experts > 0):
                            is_l1 = is_l1 or task_phase == Uint32(GCBlockPhase.SharedLinear1)
                        if is_l1:
                            # W1 epilogue: the 16dp register mapping below
                            # predicates stores with this task's valid rows.
                            is_shared_l1 = Uint32(1 if self.shared_only else 0)
                            ring_block = pool_block % Uint32(self.ring_blocks)
                            generation = pool_block // Uint32(self.ring_blocks)
                            if not is_shared_l1:
                                l2_empty_ptr = signals.iterator + \
                                    SIGNAL_OFFSETS['l2_empty_count'] // 4 + ring_block
                                while ld_acquire_gpu_u32(l2_empty_ptr) != \
                                        generation * Uint32(self.l2_clusters * 2):
                                    pass
                            output_block = ring_block
                            if is_shared_l1:
                                output_block = pool_block
                            route_weights = cute.recast_ptr(
                                signals.iterator + self.l1_weight_words, dtype=Float32)
                            route_gsf = cute.recast_ptr(
                                signals.iterator + self.l1_gsf_words, dtype=Float32)
                            gate_gsf, up_gsf = Float32(1), Float32(1)
                            if not is_shared_l1:
                                gsf_ptr = cute.make_ptr(
                                    Float32, ld_peer_param_u64(peer_ptrs.iterator + W1_GSF_PARAM_WORD),
                                    cute.AddressSpace.gmem, assumed_align=4)
                                gate_gsf = gsf_ptr[Uint64(local_expert) * Uint64(2)]
                                up_gsf = gsf_ptr[Uint64(local_expert) * Uint64(2) + Uint64(1)]
                            epi_warp = Uint32(physical_warp - 4)
                            warpgroup = epi_warp // Uint32(4)
                            warp_in_wg = epi_warp % Uint32(4)
                            wg_start_m = warpgroup * Uint32(self.block_m // 2)
                            valid_wg_rows = Uint32(0)
                            if valid_m > wg_start_m:
                                valid_wg_rows = valid_m - wg_start_m
                                if valid_wg_rows > Uint32(self.block_m // 2):
                                    valid_wg_rows = Uint32(self.block_m // 2)
                            valid_stores = (valid_wg_rows + Uint32(self.store_m_l1 - 1)) // \
                                Uint32(self.store_m_l1)
                            n_block = n_cluster * Uint32(2) + cta_rank
                            cd_wg = cd_smem + warpgroup * Uint32(
                                2 * self.store_m_l1 * 64)
                            raw_values = cute.make_rmem_tensor(
                                (2 if self.block_m == 240 else 1,
                                 self.store_m_l1 // 8, 8), Float32)
                            stored_cached_weight = Float32(1)
                            clamp_value = activation_clamp
                            alpha_value = activation_alpha
                            if cutlass.const_expr(activation_clamp is None):
                                clamp_value = Float32(self.activation_clamp)
                            if cutlass.const_expr(activation_alpha is None):
                                alpha_value = Float32(1)
                            if valid_stores == Uint32(0):
                                _release_w1_tmem(accum_empty, accum_stage)
                            if cutlass.const_expr(self.block_m == 240):
                                if valid_stores > Uint32(0):
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        base = accum_stage * Uint32(self.block_m) + \
                                            wg_start_m + Uint32(atom * 8)
                                        _load_w1_atom(raw_values, 0, atom, base)
                                    if valid_stores == Uint32(1):
                                        cute.arch.fence_view_async_tmem_load()
                                        _release_w1_tmem(accum_empty, accum_stage)
                            for store in cutlass.range_constexpr(
                                    (self.block_m // 2) // self.store_m_l1):
                                if Uint32(store) < valid_stores:
                                    if cutlass.const_expr(self.block_m != 240):
                                        for atom in cutlass.range_constexpr(
                                                self.store_m_l1 // 8):
                                            base = accum_stage * Uint32(self.block_m) + \
                                                wg_start_m + Uint32(store * self.store_m_l1 + atom * 8)
                                            _load_w1_atom(raw_values, 0, atom, base)
                                            if atom == self.store_m_l1 // 8 - 1 and \
                                                    Uint32(store + 1) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w1_tmem(accum_empty, accum_stage)
                                    # BM240 overlaps the next register
                                    # block's loads with this block's math.
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(self.block_m == 240):
                                        if Uint32(store + 1) < valid_stores:
                                            for atom in cutlass.range_constexpr(
                                                    self.store_m_l1 // 8):
                                                next_base = accum_stage * Uint32(self.block_m) + \
                                                    wg_start_m + Uint32(
                                                        (store + 1) * self.store_m_l1 + atom * 8)
                                                _load_w1_atom(
                                                    raw_values, (store + 1) % 2,
                                                    atom, next_base)
                                            if Uint32(store + 2) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w1_tmem(accum_empty, accum_stage)
                                    raw_buffer = store % 2 if self.block_m == 240 else 0
                                    activation_values = cute.make_rmem_tensor(
                                        (self.store_m_l1 // 8, 4), Float32)
                                    reduced_amax = cute.make_rmem_tensor(
                                        (self.store_m_l1 // 8, 2), Float32)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        j = store * (self.store_m_l1 // 8) + atom
                                        if not is_shared_l1 and j % 4 == 0:
                                            if self.block_m // 2 % 32 == 0 or \
                                                    Uint32(j * 8 + lane) < \
                                                    Uint32(self.block_m // 2):
                                                weight_token = ring_block * \
                                                    Uint32(self.block_m) + wg_start_m + \
                                                    Uint32(j * 8 + lane)
                                                stored_cached_weight = \
                                                    route_weights[weight_token]
                                        source_lane = Uint32((j * 8) % 32) + \
                                            (Uint32(lane) % Uint32(4)) * Uint32(2)
                                        weight0 = cute.arch.shuffle_sync(
                                            stored_cached_weight, source_lane)
                                        weight1 = cute.arch.shuffle_sync(
                                            stored_cached_weight, source_lane + Uint32(1))
                                        gsf0, gsf1 = Float32(1), Float32(1)
                                        if not is_shared_l1:
                                            token = wg_start_m + Uint32(j * 8) + (Uint32(lane) % Uint32(4)) * Uint32(2)
                                            pos = ring_block * Uint32(self.block_m) + token
                                            if token < valid_m:
                                                gsf0 = route_gsf[pos]
                                            if token + Uint32(1) < valid_m:
                                                gsf1 = route_gsf[pos + Uint32(1)]
                                        value0, value1 = _swiglu_pair(
                                            raw_values[raw_buffer, atom, 0] * (gate_gsf * gsf0),
                                            raw_values[raw_buffer, atom, 1] * (gate_gsf * gsf1),
                                            raw_values[raw_buffer, atom, 2] * (up_gsf * gsf0),
                                            raw_values[raw_buffer, atom, 3] * (up_gsf * gsf1),
                                            weight0, weight1, clamp_value,
                                            alpha_value, self.has_activation_clamp,
                                            self.activation_oai, self.fast_math)
                                        value2, value3 = _swiglu_pair(
                                            raw_values[raw_buffer, atom, 4] * (gate_gsf * gsf0),
                                            raw_values[raw_buffer, atom, 5] * (gate_gsf * gsf1),
                                            raw_values[raw_buffer, atom, 6] * (up_gsf * gsf0),
                                            raw_values[raw_buffer, atom, 7] * (up_gsf * gsf1),
                                            weight0, weight1, clamp_value,
                                            alpha_value, self.has_activation_clamp,
                                            self.activation_oai, self.fast_math)
                                        if not is_shared_l1:
                                            value0 = value0 * Float32(16)
                                            value1 = value1 * Float32(16)
                                            value2 = value2 * Float32(16)
                                            value3 = value3 * Float32(16)
                                        activation_values[atom, 0] = value0
                                        activation_values[atom, 1] = value1
                                        activation_values[atom, 2] = value2
                                        activation_values[atom, 3] = value3
                                        amax0 = warp_group4_max(
                                            fmax_f32(
                                                fmax_f32(Float32(0), abs_f32(value0)),
                                                abs_f32(value2)))
                                        amax1 = warp_group4_max(
                                            fmax_f32(
                                                fmax_f32(Float32(0), abs_f32(value1)),
                                                abs_f32(value3)))
                                        reduced_amax[atom, 0] = amax0
                                        reduced_amax[atom, 1] = amax1
                                        if is_shared_l1 and lane < 4:
                                            amax_offset = epi_warp * \
                                                Uint32(self.store_m_l1) + \
                                                Uint32(atom * 8 + lane * 2)
                                            epi_amax[amax_offset] = amax0
                                            epi_amax[amax_offset + 1] = amax1
                                        cute.arch.sync_warp()
                                    tma_store_wait_1()
                                    sync_epilogue_warpgroup(warpgroup)
                                    tma_stage = store % 2
                                    cd_stage = cd_wg + Uint32(
                                        tma_stage * self.store_m_l1 * 64)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l1 // 8):
                                        sf_exp0, sf_exp1 = Uint32(0), Uint32(0)
                                        inv0, inv1 = Float32(1), Float32(1)
                                        if is_shared_l1:
                                            partner_offset = (epi_warp ^ Uint32(1)) * \
                                                Uint32(self.store_m_l1) + Uint32(atom * 8) + \
                                                (Uint32(lane) % Uint32(4)) * Uint32(2)
                                            sf_exp0 = ue8m0_fp8_scale_exp(fmax_f32(
                                                reduced_amax[atom, 0], epi_amax[partner_offset]))
                                            sf_exp1 = ue8m0_fp8_scale_exp(fmax_f32(
                                                reduced_amax[atom, 1], epi_amax[partner_offset + 1]))
                                            inv0, inv1 = ue8m0_fp8_inv(sf_exp0), ue8m0_fp8_inv(sf_exp1)
                                        else:
                                            sf_pair = f32x2_to_e4m3x2_bits(
                                                fmax_f32(Float32(1.0 / 512), reduced_amax[atom, 0] * Float32(1.0 / 6)),
                                                fmax_f32(Float32(1.0 / 512), reduced_amax[atom, 1] * Float32(1.0 / 6)))
                                            sf_exp0 = Uint32(sf_pair) & Uint32(0xff)
                                            sf_exp1 = Uint32(sf_pair) >> Uint32(8)
                                            sf0, sf1 = e4m3x2_bits_to_f32(sf_pair)
                                            inv0 = cute.math.div(Float32(1), sf0, fastmath=False, ftz=False,
                                                                 rounding=cute.math.RoundingMode.NEAREST_EVEN)
                                            inv1 = cute.math.div(Float32(1), sf1, fastmath=False, ftz=False,
                                                                 rounding=cute.math.RoundingMode.NEAREST_EVEN)
                                        upper0, upper1 = cute.arch.mul_packed_f32x2(
                                            (activation_values[atom, 0],
                                             activation_values[atom, 1]), (inv0, inv1), rnd='rn', ftz=False)
                                        lower0, lower1 = cute.arch.mul_packed_f32x2(
                                            (activation_values[atom, 2],
                                             activation_values[atom, 3]), (inv0, inv1), rnd='rn', ftz=False)
                                        packed = Uint32(0)
                                        if is_shared_l1:
                                            packed = _w1_pack_fp8x4(upper0, upper1, lower0, lower1)
                                        else:
                                            packed = _w1_pack_fp4_unpacked(upper0, upper1, lower0, lower1)
                                        row = Uint32(lane)
                                        smem_offset = Uint32(atom * 8 * 64) + \
                                            row * Uint32(64) + \
                                            (warp_in_wg ^ (row // Uint32(2))) * Uint32(16)
                                        stmatrix_fp8x4_trans_late(
                                            cd_stage, smem_offset, packed)
                                        if lane < 4 and (not is_shared_l1 or warp_in_wg % Uint32(2) == Uint32(0)):
                                            output_sf_words = Uint64(self.l2_sf_words)
                                            sf_stride = Uint32(self.sf_ring_tokens)
                                            if is_shared_l1:
                                                output_sf_words = Uint64(
                                                    self.shared_l2_sf_words)
                                                sf_stride = Uint32(
                                                    self.shared_sf_tokens)
                                            l2_sf_bytes = cute.recast_ptr(
                                                signals.iterator, dtype=Uint8) + \
                                                output_sf_words * Uint64(4)
                                            k_sf = n_block * Uint32(4) + warp_in_wg
                                            if is_shared_l1:
                                                k_sf = n_block * Uint32(2) + warp_in_wg // Uint32(2)
                                            token_base = wg_start_m + Uint32(
                                                store * self.store_m_l1 + atom * 8)
                                            assume_u32_lt(
                                                token_base, Uint32(self.block_m))
                                            sf_token = output_block * Uint32(self.sf_block_m) + \
                                                (token_base & Uint32(~127)) + \
                                                (token_base & Uint32(31)) * Uint32(4) + \
                                                ((token_base >> Uint32(5)) & Uint32(3)) + \
                                                Uint32(lane * 8)
                                            if cutlass.const_expr(
                                                    self.wide_routed_w1_sf or
                                                    self.wide_shared_w1_sf):
                                                sf_addr = Uint64(k_sf // Uint32(4)) * \
                                                    (Uint64(sf_stride) * Uint64(4)) + \
                                                    Uint64(sf_token) * Uint64(4) + \
                                                    Uint64(k_sf % Uint32(4))
                                                l2_sf_bytes[sf_addr] = Uint8(sf_exp0)
                                                l2_sf_bytes[sf_addr + Uint64(16)] = \
                                                    Uint8(sf_exp1)
                                            else:
                                                sf_addr = (k_sf // Uint32(4)) * \
                                                    (sf_stride * Uint32(4)) + \
                                                    sf_token * Uint32(4) + k_sf % Uint32(4)
                                                l2_sf_bytes[sf_addr] = Uint8(sf_exp0)
                                                l2_sf_bytes[sf_addr + Uint32(16)] = \
                                                    Uint8(sf_exp1)
                                        cute.arch.sync_warp()
                                    sync_epilogue_warpgroup(warpgroup)
                                    if is_shared_l1:
                                        if warp_in_wg == Uint32(0):
                                            with cute.arch.elect_one():
                                                tma_store_fence()
                                                tile_s2g_2d(
                                                    tensor_map_13.iterator, cd_stage, n_block * Uint32(64),
                                                    output_block * Uint32(self.block_m) + wg_start_m +
                                                    Uint32(store * self.store_m_l1))
                                                tma_store_arrive()
                                    else:
                                        row = wg_start_m + Uint32(store * self.store_m_l1)
                                        row_base = output_block * Uint32(self.block_m) + row
                                        dst = cute.recast_ptr(signals.iterator, dtype=Uint8) + Uint64(self.l2_x_words * 4)
                                        _store_packed_fp4_w1(
                                            cd_stage, dst, warp_in_wg * Uint32(32) + Uint32(lane),
                                            row, valid_m, row_base, n_block, self.store_m_l1, self.intermediate)
                                    cute.arch.sync_warp()
                            tma_store_wait_0()
                            global_async_proxy_fence()
                        else:
                            # Source-contract W2 vector epilogue. The
                            # 16dp register-to-value bijection still
                            # requires validM>8 device verification.
                            is_shared_l2 = Uint32(1 if self.shared_only else 0)
                            down_gsf = Float32(1)
                            if not is_shared_l2:
                                gsf_ptr = cute.make_ptr(
                                    Float32, ld_peer_param_u64(peer_ptrs.iterator + W2_GSF_PARAM_WORD),
                                    cute.AddressSpace.gmem, assumed_align=4)
                                down_gsf = gsf_ptr[Uint64(local_expert)] * Float32(0.0625)
                            epi_warp = Uint32(physical_warp - 4)
                            warpgroup = epi_warp // Uint32(4)
                            warp_in_wg = epi_warp % Uint32(4)
                            wg_start_m = warpgroup * Uint32(self.block_m // 2)
                            valid_wg_rows = Uint32(0)
                            if valid_m > wg_start_m:
                                valid_wg_rows = valid_m - wg_start_m
                                if valid_wg_rows > Uint32(self.block_m // 2):
                                    valid_wg_rows = Uint32(self.block_m // 2)
                            valid_stores = (valid_wg_rows + Uint32(self.store_m_l2 - 1)) // \
                                Uint32(self.store_m_l2)
                            n_block = n_cluster * Uint32(2) + cta_rank
                            cd_wg = cd_smem + warpgroup * Uint32(
                                self.store_m_l2 * 128 * 2)
                            raw_values = cute.make_rmem_tensor(
                                (2 if self.block_m == 240 else 1,
                                 self.store_m_l2 // 8, 8), Float32)
                            if valid_stores == Uint32(0):
                                _release_w2_tmem(accum_empty, accum_stage)
                            if cutlass.const_expr(self.block_m == 240):
                                if valid_stores > Uint32(0):
                                    base = accum_stage * Uint32(self.block_m) + \
                                        wg_start_m
                                    _load_w2_atom(raw_values, 0, 0, base)
                                    if valid_stores == Uint32(1):
                                        cute.arch.fence_view_async_tmem_load()
                                        _release_w2_tmem(accum_empty, accum_stage)
                            for store in cutlass.range_constexpr(
                                    (self.block_m // 2) // self.store_m_l2):
                                if Uint32(store) < valid_stores:
                                    if cutlass.const_expr(self.block_m != 240):
                                        for atom in cutlass.range_constexpr(
                                                self.store_m_l2 // 8):
                                            base = accum_stage * Uint32(self.block_m) + \
                                                wg_start_m + Uint32(store * self.store_m_l2 + atom * 8)
                                            _load_w2_atom(raw_values, 0, atom, base)
                                            if atom == self.store_m_l2 // 8 - 1 and \
                                                    Uint32(store + 1) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w2_tmem(accum_empty, accum_stage)
                                    # Wait for the current atom before
                                    # issuing the BM240 next-store prefetch.
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(self.block_m == 240):
                                        if Uint32(store + 1) < valid_stores:
                                            next_base = accum_stage * Uint32(self.block_m) + \
                                                wg_start_m + Uint32((store + 1) * 8)
                                            _load_w2_atom(
                                                raw_values, (store + 1) % 2,
                                                0, next_base)
                                            if Uint32(store + 2) == valid_stores:
                                                cute.arch.fence_view_async_tmem_load()
                                                _release_w2_tmem(accum_empty, accum_stage)
                                    # One metadata record for each lane's
                                    # row in every 8-row atom.
                                    src_metadata = ()
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        token_in_block = wg_start_m + \
                                            Uint32(store * self.store_m_l2 + atom * 8) + \
                                            warp_in_wg * Uint32(2) + Uint32(lane // 16)
                                        pool_token = pool_block * Uint32(self.block_m) + \
                                            token_in_block
                                        record = _load_w2_source_metadata(
                                            signals.iterator + self.metadata_words,
                                            token_in_block, valid_m, pool_token,
                                            rank_idx, is_shared_l2, self.topk,
                                            self.shared_experts > 0)
                                        src_metadata += (record,)
                                    cute.arch.sync_warp()
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        if atom == 0 and store > 0:
                                            sync_epilogue_warpgroup(warpgroup)
                                        row = Uint32(lane % 8)
                                        col = (epi_warp % Uint32(2)) * Uint32(4) + \
                                            Uint32(lane // 8)
                                        smem_store_offset = (warp_in_wg // Uint32(2)) * \
                                            Uint32(self.store_m_l2 * 128) + \
                                            Uint32(atom * 8 * 128) + row * Uint32(128) + \
                                            (col ^ row) * Uint32(16)
                                        buffer = store % 2 if self.block_m == 240 else 0
                                        stmatrix_bf16x8_trans(
                                            cd_wg + smem_store_offset,
                                            pack_bf16_pair(raw_values[buffer, atom, 0] * down_gsf,
                                                            raw_values[buffer, atom, 1] * down_gsf),
                                            pack_bf16_pair(raw_values[buffer, atom, 2] * down_gsf,
                                                            raw_values[buffer, atom, 3] * down_gsf),
                                            pack_bf16_pair(raw_values[buffer, atom, 4] * down_gsf,
                                                            raw_values[buffer, atom, 5] * down_gsf),
                                            pack_bf16_pair(raw_values[buffer, atom, 6] * down_gsf,
                                                            raw_values[buffer, atom, 7] * down_gsf))
                                    sync_epilogue_warpgroup(warpgroup)
                                    for atom in cutlass.range_constexpr(
                                            self.store_m_l2 // 8):
                                        row_in_atom = warp_in_wg * Uint32(2) + \
                                            Uint32(lane // 16)
                                        row_in_store = Uint32(atom * 8) + row_in_atom
                                        token_in_block = wg_start_m + \
                                            Uint32(store * self.store_m_l2) + row_in_store
                                        if token_in_block < valid_m:
                                            bank_group = Uint32(lane % 8)
                                            half = (Uint32(lane) % Uint32(16)) // Uint32(8)
                                            smem_load_offset = half * \
                                                Uint32(self.store_m_l2 * 128) + \
                                                row_in_store * Uint32(128) + \
                                                (bank_group ^ row_in_atom) * Uint32(16)
                                            words = ld_shared_u32x4(
                                                cd_wg + smem_load_offset)
                                            token_bytes = Uint64(self.hidden * 2)
                                            slot_bytes = Uint64(self.capacity) * token_bytes
                                            channel_bytes = n_block * Uint32(256) + \
                                                (Uint32(lane) % Uint32(16)) * Uint32(16)
                                            dst_bytes = (Uint64(src_metadata[atom][2]) * slot_bytes +
                                                         Uint64(src_metadata[atom][1]) * token_bytes +
                                                         Uint64(channel_bytes))
                                            dst = cute.make_ptr(
                                                Uint32, mapped_peer_base(
                                                    peer_ptrs, src_metadata[atom][0],
                                                    self.num_ranks) +
                                                Uint64(self.combine_words * 4) + \
                                                dst_bytes,
                                                cute.AddressSpace.gmem,
                                                assumed_align=16)
                                            st_global_u32x4(
                                                dst, words[0], words[1],
                                                words[2], words[3])
                        sync_aligned(256, 2)
                    is_w1_release = task_phase == Uint32(GCBlockPhase.Linear1)
                    if cutlass.const_expr(self.shared_experts > 0):
                        is_w1_release = is_w1_release or \
                            task_phase == Uint32(GCBlockPhase.SharedLinear1)
                    if is_w1_release:
                        if physical_warp == 4:
                            if elect_one_sync():
                                ring_block = pool_block % self.ring_blocks
                                n_block = n_cluster * 2 + cta_rank
                                if task_phase == Uint32(GCBlockPhase.Linear1):
                                    red_release_gpu_xor_u64(
                                        signals.iterator + SIGNAL_OFFSETS['l2_full_mask'] // 4 +
                                        ring_block * Uint32(4) + (n_block // Uint32(64)) * Uint32(2),
                                        Uint64(1) << (n_block % Uint32(64)))
                                    red_gpu_add_u32(
                                        signals.iterator + SIGNAL_OFFSETS['l1_empty_count'] // 4 +
                                        ring_block, Uint32(1))
                                else:
                                    if cutlass.const_expr(self.shared_experts > 0):
                                        if task_phase == Uint32(GCBlockPhase.SharedLinear1):
                                            red_release_gpu_add_u32(
                                                signals.iterator +
                                                SIGNAL_OFFSETS['shared_l2_full_count'] // 4 +
                                                pool_block, Uint32(1))
                        cute.arch.sync_warp()
                    running = task_phase != Uint32(GCBlockPhase.None_)
                    iteration = Uint32(iteration + Uint32(1))
                # The same full epilogue warp in both CTAs retires TMEM.
                if physical_warp == 4:
                    tmem_free_2cta(tptr[0], Uint32(self.tmem_cols))
        else:
            # Dispatch and every compute worker precede role 3. Finalization uses
            # warp-owned barriers; legacy paths retain the whole-CTA join.
            combine_smem = cute.recast_ptr(signals.iterator, dtype=Uint8)
            combine_bars = cute.recast_ptr(signals.iterator, dtype=Uint64)
            if cutlass.const_expr(self.finalize_output):
                # One fetch plane per combine slot; the output plane aliases
                # slot 0. Both live inside the role3 reusable prefix.
                combine_alloc = cutlass.utils.SmemAllocator()
                combine_smem = cute.recast_ptr(
                    combine_alloc.allocate(self.shared_layout.field_end, 1024), dtype=Uint8)
                combine_bars = cute.recast_ptr(
                    combine_smem + self.shared_layout.combine_bars, dtype=Uint64)
                if cutlass.const_expr(self.shared_experts > 0):
                    cute.arch.griddepcontrol_wait()
                else:
                    self._initialize_shared_storage(
                        combine_smem, Uint32(physical_warp), Uint32(lane))
            # Role 1's epoch remains immutable throughout this role-3 launch.
            # Each warp caches it independently; the footer advances recv_parity.
            ready_epoch = Uint64(ld_volatile_u32(
                signals.iterator + SIGNAL_OFFSETS['role3_epoch'] // 4))
            if cutlass.const_expr(not (self.finalize_output and self.shared_experts > 0)):
                sync_unaligned(FINALIZE_THREADS, 1)
            recv_off = SIGNAL_OFFSETS['expert_recv_count_sum'] // 4
            recv_ptr = signals.iterator + recv_off
            if physical_warp < 4:
                self._role3_dispatch(signals, peer_ptrs, rank_idx,
                                     Uint32(tid), Uint32(block),
                                     recv_ptr, stats, ready_epoch)
            else:
                self._role3_combine(signals, rank_idx, num_tokens, y_out,
                                    block, physical_warp, lane,
                                    combine_smem, combine_bars, ready_epoch)

    @cute.jit
    def __call__(self, signals: cute.Tensor, peer_ptrs: cute.Tensor,
                 rank_idx: Uint32, num_tokens: Uint32,
                 tensor_maps=None, y_out=None, stats=None,
                 activation_clamp=None, activation_alpha=None,
                 tensor_map_1=None, tensor_map_2=None, tensor_map_3=None,
                 tensor_map_4=None, tensor_map_5=None, tensor_map_6=None,
                 tensor_map_7=None, tensor_map_8=None, tensor_map_9=None,
                 tensor_map_10=None, tensor_map_11=None, tensor_map_12=None,
                 tensor_map_13=None, tensor_map_14=None, tensor_map_15=None,
                 tensor_map_16=None, tensor_map_17=None):
        if cutlass.const_expr(self.role == 1):
            if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens).launch(
                    grid=(self.dispatch_sms, 1, 1),
                    block=(self.dispatch_warps * 32, 1, 1),
                    max_number_threads=(self.dispatch_warps * 32, 1, 1),
                    min_blocks_per_mp=1)
            else:
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            None, None, None,
                            activation_clamp, activation_alpha).launch(
                    grid=(self.dispatch_sms, 1, 1),
                    block=(self.dispatch_warps * 32, 1, 1),
                    max_number_threads=(self.dispatch_warps * 32, 1, 1),
                    min_blocks_per_mp=1)
        elif cutlass.const_expr(self.role == 2):
            if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                            tensor_maps, None, None, None, None,
                            tensor_map_1, tensor_map_2, tensor_map_3,
                            tensor_map_4, tensor_map_5, tensor_map_6,
                            tensor_map_7, tensor_map_8, tensor_map_9,
                            tensor_map_10, tensor_map_11, tensor_map_12,
                            tensor_map_13, tensor_map_14, tensor_map_15,
                            tensor_map_16, tensor_map_17).launch(
                    grid=(self.compute_sms, 1, 1), block=(384 if self.shared_only else 512, 1, 1),
                    max_number_threads=(384 if self.shared_only else 512, 1, 1),
                    cluster=(2, 1, 1), min_blocks_per_mp=1)
            else:
                self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                            None, None,
                            activation_clamp, activation_alpha,
                            tensor_map_1, tensor_map_2, tensor_map_3,
                            tensor_map_4, tensor_map_5, tensor_map_6,
                            tensor_map_7, tensor_map_8, tensor_map_9,
                            tensor_map_10, tensor_map_11, tensor_map_12,
                            tensor_map_13, tensor_map_14, tensor_map_15,
                            tensor_map_16, tensor_map_17).launch(
                    grid=(self.compute_sms, 1, 1), block=(384 if self.shared_only else 512, 1, 1),
                    max_number_threads=(384 if self.shared_only else 512, 1, 1),
                    cluster=(2, 1, 1), min_blocks_per_mp=1)
        else:
            if cutlass.const_expr(self.finalize_output):
                if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                                y_out, stats).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
                else:
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps,
                                y_out, stats,
                                activation_clamp, activation_alpha).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
            else:
                if cutlass.const_expr(activation_clamp is None and activation_alpha is None):
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
                else:
                    self.kernel(signals, peer_ptrs, rank_idx, num_tokens,
                                None, None, None,
                                activation_clamp, activation_alpha).launch(
                        grid=(self.finalize_sms, 1, 1),
                        block=(FINALIZE_THREADS, 1, 1),
                        max_number_threads=(FINALIZE_THREADS, 1, 1), min_blocks_per_mp=1)
