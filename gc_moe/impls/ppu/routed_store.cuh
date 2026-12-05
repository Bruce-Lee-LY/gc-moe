#pragma once

#include "epilogue.cuh"
#include "workspace.cuh"

#include <algorithm>

namespace gc_moe {

template <int MTiles, bool Packed = false>
__device__ __forceinline__ void routed_store(const Launch& p, const Accumulator (&acc)[MTiles][4],
                                             int rows, int base, int column, int lane, int row_offset = 0) {
    #pragma unroll
    for (int m = 0; m < MTiles; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row_offset + m * TileM + lane / 4 + r * 8;
            if (row >= rows)
                continue;
            auto* vector = return_row<Packed>(p, base + row) + column * 8 + (lane % 4) * 2;
            const auto packed = pack_return_row(acc[m], r);
            __stbl(vector, packed.first);
            __stbl(vector + 1, packed.second);
        }
    }
}

template <int Rows, int NTile, typename Project, bool Packed, bool BulkReturns = false>
__device__ __forceinline__ void routed_staged_store(const Launch& p, const typename Project::Result& acc,
                                                    int live_rows, int base, int column, uint8_t* memory) {
    constexpr int Vectors = NTile / 8;
    constexpr int StoreGroup = std::min(Vectors, 32);
    static_assert(Vectors % StoreGroup == 0);
    static_assert(!BulkReturns || (Packed && StoreGroup == 32));
    static_assert(Project::ScratchBytes >= Rows * NTile * sizeof(bf16));
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int warp_m = warp % Project::MWarps;
    const int warp_n = warp / Project::MWarps;
    auto* staging = reinterpret_cast<uint4*>(memory);
    // The staging area overlays the AIU buffers after their last consumer.
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < Project::MPanels; ++m) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = (warp_m * Project::MPanels + m) * TileM + lane / 4 + r * 8;
            if (row >= live_rows)
                continue;
            const auto packed = pack_return_row(acc.block[m], r);
            auto* lane_values = staging + row * Vectors + warp_n * 8 + (lane % 4) * 2;
            lane_values[0] = packed.first;
            lane_values[1] = packed.second;
        }
    }
    __syncthreads();
    if constexpr (BulkReturns) {
        constexpr int Batch = 2;
        constexpr int WarpsPerBlock = Project::Threads / 32;
        const int rank = __ppu_read_firstlane(p.rank);
        const int scalar_column = __ppu_read_firstlane(column);
        auto scatter_row = [&](int destination_rank, int64_t slot, uint4 payload) {
            auto* destination = reinterpret_cast<uint4*>(p.peers[destination_rank] + p.return_offset);
            destination += slot * (H / 8) + scalar_column * Vectors + lane;
            if (destination_rank == rank)
                __ppu_global_store_bulk_b32x4(destination, payload);
            else
                __ppu_remote_store_bulk_ncp_b32x4(destination, payload);
        };
        int row = __ppu_read_firstlane(warp);
        for (; row + (Batch - 1) * WarpsPerBlock < live_rows; row += Batch * WarpsPerBlock) {
            uint32_t descriptors[Batch];
            uint4 payloads[Batch];
            #pragma unroll
            for (int i = 0; i < Batch; ++i) {
                const int source_row = row + i * WarpsPerBlock;
                descriptors[i] = __ppu_read_firstlane(uint32_t(p.return_rows[base + source_row]));
                payloads[i] = __ppu_shared_load_bulk_b32x4(staging + source_row * Vectors + lane);
            }
            #pragma unroll
            for (int i = 0; i < Batch; ++i)
                scatter_row(descriptors[i] >> ReturnPeerShift,
                            int64_t(descriptors[i] & ReturnSlotMask), payloads[i]);
        }
        if constexpr (Batch > 1)
            for (; row < live_rows; row += WarpsPerBlock) {
                const uint32_t descriptor = __ppu_read_firstlane(uint32_t(p.return_rows[base + row]));
                const uint4 payload = __ppu_shared_load_bulk_b32x4(staging + row * Vectors + lane);
                scatter_row(descriptor >> ReturnPeerShift, int64_t(descriptor & ReturnSlotMask), payload);
            }
        return;
    }
    // Each group writes a contiguous column tile to one destination row.
    const int col = lane % StoreGroup;
    for (int row = tid / StoreGroup; row < live_rows; row += Project::Threads / StoreGroup) {
        auto* target = return_row<Packed>(p, base + row) + column * Vectors;
        #pragma unroll
        for (int i = 0; i < Vectors; i += StoreGroup) {
            const auto* source = staging + row * Vectors + col + i;
            auto* destination = target + col + i;
            __stbl(destination, *source);
        }
    }
}

}  // namespace gc_moe
