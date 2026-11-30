"""Public allocation and weight preparation for the NVFP4 GC MoE roles."""

from __future__ import annotations

import types

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from ..jit_kernels.heuristics.nvfp4_gc_moe import get_block_m_for_gc_moe_nvfp4, get_ring_tokens
from ..layout.nvfp4_gc_moe import (
    MAX_DISPATCH_PULL_BYTES, NVFP4GCBufferLayout, ROUTED_SCALE_CODE_BYTES,
    ROUTED_SCALE_HEADER_BYTES, ROUTED_SCALE_PAIR_RECORD_BYTES, TOKEN_ALIGNMENT,
    align, routed_input_row_bytes,
)


def _check_activation(activation):
    if activation not in ('swiglu', 'swiglu_oai'):
        raise ValueError('expected swiglu or swiglu_oai activation')


class NVFP4GCSymmBuffer:
    """Symmetric NVFP4 staging and ring workspace on the rank's CUDA device.

    Routed payload is int8 packed E2M1 with the first value in the low
    nibble. x_sf is int32 (four K16 UE4M3 bytes), x_gsf is FP32 per token.
    The routed staging views can have strides between rows.
    Each token routes to distinct experts. A negative route ID skips that slot.
    Stage K32 shared activation scales using the local shared GEMM M tile.
    Serialize calls and keep captured addresses alive through completion of
    all graphs using this workspace.
    """

    _views = ('x', 'x_sf', 'x_gsf', 'topk_idx', 'topk_weights',
              'shared_l1_acts', 'shared_l1_acts_sf', 'shared_l2_acts',
              'shared_l2_acts_sf', 'l1_acts', 'l1_acts_sf', 'l2_acts', 'l2_acts_sf')

    def __init__(self, group: dist.ProcessGroup, num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int, hidden: int,
                 intermediate_hidden: int, num_shared_experts: int = 0,
                 mma_type: str = 'fp4xfp4', activation: str = 'swiglu'):
        if mma_type != 'fp4xfp4':
            raise ValueError('NVFP4 GC MoE requires fp4xfp4')
        _check_activation(activation)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('allocate the NVFP4 workspace outside CUDA Graph capture')
        if (group.size() <= 0 or num_experts <= 0 or num_experts % group.size() or
                num_max_tokens_per_rank <= 0 or not 0 < num_topk <= num_experts):
            raise ValueError('invalid NVFP4 GC expert count, top-k or capacity')
        self.group = group
        self.rank_idx = dist.get_rank(group=group)
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = align(num_max_tokens_per_rank, TOKEN_ALIGNMENT)
        self.num_topk = num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type, self.activation = mma_type, activation
        num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        ring_tokens, sf_ring_tokens = get_ring_tokens(
            group.size(), num_experts, self.num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, num_sms)
        self.layout = NVFP4GCBufferLayout(group.size(), num_experts,
                                     self.num_max_tokens_per_rank, num_topk,
                                     hidden, intermediate_hidden, ring_tokens,
                                     sf_ring_tokens, num_shared_experts,
                                     routed_input_row=(
                                         group.size() > 1 and num_shared_experts > 0 and
                                         routed_input_row_bytes(hidden, num_topk) <= MAX_DISPATCH_PULL_BYTES))
        allocator = torch if group.size() == 1 else symm_mem
        self.buffer = allocator.empty(self.layout.nbytes, dtype=torch.int8, device='cuda')
        self.handle = (types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                           if group.size() == 1 else symm_mem.rendezvous(self.buffer, group=group))
        peer_addresses = tuple(int(ptr) for ptr in self.handle.buffer_ptrs)
        if (len(peer_addresses) != group.size() or
                any(ptr <= 0 or ptr % 16 for ptr in peer_addresses) or
                peer_addresses[self.rank_idx] != self.buffer.data_ptr()):
            raise RuntimeError('symmetric rendezvous returned invalid peer addresses')
        self.peer_addresses = peer_addresses
        self.buffer.zero_()
        group.barrier().wait()
        torch.cuda.synchronize()
        self._prepared = {}
        views = self.layout.views
        for name in self._views:
            spec = views[name]
            view = None
            if spec.nbytes:
                raw = self.buffer.narrow(0, spec.offset, spec.nbytes).view(getattr(torch, spec.dtype))
                view = raw.as_strided(spec.shape, spec.stride) if spec.stride else raw.view(spec.shape)
            setattr(self, name, view)

    def release_cached_weights(self):
        """Drop cached weight bindings while retaining the symmetric allocation.

        Serialize with launches and retire every caller-owned graph using this
        workspace first. This waits for outstanding work on the workspace device.
        """
        if self.buffer is None:
            return
        from ..runtime.nvfp4_gc_moe import release_workspace_graphs

        with torch.cuda.device(self.buffer.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('release NVFP4 weight bindings outside CUDA Graph capture')
            torch.cuda.synchronize(self.buffer.device)
            release_workspace_graphs(self.buffer.data_ptr())
            self._prepared.clear()

    def destroy(self):
        """Release staging and prepared maps after retiring the caller's graphs."""
        self.release_cached_weights()
        for name in self._views:
            setattr(self, name, None)
        self.peer_addresses = self.handle = self.buffer = self.group = None


def get_symm_buffer_for_gc_moe_nvfp4(group, num_experts, num_max_tokens_per_rank,
                                    num_topk, hidden, intermediate_hidden,
                                    num_shared_experts=0, mma_type='fp4xfp4', activation='swiglu'):
    return NVFP4GCSymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk,
                            hidden, intermediate_hidden, num_shared_experts, mma_type, activation)


def _interleave_rows(tensor):
    rows, width = tensor.shape[-2:]
    gate, up = tensor.split(rows // 2, dim=-2)
    shape = (*tensor.shape[:-2], rows // 16, 8, width)
    return torch.stack((gate.reshape(shape), up.reshape(shape)), dim=-3).reshape(tensor.shape)


def _utccp_sf(sf):
    rows, packs = sf.shape[-2:]
    shuffled = sf.reshape(*sf.shape[:-2], rows // 128, 4, 32, packs)
    shuffled = shuffled.transpose(-3, -2).reshape(sf.shape)
    # Allocate in K-major order even for a singleton K axis, whose stride
    # contiguous() is otherwise free to leave at one.
    packed = torch.empty((*sf.shape[:-2], packs, rows), dtype=sf.dtype, device=sf.device)
    return packed.transpose(-1, -2).copy_(shuffled)


def _encode_routed_scales(sf):
    """Encode pairs of K64 planes losslessly, with a separate base for each plane."""
    experts, rows, packs = sf.shape
    out = torch.empty((experts, rows // 128, packs // 2, ROUTED_SCALE_PAIR_RECORD_BYTES),
                      device=sf.device, dtype=torch.uint8)
    overflow = torch.zeros((), device=sf.device, dtype=torch.bool)
    for e in range(experts):
        x = sf[e].reshape(rows // 128, 128, packs).transpose(1, 2).contiguous()
        x = x.view(torch.uint8).reshape(-1, 128, 4)
        lower = x.amin(dim=(1, 2))
        delta = x - lower[:, None, None]
        overflow |= (delta.amax() > 31)
        rec = out[e].view(-1, ROUTED_SCALE_PAIR_RECORD_BYTES)
        rec[:, :ROUTED_SCALE_HEADER_BYTES].zero_()
        rec[:, :2] = lower.view(-1, 2)
        codes = rec[:, ROUTED_SCALE_HEADER_BYTES:].view(-1, 2, ROUTED_SCALE_CODE_BYTES)
        rows_of_bytes = delta.reshape(-1, 32, 4, 4)
        lo = rows_of_bytes & 15
        codes[:, :, :256] = (lo[:, :, 0::2] | (lo[:, :, 1::2] << 4)).reshape(-1, 2, 256)
        upper = rows_of_bytes >> 4
        nib = upper[:, :, 0] | (upper[:, :, 1] << 1) | (upper[:, :, 2] << 2) | (upper[:, :, 3] << 3)
        codes[:, :, 256:] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).reshape(-1, 2, 64)
    return sf if overflow.item() else out


def _prepare_weight(weight, *, routed, layer1, block_sf=False):
    payload, sf, *gsf = weight
    ranks, dtype, segment, gran = (3, torch.int8, 64, 16) if routed else (2, torch.float8_e4m3fn, 128, 32)
    if (payload.ndim != ranks or payload.dtype != dtype or not payload.is_contiguous() or
            payload.size(-1) % segment or payload.size(-2) % 128):
        raise ValueError('invalid NVFP4 packed weight geometry')
    k = payload.size(-1) * (2 if routed else 1)
    if block_sf:
        if sf.dtype != torch.uint8 or sf.shape != (payload.size(-2) // 128, k // 128):
            raise ValueError('shared block scales must be one UE8M0 byte per 128x128 tile')
    elif sf.dtype != torch.int32 or sf.shape != (*payload.shape[:-1], k // (4 * gran)):
        raise ValueError('weight SF must be int32 packed K16 (routed) or K32 (shared)')
    if routed:
        shape = (payload.size(0), 2) if layer1 else (payload.size(0),)
        if gsf[0].dtype != torch.float32 or gsf[0].shape != shape or not gsf[0].is_contiguous():
            raise ValueError(f'routed weight requires contiguous FP32 GSF of shape {shape}')
    device = torch.device('cuda', torch.cuda.current_device())
    if any(t.device != device for t in weight):
        raise ValueError('prepare weights on the current CUDA device')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('prepare NVFP4 weights outside CUDA Graph capture')
    stream = torch.cuda.current_stream()
    payload.record_stream(stream)
    sf.record_stream(stream)
    if block_sf:
        sf = sf.contiguous()
    if layer1:
        # Use a byte view so the eight-row permutation is bit exact for FP8.
        if not routed:
            payload = _interleave_rows(payload.view(torch.uint8)).view(dtype)
        if not block_sf:
            sf = _interleave_rows(sf)
    rows, cols = payload.shape[-2:]
    if not block_sf:
        sf = _utccp_sf(sf)
    if routed and cols % 128 == 0:
        experts = payload.size(0)
        n_tiles, k_tiles = rows // 128, cols // 64
        repacked = torch.empty((experts, n_tiles, k_tiles, 64, 128),
                               device=device, dtype=payload.dtype)
        sectors = torch.arange(512, device=device)
        permutation = sectors ^ ((sectors >> 3) & 3)
        for expert, source in enumerate(payload.unbind()):
            if layer1:
                source = _interleave_rows(source)
            tiles = source.view(n_tiles, 128, k_tiles, 64).transpose(1, 2).contiguous()
            torch.index_select(tiles.view(n_tiles, k_tiles, 512, 16), 2, permutation,
                               out=repacked[expert].view(n_tiles, k_tiles, 512, 16))
    else:
        if routed and layer1:
            payload = _interleave_rows(payload)
        repacked = payload.reshape(*payload.shape[:-2], rows, cols // segment, segment)
        repacked = repacked.transpose(-3, -2).contiguous()
    return (repacked, _encode_routed_scales(sf) if routed else sf, *gsf)


def transform_weights_for_gc_moe_nvfp4(l1_weights, l2_weights, activation='swiglu'):
    """Prepare routed NVFP4 triplets or shared FP8 pairs outside graph capture.

    Routed W1 and W2 are encoded independently on each rank. For each
    projection, the block scales use lossless 5-bit deltas if every local
    expert's 128-row K64 planes have a scale-code range (max - min) of at
    most 31. If any plane exceeds 31, all block scales for that projection
    on this rank retain the packed int32 UTCCP layout.
    """
    _check_activation(activation)
    weights = (l1_weights, l2_weights)
    if (any(not isinstance(w, (tuple, list)) or len(w) not in (2, 3) or
            any(not isinstance(t, torch.Tensor) for t in w) for w in weights) or
            len(l1_weights) != len(l2_weights)):
        raise ValueError('expected two routed (payload, SF, GSF) triplets or two shared (payload, SF) pairs')
    routed = len(l1_weights) == 3
    if l1_weights[1].dtype != l2_weights[1].dtype:
        raise ValueError('W1 and W2 must use the same weight scale format')
    block_sf = not routed and l1_weights[1].dtype == torch.uint8
    return (_prepare_weight(l1_weights, routed=routed, layer1=True, block_sf=block_sf),
            _prepare_weight(l2_weights, routed=routed, layer1=False, block_sf=block_sf))


def nvfp4_nvfp4_gc_moe(y, l1_weights, l2_weights, sym_buffer,
                       shared_l1_weights=None, shared_l2_weights=None,
                       cumulative_local_expert_recv_stats=None, *,
                       recipe=(1, 1, 16), activation='swiglu',
                       activation_clamp=None, activation_alpha=1.0,
                       fast_math=True, shared_recipe=(1, 1, 32)):
    """Launch NVFP4 routed MoE, with one optional fused MXFP8 shared expert."""
    from ..apis.nvfp4_gc_moe import nvfp4_nvfp4_gc_moe as launch

    launch(y, l1_weights, l2_weights, sym_buffer, shared_l1_weights, shared_l2_weights,
           cumulative_local_expert_recv_stats, recipe, activation, activation_clamp,
           activation_alpha, fast_math, shared_recipe)
