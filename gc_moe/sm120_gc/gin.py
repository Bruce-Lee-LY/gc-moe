"""NCCL window and GIN device communicator for the SM120 NIC transport.

The window holds this rank's workspace followed by one shadow workspace per
peer, all with the same layout. A peer that NCCL maps for load/store keeps
its P2P address in the peer table; a GIN peer's entry points at its local
shadow instead, so the role kernels read and write the shadow unchanged and
only the two cross-rank sync points move data over the NIC:

- dispatch: after the input-ready publish, each rank puts the routes it wrote
  into a GIN peer's shadow to that peer (with a signal); the receiver waits
  for the signal and gets the peer's inputs into the peer's shadow.
- combine: each rank puts the returns it wrote into a GIN peer's shadow to
  that peer (with a signal) instead of the remote compute_ready store.

When one LSA team covers all ranks and GIN is not forced, skip GIN and shadows.
"""
from __future__ import annotations

import ctypes
from dataclasses import replace
import os

import torch
import torch.distributed as dist


def gin_devcomm_nbytes() -> int:
    import nccl.bindings.nccl as bindings
    return int(bindings.dev_comm_dtype.itemsize)


def _broadcast_unique_id(group, rank):
    import nccl.core as nc
    payload = [bytes(nc.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=dist.get_global_rank(group, 0), group=group)
    return nc.UniqueId.from_bytes(payload[0])


class GinWorkspace:
    """Own the NCCL communicator, device communicator and registered window."""

    def __init__(self, group, rank, layout):
        gin_peers = os.environ.get('GC_MOE_SM120_GIN_PEERS', 'auto')
        if gin_peers not in ('auto', 'all', 'none'):
            raise ValueError('GC_MOE_SM120_GIN_PEERS must be auto, all or none')
        import nccl.core as nc
        ranks = group.size()
        self.comm = nc.Communicator.init(ranks, rank, _broadcast_unique_id(group, rank))
        use_gin = gin_peers == 'all' or (gin_peers == 'auto' and self.comm.n_lsa_teams != 1)
        if use_gin:
            self.layout = replace(layout, gin_devcomm_bytes=gin_devcomm_nbytes())
            # One input-ready and one return signal per source rank.
            reqs = nc.NCCLDevCommRequirements(
                gin_signal_count=2 * ranks,
                gin_connection_type=nc.NcclGinConnectionType.FULL,
                # One context per peer: puts to different peers do not share a queue.
                gin_context_count=ranks,
                # Many puts add to one signal slot; weak signals can drop adds.
                gin_strong_signals_required=True)
            self.dev_comm = self.comm.create_dev_comm(reqs)
            alloc_bytes = (ranks + 1) * self.layout.nbytes
        else:
            self.layout = layout
            self.dev_comm = None
            alloc_bytes = layout.nbytes
        self.raw = nc.mem_alloc(alloc_bytes)
        whole = torch.from_dlpack(self.raw).view(torch.int8)
        self.buffer = whole[:self.layout.nbytes]
        self.window = self.comm.register_window(self.raw, nc.WindowFlag.COLL_SYMMETRIC)
        base = self.buffer.data_ptr()
        addresses, mask = [], 0
        for peer in range(ranks):
            ptr = 0 if peer == rank else int(self.window.get_peer_device_pointer(peer, 0) or 0)
            if peer == rank:
                addresses.append(base)
            elif ptr and gin_peers != 'all':
                addresses.append(ptr)
            elif not use_gin:
                raise RuntimeError(f'NCCL maps no load/store path to peer {peer}')
            else:
                addresses.append(base + (peer + 1) * self.layout.nbytes)
                mask |= 1 << peer
        self.peer_addresses = tuple(addresses)
        self.gin_mask = mask

    def write_handles(self, buffer):
        """Store the by-value ncclDevComm, the window handle and the GIN mask."""
        import nccl.bindings.nccl as bindings
        size = int(bindings.dev_comm_dtype.itemsize)
        host = ctypes.string_at(int(self.dev_comm.dev_comm.ptr), size)
        views = self.layout.views
        spec = views['gin_devcomm']
        buffer.narrow(0, spec.offset, size).copy_(
            torch.frombuffer(bytearray(host), dtype=torch.int8))
        window_value = ctypes.c_uint64.from_address(int(self.window._window.handle_ptr)).value
        spec = views['gin_window']
        buffer.narrow(0, spec.offset, 8).view(torch.int64)[0] = window_value
        spec = views['gin_mask']
        buffer.narrow(0, spec.offset, 4).view(torch.int32)[0] = self.gin_mask

    def destroy(self):
        if self.window is not None:
            self.window.close()
        self.window = self.dev_comm = self.buffer = self.raw = None
        if self.comm is not None:
            self.comm.destroy()
            self.comm = None
