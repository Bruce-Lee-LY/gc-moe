"""Checked launch configuration for the NVFP4 CuTe role graph."""

from ctypes import c_float
from dataclasses import dataclass
from math import inf, isfinite

import torch

from ..nvfp4_gc import NVFP4GCSymmBuffer, _check_activation, get_block_m_for_gc_moe_nvfp4
from ..layout.nvfp4_gc_moe import ROUTED_SCALE_LEGACY_RECORD_BYTES, ROUTED_SCALE_PAIR_RECORD_BYTES


@dataclass(frozen=True)
class ValidatedCall:
    tokens: int
    block_m: int
    shared_block_m: int
    hidden: int
    intermediate: int
    local_experts: int
    shared_experts: int
    shared_weight_gran_k: int
    clamp: float
    alpha: float
    oai: bool
    fast_math: bool


def _check_weight(w: torch.Tensor, expected: tuple[int, ...], dtype: torch.dtype,
                  name: str) -> None:
    if w.dtype != dtype or not w.is_cuda:
        raise ValueError(f"{name} needs dtype {dtype} and CUDA storage")
    if tuple(w.shape) != expected:
        raise ValueError(f'{name} needs K128 packed shape {expected}; call transform_weights_for_gc_moe_nvfp4 first')
    if not w.is_contiguous():
        raise ValueError(f'{name} packed storage must be contiguous')
    if w.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned for TMA")
    if any(w.stride(axis) * w.element_size() % 16 for axis in range(w.ndim - 1)):
        raise ValueError(f"{name} TMA strides must be 16-byte aligned")


def _check_sf(sf: torch.Tensor, expected: tuple[int, ...], name: str) -> None:
    if sf.dtype != torch.int32 or tuple(sf.shape) != expected or not sf.is_cuda:
        raise ValueError(f"{name} needs packed int32 scale shape {expected}")
    rows = expected[-2]
    if sf.stride(-2) != 1 or sf.stride(-1) < rows or sf.stride(-1) % 4:
        raise ValueError(f"{name} must have MN-major, 4-aligned TMA scale stride")
    if len(expected) == 3 and sf.stride(0) != sf.stride(-1) * expected[-1]:
        raise ValueError(f"{name} has invalid expert stride")
    if sf.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def validate_call(y, l1_weights, l2_weights, sym_buffer,
                  shared_l1_weights, shared_l2_weights, stats, recipe, activation,
                  activation_clamp, activation_alpha, fast_math, shared_recipe):
    if not isinstance(sym_buffer, NVFP4GCSymmBuffer) or sym_buffer.buffer is None:
        raise ValueError('symmetric buffer must be a live NVFP4GCSymmBuffer')
    if recipe != (1, 1, 16) or shared_recipe not in ((1, 1, 32), (1, 128, 128)):
        raise ValueError('expected K16 routed weights and K32 or 128x128 shared weights')
    _check_activation(activation)
    clamp = c_float(inf if activation_clamp is None else activation_clamp).value
    alpha = c_float(1.0 if activation_alpha is None else activation_alpha).value
    if not (clamp >= 0 and isfinite(alpha) and alpha > 0):
        raise ValueError('activation clamp must be nonnegative and alpha finite and positive')

    h, i, s = sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts
    ranks = sym_buffer.group.size()
    e = sym_buffer.num_experts // ranks
    device = sym_buffer.buffer.device
    if not isinstance(y, torch.Tensor) or y.ndim != 2:
        raise ValueError('y must have shape [T,H]')
    tokens = y.shape[0]
    if (y.device != device or y.dtype != torch.bfloat16 or not y.is_contiguous() or
            y.shape[1] != h or tokens > sym_buffer.num_max_tokens_per_rank):
        raise ValueError('y must be contiguous CUDA BF16 [T,H] within capacity')
    if tokens and y.data_ptr() % 16:
        raise ValueError('y must be 16-byte aligned for TMA')
    if (shared_l1_weights is not None) != bool(s) or (shared_l2_weights is not None) != bool(s):
        raise ValueError('shared W1/W2 must match the workspace configuration')

    def check_weight_tensors(weight, count):
        if (not isinstance(weight, (tuple, list)) or len(weight) != count or
                any(not isinstance(t, torch.Tensor) or t.device != device for t in weight)):
            raise ValueError(f'expected {count} NVFP4 weight tensors on {device}')

    for name, weight, n, k, gsf_shape in (
        ('W1', l1_weights, 2 * i, h, (e, 2)),
        ('W2', l2_weights, h, i, (e,)),
    ):
        check_weight_tensors(weight, 3)
        shape = (e,n//128,k//128,64,128) if weight[0].ndim == 5 else (e,k//128,n,64)
        _check_weight(weight[0], shape, torch.int8, name)
        # Encoded SF records are independent of the 4D or 5D payload layout.
        if weight[1].ndim == 4:
            paired = weight[1].size(-1) == ROUTED_SCALE_PAIR_RECORD_BYTES
            sf_shape = ((e, n // 128, k // 128, ROUTED_SCALE_PAIR_RECORD_BYTES) if paired else
                        (e, n // 128, k // 64, ROUTED_SCALE_LEGACY_RECORD_BYTES))
            _check_weight(weight[1], sf_shape, torch.uint8, name + ' encoded SF')
        else:
            _check_sf(weight[1], (e, n, k // 64), name + ' SF')
        if (weight[2].shape != gsf_shape or weight[2].dtype != torch.float32 or
                not weight[2].is_contiguous() or weight[2].data_ptr() % 4):
            raise ValueError(f'{name} GSF must be contiguous FP32 {gsf_shape}')
    if s:
        for name, weight, n, k in (
            ('shared W1', shared_l1_weights, 2 * i, h),
            ('shared W2', shared_l2_weights, h, i),
        ):
            check_weight_tensors(weight, 2)
            _check_weight(weight[0], (k // 128, n, 128), torch.float8_e4m3fn, name)
            if shared_recipe == (1, 128, 128):
                scale = weight[1]
                if (scale.dtype != torch.uint8 or scale.shape != (n // 128, k // 128)
                        or not scale.is_contiguous()):
                    raise ValueError(f'{name} needs one contiguous UE8M0 byte per 128x128 tile')
            else:
                _check_sf(weight[1], (n, k // 128), name + ' SF')
    if stats is not None and (not isinstance(stats, torch.Tensor) or stats.device != device or
                              stats.dtype != torch.int32 or stats.shape != (e,) or
                              not stats.is_contiguous()):
        raise ValueError('stats must be contiguous CUDA int32 [local_experts]')
    routed_m, shared_m = get_block_m_for_gc_moe_nvfp4(
        ranks, sym_buffer.num_experts, sym_buffer.num_max_tokens_per_rank, tokens, sym_buffer.num_topk)
    return ValidatedCall(tokens, routed_m, shared_m, h, i, e, s, shared_recipe[2], clamp, alpha,
                         activation == 'swiglu_oai', bool(fast_math))


def nvfp4_nvfp4_gc_moe(y, l1_weights, l2_weights, sym_buffer,
                       shared_l1_weights, shared_l2_weights, stats,
                       recipe, activation, activation_clamp, activation_alpha,
                       fast_math, shared_recipe):
    config = validate_call(y, l1_weights, l2_weights, sym_buffer, shared_l1_weights,
                           shared_l2_weights, stats, recipe, activation, activation_clamp,
                           activation_alpha, fast_math, shared_recipe)
    from ..jit_kernels.impls.sm100_nvfp4_nvfp4_gc_moe import launch_gc_moe_nvfp4
    launch_gc_moe_nvfp4(config, y, l1_weights, l2_weights, sym_buffer,
                        shared_l1_weights, shared_l2_weights, stats)
