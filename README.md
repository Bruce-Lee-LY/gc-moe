# GC MoE

GC MoE accelerates mixture-of-experts inference with low-precision decode kernels for NVIDIA GPUs and Sail PPUs.

GC MoE provides expert-parallel mixture-of-experts (MoE) decode operators for
NVIDIA GPUs and Sail PPUs. The operators dispatch tokens to routed experts
and combine routed and optional fused shared-expert outputs into BF16 results.

The CuTe DSL backend uses CUDA Graphs and Green Contexts to overlap token
dispatch with Tensor Core computation. It supports FP8/FP4 decode on Hopper
and Blackwell, and adds NVFP4 and a dedicated Kimi K3 path with BF16 shared
experts on Blackwell.

On Sail ZW-M890P, the backend uses Tensor Cells for W4A4 and W4A8 routed decode.
An optional fused W8A8 PTPC shared expert can run on a side stream alongside
routed computation.

Both backends ship in a single Python wheel and JIT-compile their kernels on
first use.

Test procedures, benchmark configuration, and results are in the
[accuracy and performance guide](docs/README.md).

## Operator overview

SM100 and SM103 provide the general FP8/FP4, NVFP4 and Kimi K3 operators.
SM90 and SM120 each have a dedicated operator. Each CUDA figure shows (a) the
work of every graph role and (b) how the roles overlap across the two Green
Contexts: solid bars are role execution, dashed arrows completion joins and
dotted arrows data gates.

**`fp8_fp4_gc_moe`** — SM100 (compute capabilities 10.0 and 10.3), three
roles on two Green Contexts; combine joins both.

![Roles and Green Context parallelism of fp8_fp4_gc_moe on SM100](assets/fp8_fp4_gc_moe.png)

**`nvfp4_nvfp4_gc_moe`** — SM100 (compute capabilities 10.0 and 10.3), three
roles on two Green Contexts; combine joins both.

![NVFP4 dispatch, routed and shared compute, and combine on two Green Contexts](assets/nvfp4_nvfp4_gc_moe.png)

**`fp8_fp4_gc_moe_k3`** — SM100 (compute capabilities 10.0 and 10.3), five
base roles for live input rows. Front feeds Router, and Router feeds Dispatch.
On Green Contexts, Compute waits for Front completion unless early shared
enables a programmatic dependency. Finalize joins Dispatch and Compute. If Routed Assist runs,
it follows Dispatch and Finalize joins Assist and Compute. Split-K adds a
Reduce node after Finalize. A rank with zero physical input rows runs Dispatch,
Compute and Finalize to publish and retire the workspace.

![Roles and Green Context parallelism of fp8_fp4_gc_moe_k3 on SM100](assets/fp8_fp4_gc_moe_k3.png)

**`sm90_fp8_fp4_gc_moe`** — SM90 (`sm_90a`), five roles on two Green
Contexts with the shared-expert phase split into dedicated L1 and L2 GEMM
roles in the split schedule shown. On Green Contexts, Dispatch and SE L1 can
start independently. A bounded SE L2 can use a launch-order edge from SE L1. Combine joins all local producers.

![Roles and Green Context parallelism of sm90_fp8_fp4_gc_moe on SM90](assets/sm90_fp8_fp4_gc_moe.png)

**`sm120_fp8_fp4_gc_moe`** — SM120 (compute capability 12.0), three roles on
two Green Contexts. Dispatch and Compute are independent graph roots in
Green mode. Routed Compute waits for the expert counters from Dispatch.

![Roles and Green Context parallelism of sm120_fp8_fp4_gc_moe on SM120](assets/sm120_fp8_fp4_gc_moe.png)

The Sail diagrams show the main stream and an optional shared expert on a side
stream when the scheduler overlaps the two.

**`ppu_fp4_fp4_gc_moe`** runs W4A4 routed experts on Sail ZW-M890P. The W1
epilogue applies the route weight before requantizing the SwiGLU output to
MXFP4 for W2.

![W4A4 PPU dispatch, routed and shared compute, and combine on Sail streams](assets/ppu_fp4_fp4_gc_moe.png)

**`ppu_fp8_fp4_gc_moe`** runs W4A8 routed experts on Sail ZW-M890P. W2
consumes per-token FP8 activations, and Combine applies the route weights to
the returned BF16 rows.

![W4A8 PPU dispatch, routed and shared compute, and combine on Sail streams](assets/ppu_fp8_fp4_gc_moe.png)

## Quick start

### CUDA requirements

- Linux and an NVIDIA Hopper or Blackwell GPU. The Hopper SM90 path uses
  `sm_90a` kernels and is validated on H20 and H100. The Blackwell SM100 path
  supports compute capabilities 10.0 and 10.3, selecting `sm_100f` or
  `sm_103f`, respectively. The SM120 path uses `sm_120a` kernels and is
  validated on RTX PRO 5000 (compute capability 12.0).
- A CUDA driver supporting Green Contexts. Multi-GPU execution also requires
  peer-accessible GPUs and PyTorch symmetric memory, with one process per GPU.
  On SM120, `GC_MOE_SM120_TRANSPORT=nccl` lifts the peer-access requirement:
  peers without a load/store path are reached over the NIC through NCCL GIN.
  This includes peers on other hosts, so expert parallelism can span hosts
  (validated at EP16 on two 8-GPU hosts); `p2p` is limited to one host.
  This needs NCCL 2.32 and nccl4py with its CuTe DSL device bindings.
- Python 3.10 or later.
- A CUDA Toolkit assembler, resolved at `/usr/local/cuda/bin/ptxas` by default. The validated
  assembler is ptxas 13.2.78.

The CUDA package versions are pinned in [requirements.txt](requirements.txt).

### Installation

The same wheel contains both backends. Run the installation commands from the
repository root. For CUDA, install the pinned dependencies from
`requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

For PPU, activate the Sail SDK 2.2.0 environment with Sail PyTorch.

Build and install the wheel in the target environment.

```bash
bash build.sh
python -m pip install dist/*.whl
```

`build.sh` uses `python` from `PATH` and replaces the existing `build/`, `dist/`
and package metadata directories. Kernel compilation happens when the operator
first encounters a new configuration. The CUDA JIT uses the assembler at
`/usr/local/cuda/bin/ptxas` by default. Set `GC_MOE_PTXAS` to select another
assembler compatible with the generated PTX.

For editable development, use `python -m pip install -e .` instead of installing
the wheel. Wheel versions include the Git revision for a clean tree, or
`+local` for a dirty tree or a source copy without Git metadata. Set
`GC_MOE_USE_LOCAL_VERSION=0` to build the plain public version.

## Interfaces

The public entry points are exported from `gc_moe`. SM100 and SM103 use the following
allocation, weight transform and execution interfaces.

| Interface | Purpose |
| --- | --- |
| `GCSymmBuffer` | Own SM100 input views, peer addresses and workspace storage. |
| `fp8_fp4_gc_moe` | Write routed-expert output, optionally including shared experts, into `y`. |
| `get_block_m_for_gc_moe` | Query the token block size for SM100 and SM120 shared-input scale staging. |
| `get_symm_buffer_for_gc_moe` | Allocate and rendezvous the symmetric input and workspace buffers. |
| `transform_weights_for_gc_moe` | Convert quantized routed or shared weights to the required layout. |
| `NVFP4GCSymmBuffer` | Own NVFP4 input views, activation scales, peer addresses and workspace storage. |
| `nvfp4_nvfp4_gc_moe` | Write routed NVFP4 expert output, optionally including FP8 shared experts, into `y`. |
| `get_block_m_for_gc_moe_nvfp4` | Return `(routed_m, shared_m)` for the local token count. Producers writing `shared_l1_acts_sf` directly use `shared_m` for the within-tile row permutation. |
| `get_symm_buffer_for_gc_moe_nvfp4` | Allocate and rendezvous the NVFP4 input and workspace buffers. |
| `transform_weights_for_gc_moe_nvfp4` | Prepare routed NVFP4 weight triplets or shared FP8 weight pairs for the operator. |
| `GCK3SymmBuffer` | Own K3 input views, peer addresses and workspace storage. |
| `fp8_fp4_gc_moe_k3` | Run K3 from BF16 post-attention hidden states through routing, SiTU experts, and the projected sum with an optional prefix. |
| `get_block_m_for_gc_moe_k3` | Query the routed token block size for the expert-parallel group and local token count. |
| `get_symm_buffer_for_gc_moe_k3` | Allocate and rendezvous the K3 input and workspace buffers. |
| `transform_weights_for_gc_moe_k3` | Pack routed FP4 weight pairs or dense BF16 shared weights into the K3 slice-major layout. |

Hopper uses separate SM90 interfaces, also exported from `gc_moe`:

| Interface | Purpose |
| --- | --- |
| `SM90GCSymmBuffer` | Own the independent SM90 input views, peer addresses and workspace storage. |
| `sm90_fp8_fp4_gc_moe` | Write Hopper routed-expert output, optionally including fused shared experts, into `y`. |
| `get_symm_buffer_for_gc_moe_sm90` | Allocate and rendezvous the Hopper input and workspace buffers. |
| `transform_weights_for_gc_moe_sm90` | Convert routed MXFP4 or shared FP8 weights to the SM90 layout. |

SM120 (compute capability 12.0) has separate interfaces.

| Interface | Purpose |
| --- | --- |
| `SM120GCSymmBuffer` | Own SM120 input views, peer addresses and workspace storage. |
| `sm120_fp8_fp4_gc_moe` | Write SM120 routed and optional fused shared output into `y`. |
| `get_symm_buffer_for_gc_moe_sm120` | Allocate and rendezvous the SM120 workspace. |
| `transform_weights_for_gc_moe_sm120` | Convert quantized routed or shared weights for SM120. |

Sail ZW-M890P exports its PPU interfaces from `gc_moe`.

| Interface | Purpose |
| --- | --- |
| `PPUGCSymmBuffer` | Own caller-staged inputs, peer mailboxes and local decode scratch. |
| `ppu_fp4_fp4_gc_moe` | Run W4A4 decode with a `routed_precision="fp4_fp4"` workspace and write BF16 output into `y`. |
| `ppu_fp8_fp4_gc_moe` | Run W4A8 decode with a `routed_precision="fp8_fp4"` workspace and write BF16 output into `y`. |
| `get_symm_buffer_for_gc_moe_ppu` | Allocate a PPU workspace for the selected routed precision and expert-parallel group. |
| `transform_weights_for_gc_moe_ppu` | Pack routed MXFP4 weights or W8A8 PTPC shared weights into the Tensor Cell layout. |

Pack each routed weight set once with
`transform_weights_for_gc_moe_ppu(..., routed_precision=workspace.routed_precision)`.
Stage activations, scales and top-k routes into the workspace before decode.
All ranks call decode in the same order with a common `num_tokens_bound`.
The scheduler selects tiles using the expert geometry and that bound.

For a W8A8 PTPC shared expert, allocate the workspace with
`num_shared_experts=1` and `shared_fp8_fp8_ptpc=True`. Pass E4M3 weights and FP32
per-channel scales to the packer with `routed_precision` omitted. Supply the
packed pairs as `shared_l1_weights` and `shared_l2_weights` to either decode API.
See the [W4A8 PPU API example](docs/ppu/zw-m890p_w4a8_gc_moe.md).

### Input contract

For `fp8_fp4_gc_moe`, let `H` and `I` be the hidden and intermediate sizes,
`E` the total routed experts, `P` the number of ranks, and `T = y.shape[0]`
the local token count.

| Tensor | Shape | Type |
| --- | --- | --- |
| `buffer.x[:T]` | `[T, H]` | `torch.float8_e4m3fn` |
| `buffer.x_sf[:T]` | `[T, H / 128]` | `torch.int32`, four K32 UE8M0 scales per value |
| `buffer.topk_idx[:T]` | `[T, topk]` | `torch.int64`, global expert IDs |
| `buffer.topk_weights[:T]` | `[T, topk]` | `torch.float32` |
| `y` | `[T, H]` | Contiguous `torch.bfloat16` |
| `cumulative_local_expert_recv_stats` (optional) | `[E / P]` | Contiguous `torch.int32`, zero before a new accumulation interval |

Use CUDA tensors with `recipe=(1, 1, 32)` and `activation='swiglu'`. Use a
positive `H` divisible by 256 and a positive `I` divisible by 128 with
`I <= 4096`. Distribute `E <= 2048` evenly across ranks with at most 512 experts
per rank. Require `topk >= 1` and `topk + bool(num_shared_experts) <= 32`.
Use `buffer.num_max_tokens_per_rank` for the actual workspace capacity.
See the [host interface](gc_moe/apis/gc_moe.py) for layout and alignment checks.

Pass quantized `(data, scales)` pairs to `transform_weights_for_gc_moe`.
Routed W1 and W2 store two FP4 values per `torch.int8` byte, with contiguous
shapes `[E / P, 2 * I, H / 2]` (gate rows first) and `[E / P, H, I / 2]`.
Supply MN-major, TMA-aligned weight scales.

Pack each weight set once outside CUDA Graph capture and reuse the returned
pairs. Order source writes, packing and decode across streams. Serialize use
of each workspace, keep captured storage alive and recapture if storage or
layout changes. Retire graphs and outstanding GPU work before destroying the
workspace.

### Routed experts

Initialize the process group and select the local CUDA device before allocation.
All ranks participate in allocation and decode. This example uses prequantized
inputs and routed weights.

```python
import torch
import gc_moe

buffer = gc_moe.get_symm_buffer_for_gc_moe(group, E, capacity, topk, H, I)
w1, w2 = gc_moe.transform_weights_for_gc_moe(l1_weights, l2_weights)
T = x_fp8.shape[0]

def stage_routed(workspace):
    workspace.x[:T].copy_(x_fp8)
    workspace.x_sf[:T].copy_(x_sf)
    workspace.topk_idx[:T].copy_(topk_idx)
    workspace.topk_weights[:T].copy_(topk_weights)

stage_routed(buffer)
y = torch.empty((T, H), dtype=torch.bfloat16, device=x_fp8.device)
gc_moe.fp8_fp4_gc_moe(y, w1, w2, buffer, activation_clamp=10.0)
```

### Fused shared experts

Set `num_shared_experts=S` and pack the shared FP8 weight pairs separately.
The W1 and W2 inputs have shapes `[2 * S * I, H]` and `[H, S * I]`.
Use `shared_recipe=(1, 1, 32)` or `(1, 128, 128)`. For K128 weights, expand
the scales to one packed row per output row before packing.

Shared activation scales use K32 for either recipe. Stage
`shared_l1_acts_sf` using the block size for the current token count.
The example below adds one shared expert using prepared K128 weights.

```python
se_buffer = gc_moe.get_symm_buffer_for_gc_moe(
    group, E, capacity, topk, H, I, num_shared_experts=1,
)
sw1, sw2 = gc_moe.transform_weights_for_gc_moe(shared_l1_weights, shared_l2_weights)
stage_routed(se_buffer)

block_m = gc_moe.get_block_m_for_gc_moe(
    group.size(), E, se_buffer.num_max_tokens_per_rank, T, topk,
)
t = torch.arange(T, device=x_fp8.device)
u = t % block_m
rows = ((t // block_m) * ((block_m + 127) // 128 * 128)
        + (u // 128) * 128 + (u % 32) * 4 + (u // 32 % 4))
se_buffer.shared_l1_acts_sf.zero_()
se_buffer.shared_l1_acts_sf[rows] = x_sf

gc_moe.fp8_fp4_gc_moe(
    y, w1, w2, se_buffer, shared_l1_weights=sw1, shared_l2_weights=sw2,
    shared_recipe=(1, 128, 128), activation_clamp=10.0,
)
```

## Configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `GC_MOE_USE_LOCAL_VERSION` | `1` | Include a local revision in the wheel version; use `0` for the public version. |
| `GC_MOE_WHEEL_CUDA_VERSION` | Unset | Append a user-provided CUDA label to the local wheel version. |
| `GC_MOE_PTXAS` | `/usr/local/cuda/bin/ptxas` | Select the assembler used by the JIT. |
| `GC_MOE_DISPATCH_SMS` | `8` for ≤8 ranks; otherwise `16` | Override the SM100 dispatch SM request for the operator's communication group; the driver determines the aligned dispatch/compute partition. |
| `GC_MOE_PRIMARY_CTX` | `0` | Run the role kernels in the primary context instead of Green contexts; the SM split then fixes grid sizes only. |
| `GC_MOE_BALANCED_WORKQUEUES` | `1` | Request balanced Green workqueues when supported by the driver. |
| `GC_MOE_NVLINK_BARRIER_TIMEOUT_SECS` | `3600` | Set the positive cross-rank barrier timeout in seconds. |
| `GC_MOE_SM120_TRANSPORT` | `p2p` | SM120 transport. `p2p` uses PyTorch symmetric memory; `nccl` registers the workspace as an NCCL window, keeps P2P for the peers NCCL maps and reaches the others over GIN (NIC). |
| `GC_MOE_SM120_GIN_PEERS` | `auto` | With `GC_MOE_SM120_TRANSPORT=nccl`: `auto` uses GIN only for peers without a load/store path, `all` uses GIN for every peer, `none` fails if any peer needs GIN. |

## Community

Interested in GC MoE? Scan the QR code to join our community chat and discuss
the project with us.

<img src="docs/gc_chat.png" width="260" alt="GC MoE community chat QR code">

## License

GC MoE is released under the [MIT License](LICENSE).

## Acknowledgments

GC MoE draws inspiration from [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). Thank their
developers for their open-source contributions.

## Citation

If you use GC MoE in your research, please cite:

```bibtex
@misc{gcmoe2026,
  title = {GC MoE: FP8/FP4 and NVFP4 Mixture-of-Experts Inference with CUDA Green Contexts},
  author = {{Alibaba Group}},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/alibaba/gc-moe}},
}
```
