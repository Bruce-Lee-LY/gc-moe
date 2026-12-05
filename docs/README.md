# GC MoE Accuracy and Performance

[Performance results](#performance) · [Run tests and benchmarks](#tests-and-benchmarks) · [Test and benchmark configuration](#test-and-benchmark-configuration)

## Performance

Decode latency comparing GC MoE with the baselines in the linked reports using graph replay.
Kimi K3 on GB200 covers EP8, EP16 and EP32 at 1–128 tokens per rank. The other
decode sweeps cover 1–256 tokens per rank. Total tokens equal the per-rank count
multiplied by the number of ranks. The figures use the measurements recorded in the
linked reports.

### Hopper

#### H20

DSV4.1-Flash on eight NVIDIA H20 GPUs.

##### Routed experts (non-SE)

![DSV4.1-Flash non-SE: GC MoE versus Mega MoE latency and speedup on eight H20 GPUs](sm90/h20_dsv41_flash_gc_moe.png)

[Full H20 non-SE accuracy and performance data](sm90/h20_gc_moe.md).

##### Fused shared experts (SE)

![DSV4.1-Flash fused SE: gc_se versus gc_unfused and mega_unfused on eight H20 GPUs](sm90/h20_dsv41_flash_gc_moe_se.png)

[Full H20 SE accuracy and performance data](sm90/h20_gc_moe_se.md).

#### H100 / L20Z

DSV4.1-Flash on eight NVIDIA L20Z (H100) GPUs.

##### Routed experts (non-SE)

![DSV4.1-Flash non-SE: GC MoE versus Mega MoE latency and speedup on eight H100 GPUs](sm90/h100_dsv41_flash_gc_moe.png)

[Full H100 non-SE accuracy and performance data](sm90/h100_gc_moe.md).

##### Fused shared experts (SE)

![DSV4.1-Flash fused SE: gc_se versus gc_unfused and mega_unfused on eight H100 GPUs](sm90/h100_dsv41_flash_gc_moe_se.png)

[Full H100 SE accuracy and performance data](sm90/h100_gc_moe_se.md).

### Blackwell

#### B300 / L20D

On eight NVIDIA L20D (B300) GPUs, the FP8/FP4 results cover GLM5.2 and DSV4.1-Flash.
The NVFP4 results cover MiniMax M3.1 Flash and GLM-5.2.

##### Routed experts (non-SE)

![GLM5.2 non-SE: GC MoE versus Mega MoE latency and speedup on eight B300 GPUs](sm103/b300_glm52_gc_moe.png)

![DSV4.1-Flash non-SE: GC MoE versus Mega MoE latency and speedup on eight B300 GPUs](sm103/b300_dsv41_flash_gc_moe.png)

[Full B300 non-SE accuracy and performance data](sm103/b300_gc_moe.md).

![MiniMax M3.1 Flash NVFP4 non-SE: GC MoE versus DeepGEMM Mega MoE and FlashInfer MegaMoE on eight B300 GPUs](sm103/b300_m31_flash_nvfp4_gc_moe.png)

![GLM-5.2 NVFP4 non-SE: GC MoE versus DeepGEMM Mega MoE and FlashInfer MegaMoE on eight B300 GPUs](sm103/b300_glm52_nvfp4_gc_moe.png)

[B300 NVFP4 non-SE accuracy and performance data](sm103/b300_nvfp4_gc_moe.md).

##### Fused shared experts (SE)

![GLM5.2 fused SE: GC MoE versus Mega MoE latency and speedup on eight B300 GPUs](sm103/b300_glm52_gc_moe_se.png)

![DSV4.1-Flash fused SE: GC MoE versus Mega MoE latency and speedup on eight B300 GPUs](sm103/b300_dsv41_flash_gc_moe_se.png)

[Full B300 SE accuracy and performance data](sm103/b300_gc_moe_se.md).

![MiniMax M3.1 Flash NVFP4 fused SE: GC MoE versus DeepGEMM Mega MoE on eight B300 GPUs](sm103/b300_m31_flash_nvfp4_gc_moe_se.png)

![GLM-5.2 NVFP4 fused SE: GC MoE versus DeepGEMM Mega MoE on eight B300 GPUs](sm103/b300_glm52_nvfp4_gc_moe_se.png)

[B300 NVFP4 SE accuracy and performance data](sm103/b300_nvfp4_gc_moe_se.md).

#### GB200 / L20A

GLM5.2 and DSV4.1-Flash on 32 NVIDIA L20A (GB200) GPUs. Kimi K3 results cover 8, 16 and 32 GPUs.

##### Routed experts (non-SE)

![GLM5.2 non-SE: GC MoE versus Mega MoE latency and speedup on 32 GB200 GPUs](sm100/gb200_glm52_gc_moe.png)

![DSV4.1-Flash non-SE: GC MoE versus Mega MoE latency and speedup on 32 GB200 GPUs](sm100/gb200_dsv41_flash_gc_moe.png)

[Full GB200 non-SE accuracy and performance data](sm100/gb200_gc_moe.md).

##### Fused shared experts (SE)

![GLM5.2 fused SE: GC MoE versus Mega MoE latency and speedup on 32 GB200 GPUs](sm100/gb200_glm52_gc_moe_se.png)

![DSV4.1-Flash fused SE: GC MoE versus Mega MoE latency and speedup on 32 GB200 GPUs](sm100/gb200_dsv41_flash_gc_moe_se.png)

[Full GB200 SE accuracy and performance data](sm100/gb200_gc_moe_se.md).

![Kimi K3 full-output decode latency and speedup for GC MoE K3, SGLang Mega MoE K3 and vLLM Mega MoE K3 on 8, 16 and 32 GB200 GPUs](sm100/gb200_gc_moe_k3.png)

[Full GB200 Kimi K3 accuracy and performance data](sm100/gb200_gc_moe_k3.md).

#### RTX PRO 5000

GLM5.2 and DSV4.1-Flash on eight NVIDIA RTX PRO 5000 72GB Blackwell GPUs.

##### Routed experts (non-SE)

![GLM5.2 non-SE: GC MoE versus FlashInfer Cake and CuTeDSL on eight RTX PRO 5000 GPUs](sm120/pro5000_glm52_gc_moe.png)

![DSV4.1-Flash non-SE: GC MoE versus FlashInfer Cake and CuTeDSL on eight RTX PRO 5000 GPUs](sm120/pro5000_dsv41_flash_gc_moe.png)

[Full RTX PRO 5000 non-SE accuracy and performance data](sm120/pro5000_gc_moe.md).

##### Fused shared experts (SE)

![GLM5.2 fused SE latency and speedup over Cake on eight RTX PRO 5000 GPUs](sm120/pro5000_glm52_gc_moe_se.png)

![DSV4.1-Flash fused SE latency and speedup over Cake on eight RTX PRO 5000 GPUs](sm120/pro5000_dsv41_flash_gc_moe_se.png)

[Full RTX PRO 5000 SE accuracy and performance data](sm120/pro5000_gc_moe_se.md).

### Sail

#### ZW-M890P

DSV4-Flash and DSV4.1-Flash on ZW-M890P PPUs. The linked reports cover EP8 and EP16.

##### W4A4 routed experts

![DSV4-Flash W4A4 routed latency and speedup over MegaMoE at EP8](ppu/zw-m890p_dsv4_flash_w4a4_gc_moe_ep8.png)

![DSV4.1-Flash W4A4 routed latency and speedup over MegaMoE at EP8](ppu/zw-m890p_dsv41_flash_w4a4_gc_moe_ep8.png)

[W4A4 routed accuracy and performance](ppu/zw-m890p_w4a4_gc_moe.md).

##### W4A4 routed with fused W8A8 PTPC shared experts

![DSV4-Flash W4A4 with fused W8A8 PTPC SE latency and speedup at EP8](ppu/zw-m890p_dsv4_flash_w4a4_gc_moe_se_ep8.png)

![DSV4.1-Flash W4A4 with fused W8A8 PTPC SE latency and speedup at EP8](ppu/zw-m890p_dsv41_flash_w4a4_gc_moe_se_ep8.png)

[W4A4 fused SE accuracy and performance](ppu/zw-m890p_w4a4_gc_moe_se.md).

##### W4A8 routed decode

[W4A8 routed experts](ppu/zw-m890p_w4a8_gc_moe.md) and
[W4A8 with fused W8A8 PTPC shared experts](ppu/zw-m890p_w4a8_gc_moe_se.md).

## Tests and benchmarks

Set up the target environment using the [installation guide](../README.md#installation).

The `tests/` and `benchmarks/` directories group suites by backend under
`sm90/`, `sm100/`, `sm120/`, and `ppu/`. The Blackwell FP8/FP4, NVFP4,
and Kimi K3 suites are under `sm100/`.

[requirements.txt](../requirements.txt) records the exact versions used for the
CUDA runtime, build, tests and benchmarks. It also includes `deep-gemm==2.8.2`, which
is used by the comparison scripts. Use a reference build exposing
`deep_gemm.fp8_fp4_mega_moe` for SM100 comparisons or
`deep_gemm.sm90_fp8_fp4_mega_moe` for Hopper comparisons.

The SM100 FP8/FP4 suites below use `deep_gemm.fp8_fp4_mega_moe` as the baseline,
with separate input buffers and weight transforms for each operator.
Activate the Python environment for the tests and run these commands from the
repository root. Set `GC_MOE_PYTHON_BIN` to use that environment's interpreter.

```bash
export GC_MOE_PYTHON_BIN="$(command -v python)"
# Non-SE, followed by fused SE: accuracy and performance on eight GPUs.
bash scripts/run.sh 8 both
bash scripts/run_se.sh 8 both
```

See [the routed-expert test](../tests/sm100/test_gc_moe.py) for quantization, distributed
initialization and Eager/CUDA Graph execution.
For complete shared-weight preparation and an independent mathematical
reference, see [the SE test](../tests/sm100/test_gc_moe_se.py).

Both scripts default to the following model presets:

| Model | Hidden | Intermediate | Routed experts | Top-k | Shared experts in SE | Shared weight K group |
| --- | --- | --- | --- | --- | --- | --- |
| `glm5.2` | 6144 | 2048 | 256 | 8 | 1 | 128 |
| `dsv4.1-flash` | 5120 | 2304 | 384 | 6 | 1 | 32 |

The stages are `test`, `bench` and `both`. Select models with `--models` and
accuracy categories with `--test-categories`:

```bash
bash scripts/run.sh 8 test --models glm5.2 --test-categories default
bash scripts/run.sh 8 test --models glm5.2 --test-categories boundary
bash scripts/run.sh 8 test --models glm5.2 --test-categories asymmetric
bash scripts/run_se.sh 8 bench --models glm5.2
```

The SM100 K3 tests use the complete Kimi K3 routed and shared-expert output. Use `both` to run accuracy tests
and benchmarks on eight GPUs.

```bash
bash scripts/run_k3.sh 8 both
```

The SM90 wrappers use the DSV4.1-Flash preset. Pass `--gc-only` when the
DeepGEMM build lacks the SM90 comparison kernels. The SE wrapper then tests
the fused shared expert against the independent reference and times the fused
operator. The DeepGEMM quantization utilities are still required.

```bash
bash scripts/run_sm90.sh 4 both --gc-only
bash scripts/run_sm90_se.sh 4 both --gc-only
```

The SM120 benchmarks use FlashInfer Cake MegaMoE and optionally FlashInfer
CuTe DSL W4A8 MegaMoE for routed experts. Pass `--arms gc` to the benchmark
stage when FlashInfer is unavailable.

```bash
bash scripts/run_sm120.sh 8 test
bash scripts/run_sm120.sh 8 bench --arms baseline,cake,gc
bash scripts/run_sm120_se.sh 8 both
```

Use the Sail SDK 2.2.0 environment for the PPU runners. Both runners accept
`--model dsv4-flash` and `--model dsv4.1-flash`. Pass `--w4a4` (the default)
or `--w4a8` before the test or benchmark arguments to select routed precision.
See the [W4A8 PPU setup](ppu/zw-m890p_w4a8_gc_moe.md).

```bash
bash scripts/run_ppu.sh test --w4a4 --model dsv4-flash --mask --asymmetric
bash scripts/run_ppu.sh readiness --w4a4 --model dsv4-flash --mode graph --steps 4
bash scripts/run_ppu_se.sh readiness --w4a4 --model dsv4.1-flash --mode graph --steps 4
bash scripts/run_ppu_se.sh bench --w4a4 --model dsv4-flash --warmup 20 --iters 100 --repeats 13
bash scripts/run_ppu_se.sh bench --w4a8 --model dsv4.1-flash --warmup 20 --iters 100 --repeats 13
```

### Test and benchmark configuration

| Environment variable | Default | Effect |
| --- | --- | --- |
| `GC_MOE_NUM_GPUS` | `8` | Select the rank count when no positional GPU count is supplied. |
| `GC_MOE_PYTHON_BIN` | `/opt/conda310/bin/python` | Select the test and benchmark interpreter. |
| `GC_MOE_MODELS` | All presets | Select a comma-separated model list; `--models` takes precedence. |
| `GC_MOE_TEST_CATEGORIES` | `default,boundary,asymmetric` | Select accuracy categories; `--test-categories` takes precedence. |
| `GC_MOE_RESULT_DIR` | A new temporary directory | Choose the raw JSON output directory. |
| `GC_MOE_TEST_PORT` | `MASTER_PORT` or `29501` | Select the accuracy launch port. |
| `GC_MOE_BENCH_PORT` | `29502` | Select the benchmark launch port. |
| `GC_MOE_GPU_IDLE_WAIT_S` | `30` | Set the idle-wait progress message interval; waiting continues until GPUs are idle. |
| `GC_MOE_GPU_IDLE_MIN_FREE_MIB` | `51200` | Set the minimum free memory per selected GPU. |
| `GC_MOE_TEST_SCRIPT` | `tests/sm100/test_gc_moe.py` | Override the accuracy entry point. |
| `GC_MOE_BENCH_SCRIPT` | `benchmarks/sm100/benchmark_gc_moe.py` | Override the benchmark entry point. |
| `GC_MOE_RESULT_SUFFIX` | Empty | Append a suffix to result filenames. |
| `GC_MOE_SE_MODE` | `0` | Enable shared-expert launch arguments. |

`scripts/run_se.sh` sets the SE entry points, result suffix and mode. CUDA,
NCCL, PyTorch and torchrun retain their standard environment variable names,
such as `CUDA_VISIBLE_DEVICES`, `NCCL_DEBUG`, `LOCAL_RANK` and `MASTER_PORT`.
