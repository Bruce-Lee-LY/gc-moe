#!/bin/bash
# Compare NVFP4 Mega MoE and GC MoE with the MiniMax M3.1 Flash and GLM-5.2 shared experts.
set -euo pipefail
WORK_PATH=$(cd "$(dirname "$0")" && pwd)
export GC_MOE_TEST_SCRIPT=tests/sm100/test_nvfp4_gc_moe_se.py
export GC_MOE_BENCH_SCRIPT=benchmarks/sm100/benchmark_nvfp4_gc_moe_se.py
export GC_MOE_RESULT_SUFFIX=_gc_se
export GC_MOE_SE_MODE=1
exec bash "$WORK_PATH/run_nvfp4.sh" "$@"
