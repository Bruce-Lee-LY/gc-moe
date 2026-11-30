"""Benchmark fused shared experts in GC NVFP4 and DeepGEMM NVFP4 Mega MoE."""

if __package__:
    from .benchmark_nvfp4_gc_moe import main
else:
    from benchmark_nvfp4_gc_moe import main


if __name__ == '__main__':
    main(shared=True)
