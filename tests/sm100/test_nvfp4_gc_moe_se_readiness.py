"""Eight-rank MiniMax M3.1 Flash NVFP4 fused shared-expert readiness regression.

Run with torchrun --standalone --nproc-per-node=8 tests/sm100/test_nvfp4_gc_moe_se_readiness.py.
The shared expert uses MXFP8 activations and K32 weight scales.
"""

if __package__:
    from .test_nvfp4_gc_moe_readiness import main
else:
    from test_nvfp4_gc_moe_readiness import main


if __name__ == '__main__':
    main(shared=True)
