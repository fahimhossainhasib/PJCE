# Verification records

CPU retraining of PJCE and capacity-matched stacking covered both datasets and all three expert-training seeds: 12 fits. All saved model tensors matched the thesis checkpoints bit for bit; all 24 development/test prediction comparisons had zero changed labels. `cpu_retraining_comparison.csv` includes CPU means and original thesis scores. GPU comparison scores are excluded from this submission copy.

The submission checks verified the bundled input loader after relocating the code and ran the environment check with CUDA hidden. The CPU-only unit test run passed 14 tests and skipped the explicit CUDA test. A subsequent run with CUDA available passed all 15 tests. These checks do not constitute a fresh dependency installation or full Transformer fine-tuning. Hardware, dependency builds and training device can affect fresh training.
