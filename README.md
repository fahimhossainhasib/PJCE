# PJCE thesis experiments

Code, configurations, datasets and reference results for Pairwise Joint-Correctness Estimation (PJCE). Read `Train_PJCE/train.py` for the model, targets, training loop, masking and sentiment fusion. `IMPLEMENTATION.md` identifies original components, adapted algorithms and libraries.

**Ensemble training defaults to CPU with one computational thread.** Transformer fine-tuning and the saved-expert export task use CUDA. Timing uses CPU only.

## 1. Install

Use Linux and Python 3.12 (the verified interpreter was 3.12.3). From this directory:

```bash
bash Environment/setup.sh cpu
.venv/bin/python Environment/check.py
```

For a CUDA 12.8-compatible GPU/driver, install the GPU build instead:

```bash
bash Environment/setup.sh cuda
.venv/bin/python Environment/check.py --require-gpu
```

The setup script installs dependencies without keeping a pip download cache. `requirements.txt` includes the experiment dependencies; `Environment/requirements-lock.txt` records the complete original verification environment. CPU and CUDA PyTorch builds differ. Internet access is required for installation and downloading pretrained models. Do not copy another machine's `.venv`; create it locally.

## 2. CPU-only neural reproduction

This route needs no Transformer checkpoints or GPU. It uses the supplied frozen expert logits and recorded partitions from `Reference_Results/Artifacts`, then trains PJCE, capacity-matched stacking and the three trained ablation controls on CPU.

```bash
.venv/bin/python run.py --stage neural --reference-inputs --check-inputs
.venv/bin/python run.py --stage neural --reference-inputs
```

New checkpoints and predictions are written under `Outputs/neural`. Scores and comparisons with the thesis are saved as `Outputs/reports/cpu_neural_comparison.csv` and `cpu_neural_means.csv`. This route verifies the ensemble calculations from saved logits; it does not regenerate Transformer outputs or run reference-based baselines, which additionally need mean-pooled features.

The verified CPU rerun of PJCE and stacking reproduced all twelve thesis checkpoints bit for bit and all development/test labels exactly. Other machines or dependency builds are not guaranteed to produce identical training results. The separate GPU rerun changed some neural scores. Transformer fine-tuning was not rerun in that verification.

## 3. Regenerate outputs from saved experts (GPU)

The large fine-tuned expert archives are external. Set their root using an environment variable; no source edit is needed:

```bash
export PJCE_EXPERT_ROOT=/absolute/path/to/Expert_Archives
.venv/bin/python run.py --stage export --check-inputs
.venv/bin/python run.py --stage export
```

Required archive layout:

```text
Expert_Archives/
  1/sentnob/banglabert/banglabert_seed1_fold0_model.zip
  1/sentnob/banglabert/banglabert_seed1_fold0_predictions.zip
  ...
```

There are 72 model archives and 72 matching prediction archives: datasets `sentnob`, `BSC`; seeds `1`, `42`, `2026`; experts `banglabert`, `indicbertv2`, `xlmr`, `mbert`; folds `0`, `1`, `2`. Prediction archives supply CSV row identities/labels, not new prediction values. Models and row metadata are checked against the bundled datasets and partitions. The export task calculates new logits and mean-pooled vectors. Historical feature caches are optional comparisons and are never used as new model inputs.

If `PJCE_EXPERT_ROOT` is unset, the default is `Expert_Archives/` inside this project. Archives are read only; one is temporarily extracted at a time. The task needs disk space for the exported mean vectors and sufficient GPU memory. Exact requirements depend on the machine. After moving exported outputs between machines, run the assembly command below to rebuild cache links.

```bash
.venv/bin/python Export_Experts/assemble.py
```

## 4. Full CPU ensemble experiments

After expert export/assembly, run:

```bash
.venv/bin/python run.py --check-inputs
.venv/bin/python run.py
.venv/bin/python Select_Architecture/search.py
.venv/bin/python Evaluate/ablation_tests.py
```

The default `run.py` stage is `ensemble`: it trains all five neural configurations, fusion/PA/PP/CHADE/E-CHADE baselines, META-DES and FH-DES, selects FH-DES parameters, calculates scores and paired uncertainty, and draws figures. Architecture selection is separate and uses development data only. `--stage all` explicitly combines GPU expert export and CPU ensemble fitting.

Completed stages are reused. **Use a clean checkout for a new reproduction.** Existing GPU checkpoints are rejected by the CPU runner rather than silently reused or overwritten. Preserve previous outputs before starting a different experiment. A directory containing an incomplete fitting run must be inspected and moved aside before retrying; the code refuses to overwrite fitted models.

## 5. CPU computational evaluation

After classification, architecture selection and ablation tests:

```bash
.venv/bin/python Computational_Analysis/complete_timing.py
```

This optional benchmark requires Linux, a working user systemd session/cgroup resource controls, and adequate RAM/disk space. It launches isolated one-thread CPU workers, limits memory and stops under excessive memory pressure. It saves raw measurements, session medians, per-seed summaries, environment details and prediction checks under `Outputs/timing`. Transformer execution, model loading and training are excluded from timing. Timing is hardware/load dependent and is not expected to equal the thesis exactly. This is a substantial benchmark, not a quick installation check.

## 6. Optional Transformer fine-tuning (GPU)

To fit one expert from its pinned pretrained model and export its outputs:

```bash
.venv/bin/python Fine_Tune_Experts/train.py --dataset sentnob --seed 1 --expert banglabert --fold 0 --device cuda
```

Repeat for all dataset/seed/expert/fold combinations, then run `Export_Experts/assemble.py`. This route needs Hugging Face access to the model identifiers in `configs/experts.json`. The pretrained revisions are pinned for this release but were not independently established as the exact revisions used by every historical Kaggle fit. Fine-tuning is supplied as code and has not been verified by a full fresh training run. Do not mix newly fine-tuned outputs with the saved-expert reproduction in one `Outputs` directory.

## Tests and task folders

```bash
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -v
```

CPU tests run without a GPU; the explicit CUDA fitting test is skipped when CUDA is unavailable.

| Folder | Purpose |
|---|---|
| `Fine_Tune_Experts` | Optional Transformer fitting and export |
| `Export_Experts` | Read saved archives, calculate logits/features and assemble inputs |
| `Train_PJCE` | PJCE and shared neural training/prediction calculations |
| `Train_Baselines` | Neural stacking, fusion, PA/PP, CHADE/E-CHADE, META-DES and FH-DES |
| `Train_Ablations` | Binary-pair and global-correctness controls |
| `Select_Architecture` | Development-only depth/width search |
| `Evaluate` | Metrics, paired tests, confidence intervals, comparisons and figures |
| `Computational_Analysis` | CPU timing and summaries |
| `configs` | Model/training/statistical settings |
| `datasets` | Raw datasets, integrity manifest and recorded partitions |
| `Reference_Results` | Preserved thesis inputs, checkpoints and results |
| `src/pjce_thesis` | Shared numerical functions and loaders |
| `third_party` | Source implementations with notices retained |
| `Outputs`, `Logs`, `Temporary` | Generated data, logs and temporary extraction; excluded from Git |

`progress.json` records workflow progress. The submitted numerical verification records are in `Verification/`. The local full verification report is `Outputs/VERIFICATION_REPORT.md`. Historical verification records describe their actual CPU/GPU devices; changing a default does not change an existing checkpoint's provenance.
