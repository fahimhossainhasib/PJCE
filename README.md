# PJCE thesis experiments

Code, configurations, datasets and reference results for Pairwise Joint-Correctness Estimation (PJCE). Read `Train_PJCE/train.py` for the model, targets, training loop, masking and sentiment fusion. `IMPLEMENTATION.md` identifies original components, adapted algorithms and libraries.

**Ensemble training defaults to CPU with one computational thread.** Transformer fine-tuning and the saved-expert export task use CUDA. Timing uses CPU only.

## 1. Install

Use Linux and Python 3.12; the recorded environment uses Python 3.12.3. From this directory:

```bash
bash Environment/setup.sh cpu
.venv/bin/python Environment/check.py
```

For a CUDA 12.8-compatible GPU/driver, install the GPU build instead:

```bash
bash Environment/setup.sh cuda
.venv/bin/python Environment/check.py --require-gpu
```

The setup script installs dependencies without keeping a pip download cache. `requirements.txt` includes the experiment dependencies; `Environment/requirements-lock.txt` records the recorded experiment environment. CPU and CUDA PyTorch builds differ.

## Choose a route

| Route | Starting point | GPU needed? | Experiments available afterward |
|---|---|---|---|
| 1. Train new experts | Raw datasets and pretrained Transformer models | Yes, for expert training/export | All downstream experiments |
| 2. Use saved expert outputs | Downloadable logits, hidden vectors and row metadata | No | All downstream experiments |

Choose one route in a clean checkout. Both routes produce the same input structure under `Outputs`; do not combine outputs from different expert runs. Route 1 produces newly fitted experts, so its scores need not match those from the thesis experts. Route 2 uses the recorded outputs of the thesis experts.

## Route 1: Train new experts

Install the CUDA environment from Section 1, then train and export all 72 experts:

```bash
.venv/bin/python Fine_Tune_Experts/train.py --all --device cuda
.venv/bin/python run.py --check-inputs
```

The task covers both datasets, seeds `1`, `42`, `2026`, four expert architectures and three folds. It exports out-of-fold, development and test logits and mean-pooled hidden vectors, then assembles the ensemble inputs. Completed expert fits are reused on restart. This route requires Hugging Face access to the pinned models in `configs/experts.json` and enough GPU memory, storage and training time.

To train just one expert instead:

```bash
.venv/bin/python Fine_Tune_Experts/train.py --dataset sentnob --seed 1 --expert banglabert --fold 0 --device cuda
```

After training individual experts, run `Export_Experts/assemble.py` once all 72 exports exist. The pretrained revisions are pinned for this release but were not independently established as the exact revisions used by every historical Kaggle fit.

Then continue with **Run all downstream experiments** below.

## Route 2: Use saved expert outputs

Install the CPU environment from Section 1, then run:

```bash
.venv/bin/python Download_Data/prepare.py
.venv/bin/python run.py --check-inputs
```

The setup command downloads six archives from the [saved expert outputs release](https://github.com/fahimhossainhasib/PJCE/releases/tag/expert-outputs-v1), checks archive and individual-file SHA-256 hashes, installs the data and assembles all inputs. Downloads resume after interruption. The package is approximately 1.08 GB compressed and contains:

- Sentiment logits from all 72 experts for out-of-fold, development and test examples.
- Mean-pooled hidden vectors needed by META-DES and FH-DES.
- Row metadata linking every output to its text and recorded fold.

The 72 Transformer checkpoints are **not needed** for this route. TF-IDF features are constructed from the datasets already in the repository. Downloaded archives are cached in `Outputs/downloads`; installed files are in `Outputs/experts`. Allow approximately 3 GB of disk space for downloading, installing and extracting this package, plus space for experiment results.

If the archives were downloaded through a browser, install them with:

```bash
.venv/bin/python Download_Data/prepare.py --archive-dir /path/to/archives
```

To check an existing installation or rebuild cache links after moving it:

```bash
.venv/bin/python Download_Data/prepare.py --check
```

Then continue with the same commands below.

## Run all downstream experiments

After completing either route:

```bash
.venv/bin/python run.py
.venv/bin/python Select_Architecture/search.py
.venv/bin/python Evaluate/ablation_tests.py
.venv/bin/python Computational_Analysis/complete_timing.py
```

The first command trains PJCE, capacity-matched stacking and the trained ablation controls; runs fusion, PA/PP, CHADE/E-CHADE, META-DES and FH-DES; selects FH-DES settings using internal validation; calculates classification metrics, paired tests and confidence intervals; and draws the available figures. The second command performs development-only architecture selection. The third calculates the per-seed ablation tests. The fourth measures CPU processing times, writes timing summaries and completes the result checks.

Ensemble models train on CPU by default. The timing benchmark requires Linux, a working user systemd session/cgroup resource controls, and sufficient memory. Its workers use one computational thread and stop under excessive memory pressure. Timings exclude Transformer execution, loading and training, and vary with hardware and system load.

Completed stages are reused. Existing GPU-fitted ensemble checkpoints are rejected by the CPU runner rather than silently reused. For an incomplete fitting directory, inspect and move it aside before retrying; completed fitted models are never overwritten. Results, figures and statistical tables are written under `Outputs`, with task logs under `Logs`.

## Tests and task folders

```bash
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -v
```

CPU tests run without a GPU; the explicit CUDA fitting test is skipped when CUDA is unavailable.

| Folder | Purpose |
|---|---|
| `Fine_Tune_Experts` | Route 1: Transformer fitting and output export |
| `Download_Data` | Route 2: download/install saved expert outputs |
| `Export_Experts` | Read separately supplied model archives and assemble expert outputs |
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

`progress.json` records workflow progress. Each fitted checkpoint records its training device.
