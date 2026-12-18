# Implementation inventory

The inventory distinguishes study-specific implementation, adaptations of published algorithms, and unchanged libraries. Implementing a standard algorithm is not a claim to invent it.

| Component | Main files | Category |
|---|---|---|
| PJCE networks, four correctness targets, masking, marginal averaging and fusion | `Train_PJCE/train.py` | Study-specific method implementation |
| CPU training, early stopping and prediction exports | `Train_PJCE/train.py` | Study-specific experimental infrastructure using PyTorch |
| Expert archive inference and row alignment | `Export_Experts/export.py`, `Export_Experts/assemble.py` | Study-specific integration using Transformers/tokenizers |
| Transformer expert fine-tuning | `Fine_Tune_Experts/train.py` | Fine-tuning and feature-export pipeline using pretrained Transformer libraries |
| Saved expert-output download and assembly | `Download_Data/prepare.py` | Data distribution, integrity checks and input preparation |
| Stacking and global/binary controls | `Train_Baselines/train.py`, `Train_Ablations/train.py` | Study-specific implementations of conventional neural comparisons |
| META-DES | `src/pjce_thesis/baselines/meta.py`, `reference.py` | Adapted published method: K7, output-profile K5, 21 features, 21–10–1 competence network; maximum posterior replaces decision-boundary distance |
| FH-DES-M/C | `src/pjce_thesis/baselines/geometry.py`, `reference.py` | Adapted author construction/membership rules, accelerated calculations, internal-validation parameter selection |
| PA/PP | `src/pjce_thesis/baselines/pairwise.py` | Independent implementation from the published pairwise algorithms; static training counts |
| CHADE/E-CHADE | `src/pjce_thesis/baselines/chains.py`, `Train_Baselines/train.py` | Independent chain implementations using sklearn trees; fallback, tree backend and E-CHADE vote threshold are study settings |
| Static/uniform fusion | `Train_Baselines/train.py` | Conventional fusion rules; static weights use development macro-F1 |
| Metrics, significance, intervals and figures | `Evaluate/results.py`, `src/pjce_thesis/statistics.py` | Study-specific evaluation using NumPy/sklearn/SciPy |
| CPU timing | `Computational_Analysis/time_models.py`, `complete_timing.py`, `representation.py` | Study-specific timing and summary calculations |
| Libraries | `Environment/requirements-lock.txt`, `third_party/` | Unchanged PyTorch, Transformers, NumPy, SciPy, sklearn, pandas, Numba, DESlib and other dependencies |

Selected FH-DES source: https://github.com/redavtalab/FH-DES at commit `cfe3c9e575544c8dc53473acbd82eaf5f9df72cb`. Original source notices are retained in `third_party/`. PA/PP source publication: DOI 10.1145/2695664.2695754.

Configurations are in `configs/`. Raw datasets and recorded grouped partitions are in `datasets/`. `Reference_Results/` preserves comparison artifacts; `Outputs/` holds new calculations. Ensemble fitting defaults to CPU. Tests are in `tests/`.

The timing preparation uses disk-backed feature arrays and compact copies of constructed box boundaries. Ordinary-page allocation and isolated workers prevent desktop memory-compaction stalls. Numerical checks in `tests/test_timing_memory.py` compare the memory-saving preparations with the original operations; completed reference workers also verify saved predictions and hyperbox hashes.
