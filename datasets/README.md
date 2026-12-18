# Dataset inputs

| Directory or file | Contents |
|---|---|
| `raw/sentnob/Train.csv` | SentNoB official training partition |
| `raw/sentnob/Val.csv` | SentNoB official development partition |
| `raw/sentnob/Test.csv` | SentNoB official test partition |
| `raw/BSC/bn_all_train.tsv` | BSC official training partition |
| `raw/BSC/bn_all_dev.tsv` | BSC official development partition |
| `raw/BSC/bn_all_test.tsv` | BSC official test partition |
| `splits/{dataset}/{seed}/fold_assignments.csv` | Training rows and recorded expert-fold assignments |
| `splits/{dataset}/{seed}/internal_split.npz` | Ensemble fitting and internal-validation indices, with saved scaling statistics |
| `manifest.json` | SHA256 hashes of the raw dataset files |

`src/pjce_thesis/experts/datasets.py` loads these files, validates the raw-file hashes and checks training-row alignment with the recorded folds. The BSC parser handles tab-containing text and quoted rows. Grouping uses Unicode NFKC normalization and collapsed whitespace.

The official partitions are preserved. Internal grouped splits prevent matching normalized texts from crossing expert folds or the ensemble fit/validation boundary. This does not remove duplicates between official partitions.

The datasets belong to their original authors. Their inclusion does not transfer ownership or grant a new redistribution license. Cite the original dataset publications when using the data; public redistribution rights have not been independently established for this release.
