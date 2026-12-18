"""Run the per-seed paired tests shown beside A1–A4 results."""
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
from pjce_thesis.data import load_bundle
from pjce_thesis.statistics import paired


def per_seed_ablation_tests():
    work = PROJECT / 'Outputs'
    rows = []
    comparisons = [
        ('A1', 'pjce', 'pjce_unmasked'),
        ('A2', 'pjce_unmasked', 'binary_pairs'),
        ('A3', 'pjce', 'global625'),
        ('A4', 'binary_pairs', 'global623'),
    ]
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            data = load_bundle(work / 'inputs' / dataset / str(seed) / 'inputs.npz')
            predictions = {}
            for name in ['pjce', 'global625', 'binary_pairs', 'global623']:
                with np.load(work / 'neural' / dataset / str(seed) / name / 'test.npz') as result:
                    predictions[name] = result['predictions']
            with np.load(work / 'neural' / dataset / str(seed) / 'pjce/unmasked_test.npz') as result:
                predictions['pjce_unmasked'] = result['predictions']
            for label, first, second in comparisons:
                result = paired(data['test_labels'], predictions[first], predictions[second],
                                data['test_texts'], randomizations=10000, bootstrap_samples=0)
                rows.append({'dataset': dataset, 'seed': seed, 'ablation': label,
                             'first': first, 'second': second, **result})
                pd.DataFrame(rows).to_csv(work / 'reports/ablation_per_seed_tests.csv', index=False)
                print('ABLATION_TEST', dataset, seed, label, result, flush=True)


if __name__ == '__main__':
    per_seed_ablation_tests()
