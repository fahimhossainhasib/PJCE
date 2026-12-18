"""Verify preparation memory changes preserve numerical results."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'
import numpy as np
import pandas as pd
from Computational_Analysis.representation import TimingRepresentation
from pjce_thesis.baselines import reference as ref
from pjce_thesis.baselines.geometry import build_boxes


class TimingMemoryTests(unittest.TestCase):
    def setUp(self):
        (PROJECT / 'Temporary').mkdir(exist_ok=True)

    def test_mapped_features_are_identical(self):
        rng = np.random.default_rng(12)
        previous = getattr(ref, 'EXTERNAL_ROOT', None)
        with tempfile.TemporaryDirectory(dir=PROJECT / 'Temporary') as folder:
            ref.EXTERNAL_ROOT = Path(folder)
            folds = np.arange(48) % 3
            for expert in ref.EXPERTS:
                target = ref.EXTERNAL_ROOT / 'five_seed_all_inputs/cache/1' / expert
                target.mkdir(parents=True)
                for fold in range(3):
                    rows = np.flatnonzero(folds == fold)
                    pd.DataFrame({'source_index': rows}).to_csv(target / f'fold{fold}_oof_rows.csv', index=False)
                    np.save(target / f'fold{fold}_oof_mean.npy', rng.normal(size=(len(rows), 768)).astype(np.float16))
            data, fit = {'folds': folds}, np.arange(40)
            old = ref.Representation(data, 'sentnob', 1, 'meanpool', fit)
            new = TimingRepresentation(data, 'sentnob', 1, 'meanpool', fit)
            for name in ['mean_', 'var_', 'scale_']:
                np.testing.assert_array_equal(getattr(old.transformer, name), getattr(new.transformer, name))
            np.testing.assert_array_equal(old.train, new.train)
            new.train = None
            new.scratch.cleanup()
        ref.EXTERNAL_ROOT = previous

    def test_uncached_box_construction_is_identical(self):
        x = np.random.default_rng(12).uniform(size=(300, 8))
        low, high = build_boxes(x, theta=.5)
        uncached_low, uncached_high = build_boxes(x, theta=.5, cache_distances=False)
        np.testing.assert_array_equal(low, uncached_low)
        np.testing.assert_array_equal(high, uncached_high)
        compact = low.copy()
        self.assertIsNone(compact.base)


if __name__ == '__main__':
    unittest.main()
