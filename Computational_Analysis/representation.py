"""Build the same reference features with disk-backed preparation arrays."""
from pathlib import Path
import gc
import mmap
import tempfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pjce_thesis.baselines import reference as ref


def release_pages(array):
    """Flush mapped data and let Linux reclaim its resident file pages."""
    array.flush()
    array._mmap.madvise(mmap.MADV_DONTNEED)


class TimingRepresentation(ref.Representation):
    def __init__(self, data, ds, seed, rep, fit):
        if rep == 'tfidf':
            super().__init__(data, ds, seed, rep, fit)
            return
        self.data, self.ds, self.seed, self.rep = data, ds, seed, rep
        temporary = Path(__file__).resolve().parents[1] / 'Temporary'
        self.scratch = tempfile.TemporaryDirectory(prefix='timing_features_', dir=temporary)
        directory = Path(self.scratch.name)
        count = len(data['folds'])
        raw = np.lib.format.open_memmap(directory / 'raw.npy', mode='w+', dtype=np.float32, shape=(count, 3072))
        source = (ref.EXTERNAL_ROOT / f'five_seed_all_inputs/cache/{seed}' if ds == 'sentnob'
                  else ref.EXTERNAL_ROOT / f'{seed}/BSC/hidden_vector_ablation')
        for i, expert in enumerate(ref.EXPERTS):
            for fold in range(3):
                rows = pd.read_csv(source / expert / f'fold{fold}_oof_rows.csv').source_index.to_numpy()
                values = np.load(source / expert / f'fold{fold}_oof_mean.npy', mmap_mode='r')
                raw[rows, i * 768:(i + 1) * 768] = values
            release_pages(raw)
        fitting = np.lib.format.open_memmap(directory / 'fitting.npy', mode='w+', dtype=np.float64, shape=(len(fit), 3072))
        for start in range(0, len(fit), 256):
            fitting[start:start + 256] = raw[fit[start:start + 256]]
        release_pages(fitting)
        release_pages(raw)
        # Features are independent: each ordinary fit sees every fitting row in
        # its original order. Column blocks bound temporary allocations.
        chunks = []
        for start in range(0, 3072, 64):
            chunks.append(StandardScaler().fit(fitting[:, start:start + 64]))
            release_pages(fitting)
        self.transformer = StandardScaler()
        for name in ['mean_', 'var_', 'scale_']:
            setattr(self.transformer, name, np.concatenate([getattr(c, name) for c in chunks]))
        self.transformer.n_features_in_ = 3072
        self.transformer.n_samples_seen_ = chunks[0].n_samples_seen_
        del fitting
        (directory / 'fitting.npy').unlink()
        gc.collect()
        self.train = np.lib.format.open_memmap(directory / 'scaled.npy', mode='w+', dtype=np.float64, shape=(count, 3072))
        for start in range(0, count, 256):
            self.train[start:start + 256] = self.transformer.transform(raw[start:start + 256].astype(float))
        release_pages(self.train)
        del raw
        (directory / 'raw.npy').unlink()
