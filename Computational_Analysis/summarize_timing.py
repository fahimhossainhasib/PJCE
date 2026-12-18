"""Summarize all completed timing groups without rerunning predictions."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import json
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd

folder = PROJECT / 'Outputs/timing'
raw = pd.read_csv(folder / 'raw_measurements.csv')
assert len(raw) == 216000
keys = ['dataset', 'seed', 'family', 'representation', 'arm', 'session', 'batch_size', 'model']
assert raw.groupby(keys).size().eq(100).all()
assert not raw.duplicated(keys + ['repetition']).any()
table = raw.groupby(keys).batch_ms.median().reset_index(name='median_ms')
assert len(table) == 2160
table.to_csv(folder / 'session_medians.csv', index=False)
seed_keys = [name for name in keys if name != 'session']
per_seed = table.groupby(seed_keys).median_ms.agg(['mean', 'std']).reset_index()
per_seed.to_csv(folder / 'per_seed.csv', index=False)
per_seed['reported_representation'] = np.where(per_seed.model == 'pjce', 'logits', per_seed.representation)
within_keys = ['dataset', 'seed', 'family', 'reported_representation', 'batch_size', 'model']
within = per_seed.groupby(within_keys)[['mean', 'std']].mean().reset_index()
within.groupby([name for name in within_keys if name != 'seed'])[['mean', 'std']].mean().to_csv(folder / 'means.csv')
old_medians = PROJECT / 'Outputs/timing_before_memory_fix/session_medians.csv'
preserved = len(pd.read_csv(old_medians)[['dataset','seed','family','representation','arm']].drop_duplicates()) if old_medians.exists() else 0
environments = json.loads((folder / 'worker_environments.json').read_text())
ordinary = sum(bool(record.get('transparent_hugepages_disabled', False)) for record in environments)
legacy = len(environments) - ordinary
protocol = {'device': 'cpu', 'threads': 1, 'sessions': 3, 'repetitions': 100, 'warmup': 10,
            'batch_sizes': [1,2,4,8,16,32,64,128], 'timed_calls': len(raw),
            'groups': 42, 'resumed_groups': len(environments), 'preserved_groups': preserved,
            'ordinary_page_groups': ordinary, 'legacy_allocator_groups': preserved + legacy,
            'allocator_policy': 'current workers disable huge-page allocation to avoid compaction stalls; legacy groups retained with their original allocation policy',
            'initial_resources': 'retained groups: CPUQuota100%, MemoryMax2300MiB, MemoryHigh1800MiB, swap512MiB, nice15' if preserved else None,
            'legacy_resumed_groups': legacy,
            'resumed_resources': 'isolated workers; CPUQuota100%, no MemoryHigh, no swap, nice15; early memory-pressure guard; initial legacy workers used MemoryMax1536MiB, ordinary-page workers use MemoryMax2048MiB',
            'memory_changes': 'compact box boundaries; uncached construction; disk-backed preparation; full-row column-block scaling; process isolation',
            'boundary': 'post-expert; loading, construction and preparation excluded; query TF-IDF included once per call',
            'new_measurements': True, 'purpose': 'fresh-environment verification; original thesis results retained separately'}
(folder / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
environments = json.loads((folder / 'worker_environments.json').read_text())
(folder / 'environment.json').write_text(json.dumps({'worker_software': environments[0], 'worker_records': 'worker_environments.json', 'host_records': 'Environment/verified_environment.json', 'resource_history': protocol['resumed_resources']}, indent=2) + '\n')
means = pd.read_csv(folder / 'means.csv')
labels = {'pjce': 'PJCE', 'metades': 'META-DES', 'fhdesM': 'FH-DES-M', 'fhdesC': 'FH-DES-C',
          'stacking': 'Neural stacking625', 'global625': 'Global correctness625'}
comparisons = []
for family, source in [('reference', PROJECT / 'Reference_Results/fhdes_selected_timing_20261209/means.csv'),
                       ('neural', PROJECT / 'Reference_Results/neural_timing_current_20261216/means.csv')]:
    previous = pd.read_csv(source)
    for _, row in means[means.family == family].iterrows():
        label = labels[row.model]
        if family == 'reference' and row.model != 'pjce':
            label += ': TF-IDF' if row.reported_representation == 'tfidf' else ': Mean pooling'
        old = previous[(previous.dataset == row.dataset) & (previous.batch_size == row.batch_size)
                       & (previous['method' if family == 'reference' else 'model'] == label)]
        if len(old) != 1:
            raise ValueError(f'Missing original timing: {row.dataset} {family} {label}')
        paper = float(old.iloc[0]['mean' if family == 'reference' else 'mean_ms'])
        comparisons.append({'dataset': row.dataset, 'family': family, 'method': label,
                            'batch_size': row.batch_size, 'paper_ms': paper, 'new_ms': row['mean'],
                            'new_over_paper': row['mean'] / paper})
pd.DataFrame(comparisons).to_csv(folder / 'comparison_with_thesis.csv', index=False)
from Evaluate.results import draw_figures, WORK
draw_figures(WORK)
print('Completed', len(raw), 'timed calls and regenerated figures.')
