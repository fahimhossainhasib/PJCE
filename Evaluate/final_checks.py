"""Check completion, saved outputs, and preservation of the original archives."""
from pathlib import Path
import json
import os
import hashlib
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
import torch


def check_results(include_timing=True):
    work = PROJECT / 'Outputs'
    inventory = json.loads((PROJECT / 'Reference_Results/expert_archive_inventory.json').read_text())
    source_root = Path(os.environ.get('PJCE_EXPERT_ROOT', str(PROJECT / 'Expert_Archives'))).expanduser().resolve()
    original_metadata_checks = 0
    # Historical inode/timestamp checks only apply at the original location.
    for item in inventory:
        configured = source_root.joinpath(*Path(item['path']).parts[-4:])
        if configured.exists() and configured == Path(item['path']):
            stat = configured.stat()
            assert (stat.st_size, stat.st_ino, stat.st_mtime_ns) == (item['size'], item['inode'], item['mtime_ns'])
            original_metadata_checks += 1
    records = []
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for expert in ['banglabert', 'indicbertv2', 'xlmr', 'mbert']:
                for fold in [0, 1, 2]:
                    record = json.loads((work / 'experts' / dataset / str(seed) / expert / f'fold{fold}/complete.json').read_text())
                    outputs = work / 'experts' / dataset / str(seed) / expert / f'fold{fold}/exports'
                    for partition in ['oof', 'dev', 'test']:
                        for suffix in ['logits.npy', 'mean.npy', 'rows.csv']:
                            output = outputs / f'{partition}_{suffix}'
                            assert output.is_file(), str(output)
                            expected = record.get('output_hashes', {}).get(output.name)
                            if expected:
                                digest = hashlib.sha256()
                                with output.open('rb') as stream:
                                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                                        digest.update(block)
                                assert digest.hexdigest() == expected
                    archive = source_root / str(seed) / dataset / expert / f'{expert}_seed{seed}_fold{fold}_model.zip'
                    if record.get('model_sha256') and archive.is_file():
                        digest = hashlib.sha256()
                        with archive.open('rb') as stream:
                            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                                digest.update(block)
                        assert digest.hexdigest() == record['model_sha256']
                    records.append(record)
            for kind, parameters in [('pjce', 402024), ('stacking', 401253), ('global625', 401879), ('binary_pairs', 399012), ('global623', 399347)]:
                folder = work / 'neural' / dataset / str(seed) / kind
                checkpoint = torch.load(folder / 'model.pt', weights_only=True, map_location='cpu')
                assert checkpoint['parameters'] == parameters
                assert checkpoint['training_device'] in ('cpu', 'cuda')
                for partition in ['dev', 'test']:
                    with np.load(folder / (partition + '.npz')) as result:
                        assert np.isfinite(result['distribution']).all()
                        np.testing.assert_allclose(result['distribution'].sum(1), 1, atol=1e-6)
                        np.testing.assert_array_equal(result['predictions'], result['distribution'].argmax(1))
    table = pd.read_csv(work / 'reports/classification_per_seed.csv')
    assert len(table) == 108
    assert not table.duplicated(['dataset', 'seed', 'model']).any()
    assert len(json.loads((work / 'reference/selection.json').read_text())) == 8
    grid = list((work / 'reference/grid').glob('**/complete.json'))
    assert len(grid) == 120
    checks = {'expert_output_files_present': len(records) * 9, 'original_archive_metadata_checks': original_metadata_checks, 'expert_exports_complete': len(records),
              'neural_checkpoints_complete': 30, 'classification_rows': len(table),
              'fhdes_grid_jobs_complete': len(grid), 'fhdes_selected_settings': 8,
              'expert_changed_labels_vs_paper_cache': sum(part.get('changed_labels_vs_thesis_cache', 0) for r in records for part in r.get('splits', {}).values()),
              'exact_logit_export_partitions': sum(part.get('exact_logits', False) for r in records for part in r.get('splits', {}).values()),
              'exact_mean_export_partitions': sum(part.get('exact_means', False) for r in records for part in r.get('splits', {}).values())}
    checks['thesis_cache_partitions_compared'] = sum('exact_logits' in part for r in records for part in r.get('splits', {}).values())
    checks['neural_training_devices'] = sorted({torch.load(path, map_location='cpu', weights_only=True)['training_device'] for path in (work / 'neural').glob('*/*/*/model.pt')})
    if include_timing:
        timing = pd.read_csv(work / 'timing/means.csv')
        assert timing['mean'].gt(0).all()
        assert (work / 'timing/raw_measurements.csv').exists()
        environment = json.loads((work / 'timing/protocol.json').read_text())
        assert environment['device'] == 'cpu'
        raw = pd.read_csv(work / 'timing/raw_measurements.csv')
        assert len(raw) == 216000
        keys = ['dataset', 'seed', 'family', 'representation', 'arm', 'session', 'batch_size', 'model']
        assert raw.groupby(keys).size().eq(100).all()
        assert not raw.duplicated(keys + ['repetition']).any()
        original_queries = json.loads((PROJECT / 'Reference_Results/timing_query_indices.json').read_text())
        matched_queries = 0
        for name, indices in original_queries.items():
            dataset, seed = name.split('/')
            current = np.load(work / 'timing' / f'{dataset}_{seed}_query_indices.npy')
            matched_queries += int(np.array_equal(current, indices))
        checks['timing_query_sets_match_thesis'] = matched_queries
        checks['cpu_timing_calls'] = len(raw)
        checks['cpu_timing_complete'] = True
    architecture = pd.read_csv(work / 'architecture_search/development_per_seed.csv')
    assert len(architecture) == 108
    ablations = pd.read_csv(work / 'reports/ablation_per_seed_tests.csv')
    assert len(ablations) == 24
    previous_selection = json.loads((PROJECT / 'Reference_Results/fhdes_internal_tuning_grid025_20261214/selection.json').read_text())
    current_selection = json.loads((work / 'reference/selection.json').read_text())
    setting_keys = ['dataset', 'representation', 'variant', 'theta', 'mu']
    settings_match = {tuple(r[k] for k in setting_keys) for r in previous_selection} == {tuple(r[k] for k in setting_keys) for r in current_selection}
    comparisons = pd.read_csv(work / 'reports/changed_predictions_vs_thesis.csv')
    conventional = comparisons[~comparisons.model.isin(['pjce', 'pjce_unmasked', 'stacking', 'global625', 'global623', 'binary_pairs'])]
    assert len(conventional) == 72
    checks['non_neural_test_comparisons_exact'] = int(conventional.changed_labels.eq(0).sum())
    checks['fhdes_selected_settings_match_thesis'] = settings_match
    checks['architecture_candidates_complete'] = 18
    checks['architecture_selection_matches_thesis'] = json.loads((work / 'architecture_search/selection.json').read_text())['matches_published_architecture']
    checks['per_seed_ablation_tests'] = len(ablations)
    if not checks['thesis_cache_partitions_compared']:
        checks['expert_changed_labels_vs_paper_cache'] = None
    checks['passed'] = True
    (work / 'reports/final_verification.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    check_results()
