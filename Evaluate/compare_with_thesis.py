"""Compare newly calculated scores with the preserved thesis predictions."""
from pathlib import Path
import json
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
import torch
from pjce_thesis.metrics import classification


def compare():
    reports = PROJECT / 'Outputs/reports'
    new = pd.read_csv(reports / 'classification_per_seed.csv')
    rows = []
    prediction_changes = []
    selected = json.loads((PROJECT / "Outputs/reference/selection.json").read_text())
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            folder = PROJECT / 'Reference_Results/Artifacts' / dataset / str(seed)
            with np.load(folder / 'inputs.npz') as archive:
                labels = archive['test_labels']
            with np.load(folder / 'expected_predictions.npz') as archive:
                expected = {name: archive[name] for name in archive.files}
            lookup = {
                'pjce': 'PJCE', 'pjce_unmasked': 'Unmasked PJCE',
                'global625': 'Global correctness625', 'global623': 'Global correctness623',
                'binary_pairs': 'Binary pairs', 'static': 'Static macro-F1 weighting',
                'uniform': 'Uniform soft fusion', 'metades_tfidf': 'META-DES: TF-IDF',
                'metades_meanpool': 'META-DES: Mean pooling',
                'fhdes_M_tfidf': 'FH-DES-M: TF-IDF', 'fhdes_C_tfidf': 'FH-DES-C: TF-IDF',
                'fhdes_M_meanpool': 'FH-DES-M: Mean pooling', 'fhdes_C_meanpool': 'FH-DES-C: Mean pooling',
            }
            predictions = {name: expected[prefix + '_test_predictions'] for name, prefix in lookup.items()}
            with np.load(folder / 'stacking_predictions.npz') as archive:
                predictions['stacking'] = archive['test_predictions']
            for name in ['chade', 'echade']:
                with np.load(folder / (name + '_predictions.npz')) as archive:
                    predictions[name] = archive['test_predictions']
            with np.load(folder / 'pa_pp_predictions.npz') as archive:
                for name in ['pa', 'pp']:
                    predictions[name] = archive[name.upper() + '_test_predictions']
            for model, old_predictions in predictions.items():
                if model in ['pjce', 'stacking', 'global625', 'global623', 'binary_pairs', 'pjce_unmasked']:
                    kind = 'pjce' if model == 'pjce_unmasked' else model
                    filename = 'unmasked_test.npz' if model == 'pjce_unmasked' else 'test.npz'
                    new_path = PROJECT / 'Outputs/neural' / dataset / str(seed) / kind / filename
                    new_key = 'predictions'
                elif model.startswith('metades_'):
                    new_path = PROJECT / 'Outputs/reference/metades' / dataset / str(seed) / model[8:] / 'predictions.npz'
                    new_key = 'test_predictions'
                elif model.startswith('fhdes_'):
                    _, variant, representation = model.split('_')
                    theta = next(setting['theta'] for setting in selected if setting['dataset'] == dataset and setting['variant'] == variant and setting['representation'] == representation)
                    new_path = PROJECT / 'Outputs/reference/fhdes' / dataset / str(seed) / representation / variant / 'evaluation' / dataset / representation / variant / str(seed) / str(theta) / 'predictions.npz'
                    new_key = 'test_predictions'
                else:
                    new_path = PROJECT / 'Outputs/baselines' / dataset / str(seed) / (model + '.npz')
                    new_key = 'test_predictions'
                with np.load(new_path) as saved:
                    new_predictions = saved[new_key]
                prediction_changes.append({'dataset': dataset, 'seed': seed, 'model': model, 'changed_labels': int(np.sum(new_predictions != old_predictions)), 'test_rows': len(labels)})
                verified_metrics = classification(labels, new_predictions)
                old_metrics = classification(labels, old_predictions)
                result = new[(new.dataset == dataset) & (new.seed == seed) & (new.model == model)]
                if len(result) != 1:
                    raise ValueError('Missing or duplicate new result: ' + str((dataset, seed, model)))
                for metric, old_value in old_metrics.items():
                    new_value = float(result.iloc[0][metric])
                    assert abs(new_value - verified_metrics[metric]) < 1e-12
                    rows.append({'dataset': dataset, 'seed': seed, 'model': model,
                                 'metric': metric, 'paper_score_percent': 100 * old_value,
                                 'new_score_percent': 100 * new_value,
                                 'difference_percentage_points': 100 * (new_value - old_value)})
    pd.DataFrame(prediction_changes).to_csv(reports / 'changed_predictions_vs_thesis.csv', index=False)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(reports / 'comparison_with_thesis_per_seed.csv', index=False)
    means = comparison.groupby(['dataset', 'model', 'metric'])[
        ['paper_score_percent', 'new_score_percent', 'difference_percentage_points']
    ].mean().reset_index()
    means.to_csv(reports / 'comparison_with_thesis_means.csv', index=False)
    principal = means[(means.metric == 'macro_f1') & means.model.isin(['pjce', 'stacking', 'metades_tfidf'])]
    print(principal.to_string(index=False))
    devices = sorted({torch.load(path, map_location='cpu', weights_only=True).get('training_device', 'cpu') for path in (PROJECT / 'Outputs/neural').glob('*/*/*/model.pt')})
    (reports / 'comparison_notes.txt').write_text(
        'The expert archives are unchanged. Export settings follow the original dataset-specific protocol.\n'
        f"Reliability networks in this run were trained on {', '.join(devices)}. The original thesis used CPU training; CPU and CUDA training can differ.\n"
        'The separate paper_checkpoint_replay.json tests inference using preserved weights and inputs.\n'
        'All numeric discrepancies are retained, not overwritten or selected away.\n'
    )


if __name__ == '__main__':
    compare()
