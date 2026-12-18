"""Check the inference code using preserved paper inputs and trained checkpoints.

This is a replay check, separate from the fresh training and regenerated expert outputs.
"""
from pathlib import Path
import json
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import torch
from Train_PJCE.train import predict


def replay():
    torch.set_num_threads(1)
    results = []
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            folder = PROJECT / 'Reference_Results/Artifacts' / dataset / str(seed)
            with np.load(folder / 'inputs.npz') as archive:
                data = {name: archive[name] for name in archive.files}
            with np.load(folder / 'preprocessing.npz') as archive:
                mean, scale = archive['mean'], archive['scale']
            labels = {'pjce': 'PJCE', 'global625': 'Global correctness625', 'global623': 'Global correctness623', 'binary_pairs': 'Binary pairs'}
            for model_name in ['pjce', 'global625', 'global623', 'binary_pairs', 'stacking']:
                checkpoint = torch.load(folder / (model_name + '.pt'), map_location='cpu', weights_only=True)
                for partition in ['dev', 'test']:
                    new_scores = predict(checkpoint, data[partition + '_logits'], mean, scale, model_name)
                    if model_name == 'stacking':
                        with np.load(folder / 'stacking_predictions.npz') as expected:
                            old_labels = expected[partition + '_predictions']
                    else:
                        with np.load(folder / 'expected_predictions.npz') as expected:
                            old_labels = expected[labels[model_name] + '_' + partition + '_predictions']
                    changed = int(np.sum(new_scores.argmax(-1) != old_labels))
                    results.append({'dataset': dataset, 'seed': seed, 'model': model_name, 'partition': partition, 'changed_labels': changed})
                    assert changed == 0, results[-1]
    destination = PROJECT / 'Outputs/reports'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'paper_checkpoint_replay.json').write_text(json.dumps({'passed': True, 'checks': results}, indent=2) + '\n')
    print('PAPER_CHECKPOINT_REPLAY_PASSED', len(results), flush=True)


if __name__ == '__main__':
    replay()
