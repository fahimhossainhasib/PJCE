"""Check the paper's 18 architecture candidates using development macro-F1 only."""
from pathlib import Path
import json
import sys
import os
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[variable] = "1"
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import pandas as pd
import torch
from Train_PJCE.train import train_neural_model, save_predictions, parameter_count
from pjce_thesis.metrics import classification


def search():
    torch.set_num_threads(1)
    work = PROJECT / 'Outputs'
    root = work / 'architecture_search'
    root.mkdir(exist_ok=True)
    rows = []
    for layers in [1, 2, 3]:
        for width in [50, 100, 150, 200, 250, 300]:
            for dataset in ['sentnob', 'BSC']:
                for seed in [1, 42, 2026]:
                    inputs = work / 'inputs' / dataset / str(seed) / 'inputs.npz'
                    if layers == 2 and width == 250:
                        destination = work / 'neural' / dataset / str(seed) / 'pjce'
                    else:
                        destination = root / f'{layers}x{width}' / dataset / str(seed)
                        if not (destination / 'model.pt').exists():
                            settings = json.loads((PROJECT / 'configs/final.json').read_text())
                            settings['models']['pjce'].update(
                                layers=layers, width=width,
                                parameters=parameter_count(width, 4, layers=layers, members=6)
                            )
                            config = root / f'config_{layers}x{width}.json'
                            config.write_text(json.dumps(settings, indent=2) + '\n')
                            train_neural_model(inputs, config, 'pjce', destination)
                    checkpoint = torch.load(destination / 'model.pt', map_location='cpu', weights_only=True)
                    if checkpoint.get('training_device', 'cpu') != 'cpu':
                        raise RuntimeError('Existing GPU architecture checkpoint: ' + str(destination) + '. Use a clean checkout for CPU selection.')
                    save_predictions(inputs, destination, 'pjce', 'dev', destination / 'dev.npz')
                    with np.load(destination / 'dev.npz') as result:
                        score = classification(result['labels'], result['predictions'])['macro_f1']
                    rows.append({'layers': layers, 'width': width, 'dataset': dataset,
                                 'seed': seed, 'development_macro_f1': score})
                    pd.DataFrame(rows).to_csv(root / 'development_per_seed.csv', index=False)
                    print('ARCHITECTURE', layers, width, dataset, seed, score, flush=True)
                    torch.cuda.empty_cache()
    scores = pd.DataFrame(rows)
    assert len(scores) == 108
    by_dataset = scores.groupby(['layers', 'width', 'dataset']).development_macro_f1.mean().reset_index()
    combined = by_dataset.groupby(['layers', 'width']).development_macro_f1.mean().reset_index()
    combined = combined.sort_values(['development_macro_f1', 'layers', 'width'], ascending=[False, True, True])
    by_dataset.to_csv(root / 'development_means_by_dataset.csv', index=False)
    combined.to_csv(root / 'selection_scores.csv', index=False)
    chosen = combined.iloc[0].to_dict()
    chosen['matches_published_architecture'] = bool(chosen['layers'] == 2 and chosen['width'] == 250)
    chosen['selection_partition'] = 'official development; no test scores used'
    chosen['training_device'] = 'cpu'
    chosen['complete'] = True
    (root / 'selection.json').write_text(json.dumps(chosen, indent=2) + '\n')
    print('ARCHITECTURE_SELECTION', chosen, flush=True)


if __name__ == '__main__':
    search()
