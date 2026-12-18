"""Retrain thesis PJCE and stacking on CPU and compare all six cases."""
from pathlib import Path
import sys, os, json, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from Train_PJCE.train import train_neural_model, save_predictions
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = ROOT / 'Outputs/cpu_retraining'
    output.mkdir(exist_ok=True)
    paper = pd.read_csv(ROOT / 'Outputs/reports/comparison_with_thesis_means.csv')
    rows = []
    started = time.time()
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            inputs = ROOT / 'Outputs/inputs' / dataset / str(seed) / 'inputs.npz'
            for kind in ['pjce', 'stacking']:
                destination = output / dataset / str(seed) / kind
                print('START', dataset, seed, kind, flush=True)
                if not (destination / 'model.pt').exists():
                    train_neural_model(inputs, ROOT / 'configs/final.json', kind, destination, device='cpu')
                for partition in ['dev', 'test']:
                    save_predictions(inputs, destination, kind, partition, destination / (partition + '.npz'))
                with np.load(destination / 'test.npz') as prediction:
                    score = 100 * f1_score(prediction['labels'], prediction['predictions'], average='macro')
                rows.append(dict(dataset=dataset, seed=seed, model=kind, macro_f1=score))
                pd.DataFrame(rows).to_csv(output / 'per_seed.csv', index=False)
                (output / 'progress.json').write_text(json.dumps(dict(completed=len(rows), total=12, latest=rows[-1], elapsed_seconds=time.time()-started), indent=2))
                print('RESULT', rows[-1], flush=True)
    means = pd.DataFrame(rows).groupby(['dataset','model']).macro_f1.agg(['mean','std']).reset_index()
    reference = paper[paper.metric.eq('macro_f1')][['dataset','model','paper_score_percent','new_score_percent']]
    means = means.merge(reference, on=['dataset','model'])
    means['cpu_minus_thesis_pp'] = means['mean']-means['paper_score_percent']
    means.to_csv(output / 'comparison.csv', index=False)
    print(means.to_string(index=False), flush=True)
    print('COMPLETE', time.time()-started, flush=True)

if __name__ == '__main__':
    main()
