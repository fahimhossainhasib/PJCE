"""Compare fresh CPU fits with the preserved thesis models and predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]

def main():
    rows = []
    for dataset in ['sentnob', 'BSC']:
        for seed in [1,42,2026]:
            reference = ROOT / 'Reference_Results/Artifacts' / dataset / str(seed)
            for model in ['pjce','stacking']:
                current = ROOT / 'Outputs/cpu_retraining' / dataset / str(seed) / model
                old = torch.load(reference / (model+'.pt'), map_location='cpu', weights_only=True)
                new = torch.load(current / 'model.pt', map_location='cpu', weights_only=True)
                assert new['training_device']=='cpu'
                equal = all(torch.equal(a[k],b[k]) for a,b in zip(old['states'],new['states']) for k in a)
                for partition in ['dev','test']:
                    with np.load(current / (partition+'.npz')) as z:
                        predicted=z['predictions']
                    path = reference / ('expected_predictions.npz' if model=='pjce' else 'stacking_predictions.npz')
                    key = ('PJCE_' if model=='pjce' else '')+partition+'_predictions'
                    with np.load(path) as z:
                        changed=int(np.count_nonzero(predicted!=z[key]))
                    rows.append(dict(dataset=dataset,seed=seed,model=model,partition=partition,changed_labels=changed,weights_bitwise_equal=equal))
    out=ROOT/'Outputs/cpu_retraining'
    pd.DataFrame(rows).to_csv(out/'prediction_and_weight_checks.csv',index=False)
    summary=dict(completed_models=12,prediction_checks=24,changed_labels=sum(r['changed_labels'] for r in rows),all_weights_bitwise_equal=all(r['weights_bitwise_equal'] for r in rows),training_device='cpu',threads=1)
    (out/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    print(pd.read_csv(out/'comparison.csv').to_string(index=False))

if __name__=='__main__':
    main()
