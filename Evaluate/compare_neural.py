"""Report CPU neural results against the bundled thesis predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def compare_neural(project, work):
    rows = []
    mapping = {'pjce':'PJCE','global625':'Global correctness625',
               'binary_pairs':'Binary pairs','global623':'Global correctness623'}
    for dataset in ['sentnob','BSC']:
        for seed in [1,42,2026]:
            reference = project/'Reference_Results/Artifacts'/dataset/str(seed)
            for model in ['pjce','stacking','global625','binary_pairs','global623']:
                for partition in ['dev','test']:
                    with np.load(work/'neural'/dataset/str(seed)/model/(partition+'.npz')) as z:
                        predicted, gold = z['predictions'], z['labels']
                    filename = 'stacking_predictions.npz' if model=='stacking' else 'expected_predictions.npz'
                    key = ('' if model=='stacking' else mapping[model]+'_')+partition+'_predictions'
                    with np.load(reference/filename) as z:
                        original = z[key]
                    rows.append(dict(dataset=dataset,seed=seed,model=model,partition=partition,
                        macro_f1_percent=100*f1_score(gold,predicted,average='macro'),
                        thesis_macro_f1_percent=100*f1_score(gold,original,average='macro'),
                        changed_labels=int(np.count_nonzero(predicted!=original))))
    out = work/'reports'
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/'cpu_neural_comparison.csv',index=False)
    means = table[table.partition.eq('test')].groupby(['dataset','model']).agg(
        macro_f1_percent=('macro_f1_percent','mean'),sd=('macro_f1_percent','std'),
        thesis_macro_f1_percent=('thesis_macro_f1_percent','mean'),changed_labels=('changed_labels','sum')).reset_index()
    means.to_csv(out/'cpu_neural_means.csv',index=False)
    print(means.to_string(index=False),flush=True)
