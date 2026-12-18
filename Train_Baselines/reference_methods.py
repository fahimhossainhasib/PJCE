"""Fit reference-method baselines using newly regenerated expert outputs.

All grids use internal validation. Official development/test metrics do not select FH-DES settings.
"""
from pathlib import Path
import json
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
from pjce_thesis.baselines.reference import run
from Train_Baselines.train import select_fhdes_parameters

WORK = PROJECT / 'Outputs'


def fit_meta(dataset, seed, representation):
    data = WORK / 'inputs' / dataset / str(seed) / 'inputs.npz'
    destination = WORK / 'reference/metades' / dataset / str(seed) / representation
    if not (destination / 'predictions.npz').exists():
        run(data, 'metades', representation, dataset, seed, destination,
            WORK / 'reference_cache', PROJECT / 'third_party')


def fit_fh_grid(dataset, seed, representation, variant, theta):
    data = WORK / 'inputs' / dataset / str(seed) / 'inputs.npz'
    destination = WORK / 'reference/grid' / f'{dataset}_{representation}_{variant}_{seed}_{theta}'
    completion = destination / 'tuning' / dataset / representation / variant / str(seed) / str(theta) / 'complete.json'
    if not completion.exists():
        run(data, 'fhdes', representation, dataset, seed, destination,
            WORK / 'reference_cache', PROJECT / 'third_party', variant, theta, mode='tuning')


def select_and_evaluate():
    selection = WORK / 'reference/selection.json'
    if not selection.exists():
        select_fhdes_parameters(WORK / 'reference/grid', selection)
    for setting in json.loads(selection.read_text()):
        for seed in [1, 42, 2026]:
            dataset = setting['dataset']
            representation = setting['representation']
            variant = setting['variant']
            theta = setting['theta']
            destination = WORK / 'reference/fhdes' / dataset / str(seed) / representation / variant
            completion = destination / 'evaluation' / dataset / representation / variant / str(seed) / str(theta) / 'complete.json'
            if not completion.exists():
                run(WORK / 'inputs' / dataset / str(seed) / 'inputs.npz',
                    'fhdes', representation, dataset, seed, destination,
                    WORK / 'reference_cache', PROJECT / 'third_party',
                    variant, theta, setting['mu'])


if __name__ == '__main__':
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for representation in ['tfidf', 'meanpool']:
                fit_meta(dataset, seed, representation)
                for variant in ['M', 'C']:
                    for theta in [0.10, 0.25, 0.50, 0.75, 1.00]:
                        fit_fh_grid(dataset, seed, representation, variant, theta)
    select_and_evaluate()
