"""Run the verification stages from saved experts, in the order shown below.

Run with: .venv/bin/python run.py
CPU timing is a separate task: .venv/bin/python Computational_Analysis/complete_timing.py
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ["MPLCONFIGDIR"] = str(PROJECT / "Environment/matplotlib")
os.environ["TORCH_HOME"] = str(PROJECT / "Environment/torch")
os.environ["NUMBA_CACHE_DIR"] = str(PROJECT / "Environment/numba_cache")
os.environ["XDG_CACHE_HOME"] = str(PROJECT / "Environment/cache")

os.environ['HF_HOME'] = str(PROJECT / 'Environment/huggingface')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import torch
from Export_Experts.export import export_one, write_json
from pjce_thesis.experts.assemble import assemble
from Train_PJCE.train import train_neural_model, save_predictions
from Train_Baselines.train import evaluate
from Train_Baselines.reference_methods import fit_meta, fit_fh_grid, select_and_evaluate
from Evaluate.replay_reference import replay
from Evaluate.compare_with_thesis import compare
from Evaluate.results import calculate_scores_and_tests, calculate_impossible_outcomes, draw_figures

WORK = PROJECT / 'Outputs'
STARTED = time.monotonic()


def progress(phase, **details):
    value = {
        'phase': phase, 'status': 'running',
        'updated_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
        'elapsed_seconds': time.monotonic() - STARTED,
        'free_GiB': shutil.disk_usage(PROJECT).free / 2**30,
        **details,
    }
    write_json(PROJECT / 'progress.json', value)
    print('PROGRESS', json.dumps(value), flush=True)


def logged(name, function, *arguments):
    with (PROJECT / 'Logs' / (name + '.log')).open('a', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            return function(*arguments)


def train_model(dataset, seed, name):
    torch.set_num_threads(1)
    data = WORK / 'inputs' / dataset / str(seed) / 'inputs.npz'
    folder = WORK / 'neural' / dataset / str(seed) / name
    if (folder / 'model.pt').exists():
        checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
        if checkpoint.get('training_device', 'cpu') != 'cpu':
            raise RuntimeError('Existing GPU checkpoint: ' + str(folder) + '. Use a clean checkout/output folder for CPU reproduction; existing results are preserved.')
    if not (folder / 'model.pt').exists():
        train_neural_model(data, PROJECT / 'configs/final.json', name, folder)
    for partition in ['dev', 'test']:
        save_predictions(data, folder, name, partition, folder / (partition + '.npz'))
    if name == 'pjce':
        save_predictions(data, folder, name, 'test', folder / 'unmasked_test.npz', masked=False)
    torch.cuda.empty_cache()


def prepare_inputs(reference_inputs=False):
    """Copy supplied small input bundles or require previously assembled exports."""
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            destination = WORK / 'inputs' / dataset / str(seed) / 'inputs.npz'
            if reference_inputs and not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PROJECT / 'Reference_Results/Artifacts' / dataset / str(seed) / 'inputs.npz', destination)
            if not destination.exists():
                raise FileNotFoundError(str(destination) + ': run --stage export on a CUDA machine, or use --stage neural --reference-inputs for the supplied logit-only reproduction.')


def export_experts():
    if not torch.cuda.is_available():
        raise RuntimeError('Expert export requires CUDA. Ensemble fitting defaults to CPU and is a separate stage.')
    count = 0
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for expert in ['banglabert', 'indicbertv2', 'xlmr', 'mbert']:
                for fold in [0, 1, 2]:
                    progress('expert_export', dataset=dataset, seed=seed, expert=expert,
                             fold=fold, experts_completed=count, experts_total=72)
                    logged(f'export_{dataset}_{seed}_{expert}_{fold}', export_one, dataset, seed, expert, fold)
                    count += 1
            logged(f'assemble_{dataset}_{seed}', assemble, PROJECT, WORK, dataset, seed)
    progress('expert_export_complete', experts_completed=72)


def main():
    parser = argparse.ArgumentParser(description='CPU ensemble reproduction; GPU expert tasks are explicit.')
    parser.add_argument('--stage', choices=['ensemble', 'neural', 'export', 'all'], default='ensemble')
    parser.add_argument('--reference-inputs', action='store_true', help='Use supplied frozen logits for the CPU-only neural stage.')
    parser.add_argument('--resume-selection', action='store_true')
    parser.add_argument('--check-inputs', action='store_true', help='Validate stage inputs without fitting models.')
    args = parser.parse_args()
    for folder in ['Outputs', 'Logs', 'Temporary']:
        (PROJECT / folder).mkdir(exist_ok=True)
    if args.reference_inputs and args.stage != 'neural':
        parser.error('--reference-inputs is for --stage neural; reference baselines also require exported mean vectors.')
    if args.resume_selection:
        finish_classification()
        return
    if args.stage in ['export', 'all'] and args.check_inputs:
        from Export_Experts.export import SOURCE
        required = [SOURCE / str(seed) / dataset / expert / f'{expert}_seed{seed}_fold{fold}_{suffix}.zip'
                    for dataset in ['sentnob','BSC'] for seed in [1,42,2026]
                    for expert in ['banglabert','indicbertv2','xlmr','mbert'] for fold in [0,1,2]
                    for suffix in ['model','predictions']]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError('Missing archives under PJCE_EXPERT_ROOT: ' + missing[0])
        print('Archive inputs verified:', len(required))
        return
    if args.stage in ['export', 'all']:
        export_experts()
        if args.stage == 'export':
            return
    prepare_inputs(args.reference_inputs)
    # Check all saved model devices before writing any training outputs.
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for name in ['pjce', 'stacking', 'global625', 'binary_pairs', 'global623']:
                path = WORK / 'neural' / dataset / str(seed) / name / 'model.pt'
                if path.exists() and torch.load(path, map_location='cpu', weights_only=True).get('training_device', 'cpu') != 'cpu':
                    raise RuntimeError('Existing GPU checkpoint: ' + str(path) + '. Use a clean checkout for CPU reproduction; existing outputs are preserved.')
    if args.stage != 'neural' and not (WORK / 'reference_cache').is_dir():
        raise FileNotFoundError('Reference features are missing. Run --stage export first; use --stage neural --reference-inputs for CPU-only logit experiments.')
    if args.check_inputs:
        from Train_PJCE.train import load_bundle
        for dataset in ['sentnob','BSC']:
            for seed in [1,42,2026]:
                load_bundle(WORK / 'inputs' / dataset / str(seed) / 'inputs.npz')
        print('Six input bundles verified; ensemble training device: cpu.')
        return
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for name in ['pjce', 'stacking', 'global625', 'binary_pairs', 'global623']:
                progress('cpu_neural_training', dataset=dataset, seed=seed, model=name)
                logged(f'train_{dataset}_{seed}_{name}', train_model, dataset, seed, name)
            if args.stage == 'neural':
                continue
            for name in ['uniform', 'static', 'pa', 'pp', 'chade', 'echade']:
                destination = WORK / 'baselines' / dataset / str(seed) / (name + '.npz')
                if not destination.exists():
                    progress('baseline_training', dataset=dataset, seed=seed, model=name)
                    logged(f'baseline_{dataset}_{seed}_{name}', evaluate,
                           WORK / 'inputs' / dataset / str(seed) / 'inputs.npz', name, destination)
    if args.stage == 'neural':
        from Evaluate.compare_neural import compare_neural
        compare_neural(PROJECT, WORK)
        progress('cpu_neural_complete', neural_checkpoints=30, status='complete')
        return
    grid_completed = 0
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            for representation in ['tfidf', 'meanpool']:
                progress('metades_training', dataset=dataset, seed=seed, representation=representation, experts_completed=72)
                logged(f'metades_{dataset}_{seed}_{representation}', fit_meta, dataset, seed, representation)
                for variant in ['M', 'C']:
                    for theta in [0.10, 0.25, 0.50, 0.75, 1.00]:
                        progress('fhdes_grid', dataset=dataset, seed=seed, representation=representation,
                                 variant=variant, theta=theta, grid_completed=grid_completed, grid_total=120,
                                 experts_completed=72)
                        logged(f'fhdes_grid_{dataset}_{seed}_{representation}_{variant}_{theta}',
                               fit_fh_grid, dataset, seed, representation, variant, theta)
                        grid_completed += 1
    finish_classification()


def finish_classification():
    progress('fhdes_selection_and_evaluation', grid_completed=120, experts_completed=72)
    logged('fhdes_selection_and_evaluation', select_and_evaluate)
    progress('evaluation_statistics', experts_completed=72)
    logged('evaluation_statistics', calculate_scores_and_tests, WORK)
    logged('impossible_outcomes', calculate_impossible_outcomes, WORK)
    logged('figures', draw_figures, WORK)
    logged('comparison_with_thesis', compare)
    progress('cpu_classification_complete_timing_pending', experts_completed=72,
             grid_completed=120, classification_complete=True, cpu_timing_complete=False)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        existing = json.loads((PROJECT / 'progress.json').read_text()) if (PROJECT / 'progress.json').exists() else {}
        existing.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        write_json(PROJECT / 'progress.json', existing)
        raise
