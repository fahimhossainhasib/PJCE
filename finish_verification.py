"""Finish verification after run.py has completed successfully."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parent
PYTHON = str(PROJECT / '.venv/bin/python')
os.chdir(PROJECT)


def status(phase, state='running', **details):
    record = {'phase': phase, 'status': state, **details}
    (PROJECT / 'verification_progress.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


def execute(name, arguments):
    status(name)
    with (PROJECT / 'Logs' / (name + '.log')).open('w') as log:
        subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    if not (PROJECT / 'Outputs/reports/classification_per_seed.csv').exists():
        raise RuntimeError('Complete run.py before finish_verification.py.')
    if not (PROJECT / 'Outputs/architecture_search/selection.json').exists():
        execute('architecture_search', [PYTHON, 'Select_Architecture/search.py'])
    if not (PROJECT / 'Outputs/reports/ablation_per_seed_tests.csv').exists():
        execute('ablation_per_seed_tests', [PYTHON, 'Evaluate/ablation_tests.py'])
    execute('comparison_final', [PYTHON, 'Evaluate/compare_with_thesis.py'])
    execute('cpu_timing', [PYTHON, 'Computational_Analysis/complete_timing.py'])
    status('verification_complete', 'complete', transformer_fine_tuning_verified=False)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('verification_failed', 'failed', error=repr(error))
        raise
