"""Resume timing in isolated workers, then check and summarize all saved work."""
from pathlib import Path
from datetime import datetime
import csv
import json
import os
import shutil
import subprocess
import time

PROJECT = Path(__file__).resolve().parents[1]
PYTHON = str(PROJECT / '.venv/bin/python')
KEY = ['dataset', 'seed', 'family', 'representation', 'arm']


def read_rows(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def write_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def status(phase, **details):
    path = PROJECT / 'progress.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    record.pop('error', None)
    if 'cause' in record:
        record['previous_interruption'] = record.pop('cause')
    record.update(phase=phase, status='running', updated_at=datetime.now().astimezone().isoformat(), **details)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)
    (PROJECT / 'verification_progress.json').write_text(json.dumps(record, indent=2) + '\n')
    print(phase, details, flush=True)


def pressure():
    fields = Path('/proc/pressure/memory').read_text().splitlines()[0].split()
    avg10 = float(next(v.split('=')[1] for v in fields if v.startswith('avg10=')))
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    user_pressure = Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/memory.pressure')
    user_avg10 = 0.0
    if user_pressure.exists():
        user_avg10 = float(next(v.split('=')[1] for v in user_pressure.read_text().splitlines()[0].split() if v.startswith('avg10=')))
    return avg10, available, user_avg10


def run_worker(dataset, seed, family, representation, arm, destination, completed):
    name = f'{dataset}_{seed}_{family}_{representation}_{arm}'
    log_path = PROJECT / 'Logs' / ('timing_' + name + '.log')
    unit = 'pjce-timing-' + str(int(time.time()))
    args = ['systemd-run', '--user', '--scope', '--unit', unit,
            '-p', 'CPUQuota=100%', '-p', 'MemoryMax=2048M', '-p', 'MemorySwapMax=0',
            'nice', '-n', '15', PYTHON, str(PROJECT / 'Computational_Analysis/time_models.py'),
            '--dataset', dataset, '--seed', str(seed), '--group', family, representation, arm,
            '--destination', str(destination)]
    with log_path.open('w') as log:
        process = subprocess.Popen(args, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                time.sleep(2)
                avg10, available, user_avg10 = pressure()
                lines = log_path.read_text().splitlines()
                latest = next((line for line in reversed(lines) if line.startswith('TIMING_')), 'starting worker')
                status('cpu_timing', timing_groups_completed=completed, timing_groups_total=42,
                       timing_latest=latest, benchmark_running=True, cpu_timing_complete=False,
                       system_memory_pressure_avg10=avg10, user_memory_pressure_avg10=user_avg10, system_available_MiB=round(available / 1024**2))
                if user_avg10 > 20 or (avg10 > 20 and available < 1024**3) or available < 450 * 1024**2:
                    subprocess.run(['systemctl', '--user', 'kill', '--signal=SIGKILL', unit + '.scope'], check=False)
                    process.wait()
                    raise RuntimeError('Memory guard stopped only the benchmark worker; completed groups remain saved.')
            if process.returncode != 0:
                raise RuntimeError(f'Timing worker failed ({process.returncode}); inspect {log_path}')
        finally:
            if process.poll() is None:
                subprocess.run(['systemctl', '--user', 'kill', '--signal=SIGKILL', unit + '.scope'], check=False)
                process.wait()


def main():
    output = PROJECT / 'Outputs'
    backup = output / 'timing_before_memory_fix'
    if not backup.exists():
        if (output / 'timing').exists():
            shutil.copytree(output / 'timing', backup)
        else:
            backup.mkdir(parents=True)
    (output / 'timing').mkdir(exist_ok=True)
    raw = read_rows(backup / 'raw_measurements.csv')
    medians = read_rows(backup / 'session_medians.csv')
    previous = {tuple(row[k] for k in KEY) for row in medians}
    assert len(previous) <= 42
    checks = [{**row, 'passed': True,
               'verification_source': 'completed pre-interruption group; batch assertions precede each saved median'}
              for row in medians]
    workers = output / 'timing_groups'
    workers.mkdir(exist_ok=True)
    completed = len(previous)
    environments = []
    for dataset in ['sentnob', 'BSC']:
        for seed in [1, 42, 2026]:
            groups = [('reference', rep, model) for rep in ['tfidf', 'meanpool'] for model in ['metades', 'fhdesM', 'fhdesC']]
            groups.append(('neural', 'logits', 'neural'))
            for family, representation, arm in groups:
                key = (dataset, str(seed), family, representation, arm)
                if key in previous:
                    continue
                name = '_'.join(key)
                destination = workers / name
                if not (destination / 'protocol.json').exists():
                    if destination.exists():
                        destination.rename(workers / (name + '_interrupted_' + str(int(time.time()))))
                    run_worker(dataset, seed, family, representation, arm, destination, completed)
                new_raw = read_rows(destination / 'raw_measurements.csv')
                new_medians = read_rows(destination / 'session_medians.csv')
                expected = 7200 if family == 'neural' else 4800
                assert len(new_raw) == expected
                assert len(new_medians) == expected // 100
                raw.extend(new_raw)
                medians.extend(new_medians)
                checks.extend(json.loads((destination / 'checks.json').read_text()))
                environments.append(json.loads((destination / 'environment.json').read_text()))
                for source in destination.glob('*_query_indices.npy'):
                    target = output / 'timing' / source.name
                    if target.exists():
                        assert target.read_bytes() == source.read_bytes()
                    else:
                        shutil.copy2(source, target)
                completed += 1
                write_rows(output / 'timing/raw_measurements.csv', raw)
                write_rows(output / 'timing/session_medians.csv', medians)
                (output / 'timing/checks.json').write_text(json.dumps(checks, indent=2) + '\n')
                status('cpu_timing', timing_groups_completed=completed, timing_groups_total=42)
    assert completed == 42 and len(raw) == 216000 and len(medians) == 2160
    (output / 'timing/worker_environments.json').write_text(json.dumps(environments, indent=2) + '\n')
    status('timing_summaries_and_final_checks', cpu_timing_complete=True, benchmark_running=False)
    for script in ['Computational_Analysis/summarize_timing.py', 'Evaluate/final_checks.py', 'Evaluate/write_verification_report.py']:
        with (PROJECT / 'Logs' / (Path(script).stem + '.log')).open('w') as log:
            subprocess.run([PYTHON, str(PROJECT / script)], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
    status('verification_complete', benchmark_running=False, cpu_timing_complete=True)
    for name in ['progress.json', 'verification_progress.json']:
        path = PROJECT / name
        record = json.loads(path.read_text()) if path.exists() else {}
        record['status'] = 'complete'
        path.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    os.chdir(PROJECT)
    try:
        main()
    except BaseException as error:
        status('verification_interrupted', benchmark_running=False, error=repr(error))
        for name in ['progress.json', 'verification_progress.json']:
            path = PROJECT / name
            record = json.loads(path.read_text()) if path.exists() else {}
            record['status'] = 'failed'
            path.write_text(json.dumps(record, indent=2) + '\n')
        raise
