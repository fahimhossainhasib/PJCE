"""Keep progress.json current while the CPU timing process runs."""
from pathlib import Path
from datetime import datetime
import json
import os
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
pid = int(sys.argv[1])
while True:
    log = (PROJECT / 'Logs/cpu_timing.log').read_text()
    lines = log.splitlines()
    latest = next((line for line in reversed(lines) if line.startswith('TIMING_')), '')
    completed = sum(line.startswith('TIMING_ARM_COMPLETE') for line in lines)
    try:
        os.kill(pid, 0)
        running = True
    except ProcessLookupError:
        running = False
    path = PROJECT / 'progress.json'
    value = json.loads(path.read_text())
    value.update(timing_groups_completed=completed, timing_groups_total=42,
                 timing_latest=latest, updated_at=datetime.now().astimezone().isoformat())
    if not running:
        passed = (PROJECT / 'Outputs/timing/protocol.json').exists() and completed == 42
        value.update(phase='timing_complete_final_checks_pending' if passed else 'cpu_timing_failed',
                     status='running' if passed else 'failed', cpu_timing_complete=passed)
    path.write_text(json.dumps(value, indent=2) + '\n')
    if not running:
        break
    time.sleep(10)
