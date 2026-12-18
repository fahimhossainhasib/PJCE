"""Summarize saved verification records without changing experiment outputs."""
from pathlib import Path
import csv
import json

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'Outputs'


def write_report():
    checks = json.loads((OUTPUT / 'reports/final_verification.json').read_text())
    architecture = json.loads((OUTPUT / 'architecture_search/selection.json').read_text())
    comparison = list(csv.DictReader((OUTPUT / 'reports/comparison_with_thesis_means.csv').open()))
    tests = list(csv.DictReader((OUTPUT / 'reports/paired_tests.csv').open()))
    lines = [
        '# Downstream verification', '',
        'The downstream checks use the expert outputs assembled for this run. '
        'Their origin is recorded in Outputs/data_source.json when supplied by the data preparation or fine-tuning task.', '',
        '## Checks', '',
    ]
    for name, value in checks.items():
        lines.append(f'- {name}: {value}')
    lines += ['', '## Retraining compared with the thesis', '',
        'The thesis artifacts are preserved in Reference_Results. Fresh reliability '
        f"networks use {', '.join(checks.get('neural_training_devices', ['recorded device']))}; the thesis networks were trained on CPU. Different "
        'dropout streams and numerical kernels can produce different fitted models. '
        'The observed differences below are retained.', '',
        '| Dataset | Model | Thesis macro-F1 (%) | New macro-F1 (%) | Difference (pp) |',
        '|---|---|---:|---:|---:|']
    for row in comparison:
        if row['metric'] == 'macro_f1':
            lines.append(f"| {row['dataset']} | {row['model']} | {float(row['paper_score_percent']):.4f} | {float(row['new_score_percent']):.4f} | {float(row['difference_percentage_points']):+.4f} |")
    lines += ['', '## Architecture selection', '',
        f"The fresh development-only {architecture.get('training_device', 'recorded-device')} search selects {int(architecture['layers'])} hidden layers "
        f"of {int(architecture['width'])} units. The thesis selected 2 x 250. "
        'The downstream runs retain the thesis architecture; no model is silently replaced.',
        'All 108 candidate/dataset/seed scores and comparisons with the original search '
        'are in Outputs/architecture_search.', '',
        '## Principal paired comparisons', '',
        '| Dataset | First | Second | Difference (pp) | 95% CI (pp) | p |',
        '|---|---|---|---:|---|---:|']
    for row in tests:
        if row['comparison'] == 'principal':
            lines.append(f"| {row['dataset']} | {row['first']} | {row['second']} | {float(row['difference_pp']):+.4f} | [{float(row['ci95_low_pp']):.4f}, {float(row['ci95_high_pp']):.4f}] | {float(row['p']):.4f} |")
    timing_rows = list(csv.DictReader((OUTPUT / 'timing/comparison_with_thesis.csv').open()))
    timing_protocol = json.loads((OUTPUT / 'timing/protocol.json').read_text())
    lines += ['', '## CPU timing', '',
        f"All {timing_protocol['groups']} groups completed, with {timing_protocol['timed_calls']:,} timed calls.",
        f"The run preserves {timing_protocol['preserved_groups']} pre-interruption groups; "
        f"{timing_protocol['ordinary_page_groups']} groups use the ordinary-page allocator. "
        'Resource and allocator histories are recorded in Outputs/timing/protocol.json. '
        'These are verification measurements; original thesis timings are preserved separately.', '',
        '| Comparison | Method | Minimum new/original time | Maximum new/original time |',
        '|---|---|---:|---:|']
    for family, method in sorted({(row['family'], row['method']) for row in timing_rows}):
        ratios = [float(row['new_over_paper']) for row in timing_rows if row['family'] == family and row['method'] == method]
        lines.append(f'| {family} | {method} | {min(ratios):.2f} | {max(ratios):.2f} |')
    lines += ['',
        'Outputs/timing contains raw calls, session medians, per-seed summaries, '
        'means and session SDs, the execution environment, and prediction checks. '
        'The GPU is disabled. Timings exclude Transformer execution and model setup. '
        'The interrupted diagnostic attempts are retained separately and do not enter the summary.', '',
        'The timing routine uses the original reference-method query calculations and '
        'converts TF-IDF once per call. Every completed method group must reproduce '
        'the saved final predictions before it is timed.', '',
        '## Limits', '',
        'Successful checkpoint replay verifies inference from preserved fitted weights. '
        'A fresh GPU fit is not a bitwise reproduction of CPU training. '
        'Score differences and architecture selection are reported above; successful '
        'inference checks alone do not establish identical fresh training.', '',
    ]
    destination = OUTPUT / 'VERIFICATION_REPORT.md'
    destination.write_text('\n'.join(lines))
    print(destination)


if __name__ == '__main__':
    write_report()
