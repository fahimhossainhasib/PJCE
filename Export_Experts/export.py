"""Read one saved expert archive and regenerate its outputs on the GPU.

The original archives are read only. Only files in Outputs and Temporary are written.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ["MPLCONFIGDIR"] = str(PROJECT / "Environment/matplotlib")
os.environ["TORCH_HOME"] = str(PROJECT / "Environment/torch")
os.environ["NUMBA_CACHE_DIR"] = str(PROJECT / "Environment/numba_cache")
os.environ["XDG_CACHE_HOME"] = str(PROJECT / "Environment/cache")

os.environ['HF_HOME'] = str(PROJECT / 'Environment/huggingface')

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast
from pjce_thesis.experts.datasets import frames
from pjce_thesis.data import normalized

SOURCE = Path(os.environ.get('PJCE_EXPERT_ROOT', str(PROJECT / 'Expert_Archives'))).expanduser().resolve()
WORK = PROJECT / 'Outputs'
EXPERTS = ['banglabert', 'indicbertv2', 'xlmr', 'mbert']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def export_one(dataset, seed, expert, fold):
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for this export run.')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = dataset == 'sentnob'
    torch.backends.cudnn.allow_tf32 = dataset == 'sentnob'

    destination = WORK / 'experts' / dataset / str(seed) / expert / f'fold{fold}'
    completed = destination / 'complete.json'
    if completed.exists():
        record = json.loads(completed.read_text())
        for name, expected in record['output_hashes'].items():
            if sha256(destination / 'exports' / name) != expected:
                raise ValueError('Completed export changed: ' + name)
        print('REUSED', dataset, seed, expert, fold, flush=True)
        return record

    (PROJECT / 'Temporary').mkdir(exist_ok=True)
    source = SOURCE / str(seed) / dataset / expert
    model_archive = source / f'{expert}_seed{seed}_fold{fold}_model.zip'
    row_archive = source / f'{expert}_seed{seed}_fold{fold}_predictions.zip'
    if not model_archive.is_file() or not row_archive.is_file():
        raise FileNotFoundError('Set PJCE_EXPERT_ROOT to the archive directory. Required: ' + str(model_archive) + ' and ' + str(row_archive))
    exports = destination / 'exports'
    exports.mkdir(parents=True, exist_ok=True)
    raw = frames(PROJECT, dataset, seed)
    record = {
        'dataset': dataset, 'seed': seed, 'expert': expert, 'fold': fold,
        'model_archive': str(model_archive), 'model_sha256': sha256(model_archive),
        'row_archive': str(row_archive), 'row_archive_sha256': sha256(row_archive),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'gpu': torch.cuda.get_device_name(), 'autocast': 'float16',
        'batch_size': 32, 'max_length': 128,
        'padding': 'stable length-bucketed dynamic' if dataset == 'sentnob' else 'fixed128',
        'tf32': dataset == 'sentnob', 'splits': {}, 'output_hashes': {},
    }
    historical = source / 'verification.json'
    if historical.exists():
        checks = json.loads(historical.read_text())
        expected = next(row['model_sha256'] for row in checks['folds'] if row['fold'] == fold)
        if record['model_sha256'] != expected:
            raise ValueError('Original checkpoint hash differs from its verification record.')

    # Extract one expert into a temporary directory; remove this extraction on exit.
    with tempfile.TemporaryDirectory(dir=PROJECT / 'Temporary', prefix='expert_') as temporary:
        with zipfile.ZipFile(model_archive) as archive:
            archive.extractall(temporary)
        try:
            tokenizer = AutoTokenizer.from_pretrained(temporary, local_files_only=True)
        except ValueError as error:
            if 'TokenizersBackend' not in str(error):
                raise
            tokenizer = PreTrainedTokenizerFast.from_pretrained(temporary, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            temporary, local_files_only=True, dtype=torch.float32
        ).to('cuda').eval()
        record['attention'] = model.config._attn_implementation
        captured = {}

        def capture_hidden(module, inputs, output):
            captured['hidden'] = output.last_hidden_state

        handle = getattr(model, model.base_model_prefix).register_forward_hook(capture_hidden)
        with zipfile.ZipFile(row_archive) as archive:
            for partition in ['oof', 'dev', 'test']:
                started = time.monotonic()
                rows = pd.read_csv(io.BytesIO(archive.read(partition + '_predictions.csv')))
                source_indices = rows.source_index.to_numpy()
                expected = raw['train'].iloc[source_indices] if partition == 'oof' else raw[partition]
                if partition == 'oof':
                    assert np.all(expected.fold.to_numpy() == fold)
                np.testing.assert_array_equal(rows.Label, expected.Label)
                np.testing.assert_array_equal(rows.Data.map(normalized), expected.Data.map(normalized))
                number_rows = len(rows)
                logits = np.empty((number_rows, 3), dtype=np.float32)
                means = np.lib.format.open_memmap(
                    exports / f'{partition}_mean.npy', mode='w+', dtype=np.float16,
                    shape=(number_rows, model.config.hidden_size)
                )

                if dataset == 'sentnob':
                    encoded = tokenizer(rows.Data.tolist(), padding=False, truncation=True, max_length=128)
                    order = np.argsort([len(tokens) for tokens in encoded['input_ids']], kind='stable')
                else:
                    order = np.arange(number_rows)

                for start in range(0, number_rows, 32):
                    batch_indices = order[start:start + 32]
                    if dataset == 'sentnob':
                        batch = [
                            {key: values[int(index)] for key, values in encoded.items()}
                            for index in batch_indices
                        ]
                        tokens = tokenizer.pad(batch, padding=True, return_tensors='pt').to('cuda')
                    else:
                        tokens = tokenizer(
                            rows.Data.iloc[batch_indices].tolist(), padding='max_length',
                            truncation=True, max_length=128, return_tensors='pt'
                        ).to('cuda')
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                        outputs = model(**tokens)
                    hidden = captured['hidden']
                    mask = tokens['attention_mask'].unsqueeze(-1)
                    pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                    logits[batch_indices] = outputs.logits.float().cpu().numpy()
                    means[batch_indices] = pooled.cpu().numpy()
                    if start % 1024 == 0:
                        print('EXPORT', dataset, seed, expert, fold, partition, start, '/', number_rows, flush=True)
                means.flush()
                assert np.isfinite(logits).all() and np.isfinite(means).all()
                np.save(exports / f'{partition}_logits.npy', logits)
                rows[['source_index', 'Data', 'Label']].to_csv(exports / f'{partition}_rows.csv', index=False)

                # Compare new calculations with the thesis cache; never use it as input.
                reference_folder = (
                    SOURCE / f'five_seed_all_inputs/cache/{seed}' / expert
                    if dataset == 'sentnob'
                    else SOURCE / str(seed) / 'BSC/hidden_vector_ablation' / expert
                )
                record['splits'][partition] = {
                    'rows': number_rows, 'seconds': time.monotonic() - started,
                    'thesis_cache_comparison': 'not supplied',
                }
                reference_logit_path = reference_folder / f'fold{fold}_{partition}_regenerated_logits.npy'
                reference_mean_path = reference_folder / f'fold{fold}_{partition}_mean.npy'
                if reference_logit_path.is_file() and reference_mean_path.is_file():
                    reference_logits = np.load(reference_logit_path)
                    reference_means = np.load(reference_mean_path, mmap_mode='r')
                    record['splits'][partition].update({
                        'thesis_cache_comparison': 'performed',
                        'changed_labels_vs_thesis_cache': int(np.sum(logits.argmax(1) != reference_logits.argmax(1))),
                        'max_abs_logit_difference': float(np.max(np.abs(logits - reference_logits))),
                        'max_abs_mean_difference': float(np.max(np.abs(means.astype(np.float32) - reference_means.astype(np.float32)))),
                        'exact_logits': bool(np.array_equal(logits, reference_logits)),
                        'exact_means': bool(np.array_equal(means, reference_means)),
                    })
                for suffix in ['logits.npy', 'mean.npy', 'rows.csv']:
                    name = f'{partition}_{suffix}'
                    record['output_hashes'][name] = sha256(exports / name)
                print('PARTITION_COMPLETE', dataset, seed, expert, fold, partition, record['splits'][partition], flush=True)
                del means
            handle.remove()
        del model, tokenizer, captured, outputs, hidden, pooled, tokens
        gc.collect()
        torch.cuda.empty_cache()
    write_json(completed, record)
    print('EXPERT_COMPLETE', dataset, seed, expert, fold, flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['sentnob', 'BSC'], required=True)
    parser.add_argument('--seed', type=int, choices=[1, 42, 2026], required=True)
    parser.add_argument('--expert', choices=EXPERTS, required=True)
    parser.add_argument('--fold', type=int, choices=[0, 1, 2], required=True)
    arguments = parser.parse_args()
    export_one(arguments.dataset, arguments.seed, arguments.expert, arguments.fold)
