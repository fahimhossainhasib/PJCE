"""Check GPU fitting and CPU checkpoint loading in the fresh environment."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np
import torch
from Train_PJCE.train import PROJECT, train_neural_model, predict


class TestFreshWorkflow(unittest.TestCase):
    def setUp(self):
        (PROJECT / 'Temporary').mkdir(exist_ok=True)

    def test_environment_is_separate(self):
        self.assertEqual(Path(sys.prefix).resolve(), (PROJECT / '.venv').resolve())

    def test_default_cpu_training_and_inference(self):
        self.exercise_training('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_gpu_training_and_cpu_inference(self):
        self.exercise_training('cuda')

    def exercise_training(self, device):
        generator = np.random.default_rng(19)
        count = 48
        arrays = {
            'train_logits': generator.normal(size=(count, 4, 3)).astype(np.float32),
            'train_labels': generator.integers(0, 3, count),
            'train_texts': np.array([str(i) for i in range(count)]),
            'fit': np.arange(36), 'holdout': np.arange(36, count),
            'folds': np.arange(count) % 3,
        }
        for partition in ['dev', 'test']:
            arrays[partition + '_logits'] = generator.normal(size=(3, 9, 4, 3)).astype(np.float32)
            arrays[partition + '_labels'] = generator.integers(0, 3, 9)
            arrays[partition + '_texts'] = np.array([partition + str(i) for i in range(9)])
        settings = json.loads((PROJECT / 'configs/final.json').read_text())
        settings['maximum_epochs'] = 2
        for architecture in settings['models'].values():
            architecture['width'] = 8
            architecture['parameters'] = 0
        with tempfile.TemporaryDirectory(dir=PROJECT / 'Temporary') as temporary:
            folder = Path(temporary)
            np.savez(folder / 'inputs.npz', **arrays)
            (folder / 'settings.json').write_text(json.dumps(settings))
            for kind in ['pjce', 'stacking', 'global625', 'binary_pairs', 'global623']:
                destination = folder / kind
                if device == 'cpu':
                    train_neural_model(folder / 'inputs.npz', folder / 'settings.json', kind, destination)
                else:
                    train_neural_model(folder / 'inputs.npz', folder / 'settings.json', kind, destination, device=device)
                checkpoint = torch.load(destination / 'model.pt', weights_only=True, map_location='cpu')
                self.assertEqual(checkpoint['training_device'], device)
                for state in checkpoint['states']:
                    for tensor in state.values():
                        self.assertEqual(tensor.device.type, 'cpu')
                with np.load(destination / 'preprocessing.npz') as preprocessing:
                    scores = predict(checkpoint, arrays['test_logits'], preprocessing['mean'], preprocessing['scale'], kind)
                self.assertEqual(scores.shape, (9, 3))
                self.assertTrue(np.isfinite(scores).all())
                np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
