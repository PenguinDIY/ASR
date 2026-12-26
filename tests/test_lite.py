"""Guard the fast loader, normal FunASR fallback and application import boundary."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import engine, lite


class LiteTests(unittest.TestCase):
    def test_version_guard(self):
        with patch.object(lite.importlib.metadata, 'distribution', return_value=SimpleNamespace(version='other')):
            with self.assertRaisesRegex(RuntimeError, 'Unsupported FunASR version'):
                lite._load_components()

    def test_failed_or_disabled_lite_uses_auto_model(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'config.yaml').touch()
            for flag in ['1', '0']:
                with self.subTest(flag=flag), patch.dict(os.environ, ASR_FUNASR_LITE=flag), \
                        patch.dict(sys.modules, {'torch': SimpleNamespace(), 'funasr': SimpleNamespace(AutoModel=Mock())}), \
                        patch.object(lite, 'components', side_effect=RuntimeError('unsupported')) as attempt:
                    e = engine.ASREngine(directory, device='cpu', backend='funasr').load()
                    self.assertEqual(e.loader, 'auto_model')
                    self.assertEqual(attempt.called, flag == '1')
                    self.assertEqual(bool(e.loader_error), flag == '1')
                    self.assertTrue(e.loaded)

    def test_strict_mmap_preserves_parameters(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            original = torch.nn.Linear(3, 2)
            torch.save(original.state_dict(), path)
            model = lite._checkpoint(torch.nn.Linear, path, 'cpu', in_features=3, out_features=2)
            self.assertFalse(model.training)
            for a, b in zip(original.parameters(), model.parameters()):
                self.assertTrue(torch.equal(a, b))
            with self.assertRaises(RuntimeError):
                lite._checkpoint(torch.nn.Linear, path, 'cpu', in_features=2, out_features=3)

    @unittest.skipUnless(os.getenv('ASR_TEST_CPU') == '1', 'requires installed FunASR')
    def test_isolated_modules(self):
        previous = sys.modules.get('funasr')
        modules = lite.components()
        self.assertIs(modules, lite.components())
        self.assertIs(sys.modules.get('funasr'), previous)
        self.assertEqual(modules.speech.__name__, 'SenseVoiceSmall')
        self.assertEqual(modules.vad.__name__, 'FsmnVADStreaming')
