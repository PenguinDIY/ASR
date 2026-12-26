"""不启动服务，不初始化 CUDA；真实权重测试由 ASR_TEST_ONNX=1 启用。"""
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app.onnx_backend import OnnxBackend, _ctc_ids, _features, _session


class OnnxUnitTest(unittest.TestCase):
    def test_ctc_repeat_and_blank(self):
        self.assertEqual(_ctc_ids([0, 1, 1, 0, 1, 2, 2, 0]), [1, 1, 2])
        self.assertEqual(_ctc_ids([0, 0]), [])

    def test_short_pcm_lfr_cmvn(self):
        cmvn = np.vstack((np.ones(560), np.full(560, 2))).astype(np.float32)
        for samples, length in ((15, 1), (400, 1), (1200, 1), (1360, 2), (16000, 17)):
            y = _features(np.zeros(samples, np.int16), cmvn)
            self.assertEqual(y.shape, (length, 560))
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_allclose(y, (np.log(np.finfo(np.float32).eps) + 1) * 2, rtol=1e-6)
        with self.assertRaises(ValueError):
            _features(np.array([], np.int16), cmvn)

    def test_backend_and_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                OnnxBackend(tmp, "other")
            with self.assertRaisesRegex(FileNotFoundError, "model.int8.onnx"):
                OnnxBackend(tmp, "onnx_int8")
            with self.assertRaisesRegex(FileNotFoundError, "export_onnx.py"):
                OnnxBackend(tmp, "onnx_cpu")

    def test_cuda_never_silently_falls_back(self):
        ort = Mock()
        ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort.InferenceSession.return_value.get_providers.return_value = ["CPUExecutionProvider"]
        with patch.dict(sys.modules, {"onnxruntime": ort}):
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                _session(Path("mock.onnx"), cuda=True)
            self.assertEqual(ort.InferenceSession.call_args.kwargs["providers"], ["CUDAExecutionProvider"])


@unittest.skipUnless(os.getenv("ASR_TEST_ONNX") == "1", "设置 ASR_TEST_ONNX=1 运行真实模型测试")
class OnnxCpuTest(unittest.TestCase):
    def test_examples(self):
        import soundfile as sf
        from scipy.signal import resample_poly

        root = Path(os.getenv("ASR_MODEL_DIR") or Path(__file__).resolve().parents[2] / "models" / "SenseVoiceSmall")
        keywords = {"zh": "时间", "en": "gold", "yue": "意思", "ja": "学校", "ko": "생각"}
        with tempfile.TemporaryDirectory() as tmp:
            for lang in keywords:
                signal, rate = sf.read(root / "example" / f"{lang}.mp3", dtype="float32", always_2d=True)
                pcm = resample_poly(signal.mean(axis=1), 16000, rate)
                sf.write(Path(tmp) / f"{lang}.wav", pcm, 16000, subtype="PCM_16")
            for backend in ("onnx_cpu", "onnx_int8"):
                with self.subTest(backend=backend):
                    before = set(sys.modules)
                    model = OnnxBackend(str(root), backend)
                    self.assertEqual(model.device, "cpu")
                    self.assertEqual(model._session.get_providers(), ["CPUExecutionProvider"])
                    for lang, word in keywords.items():
                        with self.subTest(lang=lang):
                            raw = model.recognize(str(Path(tmp) / f"{lang}.wav"), "auto", True)
                            self.assertTrue(raw.startswith(f"<|{lang}|>"), raw[:120])
                            self.assertRegex(raw, r"<\|[A-Z_]+\|><\|Speech\|><\|withitn\|>")
                            self.assertIn(word, re.sub(r"<\|[^|]*\|>", "", raw).lower())
                    raw = model.recognize(str(Path(tmp) / "ko.wav"), "ko", False)
                    self.assertIn("<|woitn|>", raw)
                    self.assertFalse((set(sys.modules) - before) & {"torch", "funasr"})
                    del model


if __name__ == "__main__":
    unittest.main()
