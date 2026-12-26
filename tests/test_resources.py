"""进程内 CPU 测试。模拟 CUDA 权重/会话，不依赖 GPU 或 ONNX 产物。"""
import io
import sys
import tempfile
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import engine, server

CONTROL = {"X-SoulMate-Control": "1"}


def client_from(host="127.0.0.1"):
    # 本机 Starlette 的 TestClient 没有 client 参数，显式设置 ASGI 对端。
    async def local(scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope, client=(host, 12345))
        await server.app(scope, receive, send)

    return TestClient(local)


def pair_wav():
    wav = io.BytesIO()
    samples = np.zeros((32000, 2), dtype=np.float32)
    samples[3200:9600] = samples[22400:28800] = 0.25
    sf.write(wav, samples, 16000, format="WAV", subtype="FLOAT")
    return ("pair.wav", wav.getvalue())


class ResourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.model = engine.ASREngine(model_dir=".", vad_dir=".", backend="onnx_cuda")
        self.factory = Mock(side_effect=lambda path, name: SimpleNamespace(
            device="cuda:0" if name == "onnx_cuda" else "cpu", recognize_samples=Mock()))
        self.auto = Mock()
        self.cuda = Mock()
        self.cuda.is_initialized.return_value = self.cuda.is_available.return_value = True
        self.cuda.memory_allocated.return_value = 2**20
        self.cuda.memory_reserved.return_value = 2**21
        modules = {
            "app.onnx_backend": SimpleNamespace(OnnxBackend=self.factory),
            "torch": SimpleNamespace(cuda=self.cuda), "funasr": SimpleNamespace(AutoModel=self.auto),
        }
        for override in (patch.object(engine, "_engine", self.model), patch.dict(sys.modules, modules),
                         patch.object(engine, "TMP_DIR", tmp.name), patch.object(server, "OUT_DIR", tmp.name)):
            override.start()
            self.addCleanup(override.stop)

    def test_japanese_piece_spacing_preserves_latin_phrases(self):
        self.assertEqual(engine.light_audio.render("<|ja|><|Speech|>学校 の Live Music です。"),
                         "学校のLive Musicです。")

    def test_local_post_only(self):
        with client_from() as client:
            for path in ("/api/load", "/api/offload"):
                self.assertEqual(client.get(path, headers=CONTROL).status_code, 405)
                for headers in ({}, {"X-SoulMate-Control": "0"}, {**CONTROL, "Origin": ""},
                                {**CONTROL, "Origin": "http://127.0.0.1"}):
                    self.assertEqual(client.post(path, headers=headers).status_code, 403)
                self.assertEqual(client.post(path, headers=CONTROL).status_code, 200)
        with client_from("192.0.2.1") as client:
            spoofed = {**CONTROL, "X-Forwarded-For": "127.0.0.1", "Host": "localhost"}
            self.assertEqual(client.post("/api/offload", headers=spoofed).status_code, 403)
        with client_from("::1") as client:
            self.assertEqual(client.post("/api/load", headers=CONTROL).status_code, 200)

    def test_release_pause_unpause_auto_restore_and_explicit_load(self):
        with client_from() as client:
            class Session:
                device = "cuda:0"

            self.model._model = Session()
            session = weakref.ref(self.model._model)
            result = client.post("/api/offload?hold=true", headers=CONTROL).json()
            self.assertIsNone(session())
            self.assertTrue(result["ok"] and result["changed"])
            self.assertFalse(result["offload"]["loaded"])
            self.assertTrue(client.get("/health").json()["offload"]["paused"])
            self.assertFalse(client.post("/api/offload?hold=true", headers=CONTROL).json()["changed"])
            self.assertEqual(client.post("/asr", files={"file": pair_wav()}).status_code, 503)
            status = client.post("/api/offload?hold=false", headers=CONTROL).json()["offload"]
            self.assertFalse(status["paused"] or status["loaded"])
            self.factory.assert_called_once()
            with patch.object(self.model, "_transcribe", return_value={}) as recognize:
                self.model.transcribe("audio")
                recognize.assert_called_once()
            self.assertEqual(self.factory.call_count, 2)
            self.assertTrue(client.post("/api/offload?hold=true", headers=CONTROL).json()["changed"])
            self.factory.side_effect = [RuntimeError("no CUDA"), Session()]
            failed = client.post("/api/load", headers=CONTROL)
            self.assertEqual(failed.status_code, 500)
            self.assertTrue(failed.json()["offload"]["paused"])
            status = client.post("/api/load", headers=CONTROL).json()["offload"]
            self.assertFalse(status["paused"])
            self.assertTrue(status["loaded"])
            self.assertFalse(client.post("/api/load", headers=CONTROL).json()["changed"])
            self.auto.assert_not_called()

    def test_control_rejects_during_inference(self):
        entered, release = threading.Event(), threading.Event()

        def recognize(*args):
            entered.set()
            self.assertTrue(release.wait(5))

        with client_from() as client, patch.object(self.model, "_transcribe", recognize), \
                ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.model.transcribe, "audio")
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(client.get("/health").json()["offload"]["active_requests"], 1)
                for path in ("/api/load", "/api/offload?hold=true"):
                    response = client.post(path, headers=CONTROL)
                    self.assertEqual(response.status_code, 409)
                    self.assertFalse(response.json()["ok"] or response.json()["changed"])
            finally:
                release.set()
            future.result()
            self.assertEqual(client.get("/health").json()["offload"]["active_requests"], 0)
            self.assertTrue(client.post("/api/offload", headers=CONTROL).json()["changed"])

    def test_cpu_pinned_and_fallback_reason(self):
        for backend in ("onnx_cpu", "onnx_int8", "funasr"):
            model = engine.ASREngine(model_dir=".", device="cpu", backend=backend).load()
            self.assertFalse(model.control(loading=False, hold=True))
            self.assertFalse(model.control(loading=True))
            self.assertEqual(model.device, "cpu")
            self.assertTrue(model.loaded)
            self.assertFalse(model.resource_status()["enabled"] or model.resource_status()["paused"])
        self.factory.side_effect = RuntimeError("missing int8")
        model = engine.ASREngine(model_dir=".", device="cuda:0", backend="onnx_int8")
        with patch.object(engine, "_engine", model), client_from() as client:
            health = client.get("/health").json()
            self.assertTrue(health["ready"])
            self.assertEqual(health["backend"], "funasr")
            self.assertEqual(health["requested_backend"], "onnx_int8")
            self.assertIn("missing int8", health["backend_error"])
            self.assertEqual(health["device"], "cpu")
        self.cuda.is_available.assert_not_called()

    def test_funasr_moves_weights_and_config_snapshots(self):
        wrapper = self.auto.return_value
        wrapper.kwargs, wrapper.vad_kwargs = {}, {}
        wrapper._base_kwargs_map = {"kwargs": {}, "vad_kwargs": {}}
        model = engine.ASREngine(model_dir=".", vad_dir=".", device="cuda:0", backend="funasr").load()
        fallback = model._fallback_vad = SimpleNamespace(model=Mock(), kwargs={})
        self.assertEqual(model.resource_status()["torch_vram_allocated_mb"], 1)
        for loading, target in ((False, "cpu"), (True, "cuda:0")):
            self.assertTrue(model.control(loading))
            for config in [wrapper.kwargs, wrapper.vad_kwargs, model._vad_kwargs, fallback.kwargs,
                           *wrapper._base_kwargs_map.values()]:
                self.assertEqual(config["device"], target)
        for weight in (wrapper.model, wrapper.vad_model, fallback.model):
            self.assertEqual(weight.to.call_args_list, [call("cpu"), call("cuda:0")])
        self.cuda.empty_cache.assert_called_once()

    def test_onnx_decode_segments_tags_and_cleanup(self):
        def recognize(samples, language, itn):
            self.assertEqual(samples.dtype, np.float32)
            self.assertEqual(samples.ndim, 1)
            self.assertTrue(samples.flags.c_contiguous)
            self.assertEqual(language, "zh")
            self.assertFalse(itn)
            return "<|zh|><|HAPPY|><|Applause|><|woitn|> 你  好！"

        # 强制执行无 ffmpeg 路径；阻止任何 torch / FunASR 导入。
        with patch.dict(sys.modules, {"torch": None, "funasr": None,
                                     "funasr.utils.postprocess_utils": None}), \
                patch.object(engine.subprocess, "run", side_effect=FileNotFoundError), client_from() as client:
            self.model._model.recognize_samples.side_effect = recognize
            data = {"language": "zh", "use_itn": "false"}
            result = client.post("/asr", files={"file": pair_wav()}, data=data).json()
            self.assertEqual(result["text"], "你 好！你 好！")
            self.assertIn("👏", result["text_rich"])
            self.assertEqual((result["language"], result["emotion"], result["events"]),
                             ("zh", ["HAPPY"], ["Applause"]))
            a, b = result["segments"]
            self.assertLess(a["end"], b["start"])
            data["timestamps"] = "false"
            result = client.post("/asr", files={"file": pair_wav()}, data=data).json()
            self.assertEqual(result["segments"], [])
            self.assertEqual(result["text"], "你 好！")
            self.model._model.recognize_samples.side_effect = ValueError("bad input")
            self.assertEqual(client.post("/asr", files={"file": pair_wav()}).status_code, 500)
            self.assertEqual(self.model.resource_status()["active_requests"], 0)
            self.assertFalse(list(self.tmp.iterdir()))
