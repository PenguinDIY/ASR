"""不依赖本地模型的启动与 VAD 回归测试。"""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import engine, server


class StartupTest(unittest.TestCase):
    def setUp(self):
        self.engine = engine.ASREngine(model_dir=".", vad_dir=".", device="cpu")
        self.factory = Mock()
        modules = {"funasr": SimpleNamespace(AutoModel=self.factory), "torch": SimpleNamespace()}
        for override in (patch.dict(sys.modules, modules), patch.object(engine, "_engine", self.engine)):
            override.start()
            self.addCleanup(override.stop)

    def test_shared_vad_and_request_isolation(self):
        model = self.factory.return_value
        model.vad_kwargs = {"max_single_segment_time": 30000}
        model.inference.return_value = [{"value": [[320, 1650], [2300, 4000]]}]
        self.engine.load()
        times = self.engine.startup_ms.copy()
        self.engine.load()
        self.assertEqual(times, self.engine.startup_ms)
        model.vad_kwargs["language"] = "zh"  # 模拟上一条 generate 的运行时配置
        for _ in range(2):
            self.assertEqual(self.engine._vad_segments("test.wav"), [(0.32, 1.65), (2.3, 4.0)])
            args = model.inference.call_args.kwargs
            self.assertIs(args["model"], model.vad_model)
            self.assertEqual(args["kwargs"], {"max_single_segment_time": 30000})
            self.assertEqual(args["cache"], {})
            args["kwargs"]["changed"] = args["cache"]["changed"] = True
        model.inference.return_value = [{"value": []}]
        self.assertEqual(self.engine._vad_segments("silence.wav"), [])
        model.inference.side_effect = RuntimeError("VAD failed")
        self.assertEqual(self.engine._bounds([0] * 16000, True), [(0.0, 1.0)])
        self.factory.assert_called_once()

    def test_no_vad_directory(self):
        self.engine.vad_dir = ""
        self.engine.load()
        self.assertNotIn("vad_model", self.factory.call_args.kwargs)
        self.assertEqual(self.engine._vad_segments("test.wav"), [])
        self.factory.assert_called_once()

    def test_old_backend_loads_fallback_once(self):
        fallback = Mock()
        fallback.generate.return_value = [{"value": [[100, 850]]}]
        self.factory.side_effect = [SimpleNamespace(), fallback]
        self.engine.load()
        for _ in range(2):
            self.assertEqual(self.engine._vad_segments("test.wav"), [(0.1, 0.85)])
        self.assertEqual(self.factory.call_count, 2)

    def test_failure_still_reports_total(self):
        self.factory.side_effect = RuntimeError("model failed")
        with TestClient(server.app) as client:
            health = client.get("/health").json()
            self.assertEqual(health["status"], "error")
            self.assertIn("model failed", health["error"])
            self.assertGreaterEqual(health["startup_ms"]["total"], 0)
            self.assertEqual(client.post("/asr", files={"file": b"a"}).status_code, 503)

    def test_ui_lazy_retry_and_reuse(self):
        ui = FastAPI()
        ui.get("/")(lambda: "ok")
        with patch.object(server, "_build_ui_app", side_effect=[RuntimeError("failed"), ui]) as build, \
                TestClient(server.app) as client:
            health = client.get("/health").json()
            self.assertTrue(health["ready"])
            self.assertIn("total", health["startup_ms"])
            self.assertEqual(client.get("/api").status_code, 200)
            build.assert_not_called()
            self.assertEqual(client.get("/ui/").status_code, 503)
            self.assertTrue(client.get("/health").json()["ready"])
            self.assertEqual(client.get("/").json(), "ok")
            self.assertEqual(client.get("/ui/").json(), "ok")
            self.assertEqual(build.await_count, 2)
            self.factory.assert_called_once()
