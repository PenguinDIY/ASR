"""使用本地权重和示例，进程内走完整 HTTP / Gradio 队列，不启动监听端口。"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import engine, server


@unittest.skipUnless(os.getenv("ASR_TEST_CPU") == "1", "设置 ASR_TEST_CPU=1 运行本地模型测试")
class CpuTest(unittest.TestCase):
    def test_service(self):
        model = engine.ASREngine(device="cpu")
        examples = Path(model.model_dir) / "example"
        with tempfile.TemporaryDirectory(dir=".") as tmp, patch.dict(os.environ, {
            "CUDA_VISIBLE_DEVICES": "-1", "ASR_DEVICE": "cpu",
            "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_TEMP_DIR": str(Path(tmp).resolve()),
        }), patch.object(engine, "_engine", model), patch.object(engine, "TMP_DIR", tmp), \
                patch.object(server, "OUT_DIR", tmp), TestClient(server.app) as client:
            health = client.get("/health").json()
            self.assertTrue(health["ready"], health["error"])
            self.assertEqual(health["device"], "cpu")
            timings = health["startup_ms"]
            print("startup_ms:", timings)
            self.assertGreaterEqual(timings["total"], timings["model"])
            self.assertNotIn("gradio", sys.modules)
            # 两句之间留静音，避免 VAD 出错后整段兜底仍让测试通过。
            import numpy as np
            import soundfile as sf

            speech, rate = sf.read(examples / "zh.mp3", dtype="float32")
            pair = np.concatenate((speech, np.zeros((rate * 2, *speech.shape[1:])), speech))
            wav = io.BytesIO()
            sf.write(wav, pair, rate, format="WAV")
            response = client.post("/asr", files={"file": ("pair.wav", wav.getvalue())})
            self.assertEqual(response.status_code, 200, response.text[:200])
            segments = response.json()["segments"]
            self.assertGreaterEqual(len(segments), 2)
            self.assertLess(segments[0]["end"], segments[-1]["start"])
            print("VAD:", [(s["start"], s["end"]) for s in segments])

            for lang in ("zh", "en", "yue", "ja", "ko"):
                with self.subTest(lang=lang):
                    audio = examples / f"{lang}.mp3"
                    response = client.post("/asr", files={"file": (audio.name, audio.read_bytes())})
                    self.assertEqual(response.status_code, 200, response.text[:200])
                    result = response.json()
                    print(lang, result["language"], len(result["text"]), "chars", len(result["segments"]), "segments")
                    self.assertEqual(result["language"], lang)
                    self.assertTrue(result["text"].strip())
                    self.assertGreater(result["segments"][0]["end"], result["segments"][0]["start"])
            self.assertIsNone(model._fallback_vad)

            audio = (examples / "zh.mp3").read_bytes()
            response = client.post("/v1/audio/transcriptions", data={"response_format": "srt"},
                                   files={"file": ("zh.mp3", audio)})
            self.assertIn(" --> ", response.text)
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.url.path, "/ui/")
            config = client.get("/ui/config").json()
            self.assertTrue(config["root"].endswith("/ui"))
            prefix = "/ui" + config["api_prefix"]
            upload = client.post(prefix + "/upload", files={"files": ("zh.mp3", audio)})
            self.assertEqual(upload.status_code, 200, upload.text[:200])
            file = {"path": upload.json()[0], "meta": {"_type": "gradio.FileData"}}
            call = prefix + "/call/transcribe"
            event = client.post(call, json={"data": [file, "auto", True, False]})
            self.assertEqual(event.status_code, 200, event.text[:200])
            stream = client.get(call + "/" + event.json()["event_id"]).text
            self.assertIn("event: complete", stream)
            data = next(line[6:] for line in stream.splitlines() if line.startswith("data: ["))
            text, rows, meta = json.loads(data)
            self.assertTrue(text.strip())
            self.assertIn("未返回分段", rows)
            self.assertIn("cpu", meta)
            self.assertIn("zh", meta)
            self.assertEqual(client.get("/health").json()["startup_ms"], timings)
