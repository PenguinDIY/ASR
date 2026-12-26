# -*- coding: utf-8 -*-
"""SenseVoiceSmall 推理封装（FunASR / ONNX Runtime）。

约定目录布局（可用环境变量覆盖）：

    C:\\projects\\voice\\
    ├─ ASR\\app\\                 本文件所在位置
    ├─ models\\SenseVoiceSmall\\  权重
    ├─ models\\fsmn-vad\\         VAD 权重
    └─ outputs\\asr\\             临时文件 / 转写结果

环境变量：
    ASR_MODEL_DIR   SenseVoiceSmall 目录
    ASR_VAD_DIR     fsmn-vad 目录
    ASR_DEVICE      cuda:0 / cpu
    ASR_BACKEND     funasr / onnx_cpu / onnx_cuda / onnx_int8

说明：
    时间戳来自 fsmn-vad 或 ONNX 路径的轻量能量分段，不是逐字对齐。
"""
from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import re
import subprocess
import threading
import time
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

from . import light_audio
from .resources import RequestGate, move_funasr, torch_memory

BACKENDS = ("funasr", "onnx_cpu", "onnx_cuda", "onnx_int8")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
DEFAULT_VAD_DIR = os.path.join(ROOT, "models", "fsmn-vad")
OUT_DIR = os.path.join(ROOT, "outputs", "asr")
TMP_DIR = os.path.join(OUT_DIR, "tmp")

MODEL_DIR = os.environ.get("ASR_MODEL_DIR") or DEFAULT_MODEL_DIR
VAD_DIR = os.environ.get("ASR_VAD_DIR") or DEFAULT_VAD_DIR

LANG_RE = re.compile(r"<\|(zh|en|yue|ja|ko|nospeech)\|>")
EMO_RE = re.compile(r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|EMO_UNKNOWN)\|>")
EVENT_RE = re.compile(r"<\|(BGM|Speech|Applause|Laughter|Cry|Sneeze|Cough|Breath|Sing|Speech_Noise|Event_UNK)\|>")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\uFE0F\u200D]+"
)


def _filter_kwargs(func, kwargs: Dict) -> Dict:
    """只保留目标函数签名里存在的参数，兼容 FunASR 版本差异。"""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def decode_audio(source):
    """Decode once from a local path or FastAPI's seekable upload, at 16 kHz mono."""
    import numpy as np
    import soundfile as sf

    try:
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
    except (RuntimeError, ValueError):
        # Formats not supported by libsndfile (e.g. browser WebM/Opus).
        # Never pass an upload name or arbitrary playlist URL to ffmpeg.
        context = nullcontext(source) if hasattr(source, "read") else open(source, "rb")
        with context as file:
            file.seek(0)
            try:
                result = subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "pipe",
                     "-i", "pipe:0", "-vn", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
                    input=file.read(), capture_output=True, check=True, timeout=600,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError("无法解码音频，请检查文件格式及 ffmpeg") from exc
        samples = np.frombuffer(result.stdout, dtype="<f4").copy()
    else:
        samples = samples[:, 0] if samples.shape[1] == 1 else samples.mean(axis=1)
        if rate != 16000:
            from scipy.signal import resample_poly
            samples = resample_poly(samples, 16000, rate)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("音频为空或包含无效采样")
    return np.ascontiguousarray(samples, dtype=np.float32)


def _plain_text(rich: str) -> str:
    return re.sub(r"\s{2,}", " ", EMOJI_RE.sub("", rich)).strip()


def clean_text(raw: str) -> str:
    """去掉 SenseVoice 的富文本标签，保留标点（ITN 已处理）。"""
    return _plain_text(rich_text(raw))


def rich_text(raw: str) -> str:
    """带情感/事件 emoji 的富文本（原样调用 FunASR 的后处理）。"""
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    return rich_transcription_postprocess(raw).strip()


def fmt_ts(seconds: float, sep: str = ",") -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round((seconds - int(seconds)) * 1000))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _join_text(parts: List[str]) -> str:
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if out and re.search(r"[A-Za-z0-9가-힣]$", out) and re.match(r"[A-Za-z0-9가-힣]", part):
            out += " "
        out += part
    return re.sub(r"\s{2,}", " ", out).strip()


class ASREngine:
    """懒加载的 SenseVoice 推理单例。"""

    def __init__(self, model_dir: Optional[str] = None, vad_dir: Optional[str] = None,
                 device: Optional[str] = None, backend: Optional[str] = None):
        self.model_dir = model_dir or os.environ.get("ASR_MODEL_DIR") or MODEL_DIR
        self.vad_dir = vad_dir or os.environ.get("ASR_VAD_DIR") or VAD_DIR
        self.device = device or os.environ.get("ASR_DEVICE") or ""
        self.requested_backend = (backend or os.getenv("ASR_BACKEND") or "funasr").lower()
        self.backend = self.requested_backend
        self.backend_error = ""
        self.loader = ""
        self.loader_error = ""
        self._target = ""
        self._gate = RequestGate()
        self.sample_rate = 16000
        self.load_seconds = 0.0
        self.startup_ms: Dict[str, int] = {}
        self._model = None
        self._vad_kwargs = None
        self._fallback_vad = None

    # ---------------- 加载 ----------------
    def load(self):
        with self._gate.control(loading=True):
            self._ensure_loaded()
            self._gate.paused = False
        return self

    def _ensure_loaded(self):
        if self.loaded:
            return
        if self._target:
            # 卸载后恢复同一后端，不因暂时性错误改变设备或丢失暂停状态。
            if self.backend == "funasr":
                if self._model is None:
                    self._load_funasr()
                else:
                    self._move(self._target)
            else:
                self._load_onnx()
            return

        if self.backend not in BACKENDS:
            raise ValueError(f"无效的 ASR_BACKEND: {self.backend}")
        self.startup_ms.clear()
        if not os.path.isdir(self.model_dir):
            raise RuntimeError(
                f"SenseVoice 权重不存在: {self.model_dir}\n"
                f"请先运行 ASR\\scripts\\download-model.ps1"
            )

        if self.backend != "funasr":
            t0 = time.perf_counter()
            try:
                self._load_onnx()
            except Exception as exc:
                self.backend_error = f"{type(exc).__name__}: {exc}"
                if self.backend in ("onnx_cpu", "onnx_int8"):
                    self.device = "cpu"
                self.backend = "funasr"
            finally:
                self.startup_ms["onnx"] = round((time.perf_counter() - t0) * 1000)
        if self.backend == "funasr":
            self._load_funasr()
        else:
            self.load_seconds = time.perf_counter() - t0
            self.startup_ms["model"] = self.startup_ms["onnx"]
        self._target = self.device

    def _load_onnx(self):
        from .onnx_backend import OnnxBackend

        model = OnnxBackend(self.model_dir, self.backend)
        self.device = model.device
        self._model = model
        self.loader = "onnxruntime"

    def _load_funasr(self):
        t0 = time.perf_counter()
        import torch
        self.startup_ms["torch"] = round((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        if not self.device:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device_arg = self.device
        if device_arg.startswith("cuda") and not torch.cuda.is_available():
            device_arg = "cpu"
        self.device = device_arg
        self.startup_ms["device"] = round((time.perf_counter() - t0) * 1000)

        self.loader_error = ""
        self._vad_kwargs = None
        if os.getenv("ASR_FUNASR_LITE", "1") != "0" and os.path.isfile(os.path.join(self.model_dir, "config.yaml")):
            try:
                self._load_local_model()
                return
            except Exception as exc:
                self.loader_error = f"{type(exc).__name__}: {exc}"
                logging.warning("精简加载不可用，回退完整 FunASR：%s", self.loader_error)
                self._model = self._vad_kwargs = None
            gc.collect()
        self.loader = "auto_model"
        t0 = time.perf_counter()
        from funasr import AutoModel
        self.startup_ms["funasr"] = round((time.perf_counter() - t0) * 1000)
        kwargs = dict(
            model=self.model_dir,
            vad_model=self.vad_dir if os.path.isdir(self.vad_dir) else None,
            vad_kwargs={"max_single_segment_time": 30000},
            device=device_arg,
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
            log_level="ERROR",
        )
        kwargs = _filter_kwargs(AutoModel.__init__, {k: v for k, v in kwargs.items() if v is not None})

        t0 = time.perf_counter()
        try:
            model = AutoModel(**kwargs)
        finally:
            self.load_seconds = time.perf_counter() - t0
            self.startup_ms["model"] = round(self.load_seconds * 1000)
        # generate 会把本次请求的参数写回 vad_kwargs，保留初始配置用于独立分段。
        if (getattr(model, "vad_model", None) is not None
                and callable(getattr(model, "inference", None))
                and isinstance(getattr(model, "vad_kwargs", None), dict)):
            self._vad_kwargs = model.vad_kwargs.copy()
        self._model = model

    def _load_local_model(self):
        started = time.perf_counter()
        from .lite import LocalModel, components
        modules = components()
        before_model = time.perf_counter()
        self.startup_ms["funasr"] = round((before_model - started) * 1000)
        model = LocalModel(modules, self.model_dir, self.vad_dir if os.path.isdir(self.vad_dir) else None,
                           self.device)
        self.load_seconds = time.perf_counter() - before_model
        self.startup_ms["model"] = round(self.load_seconds * 1000)
        self.loader = "lite"
        self._model = model
        self._vad_kwargs = model.vad_kwargs
        if self.device.startswith("cuda") and os.getenv("ASR_WARMUP", "1") != "0":
            import io
            import wave
            import torch
            before = time.perf_counter()
            # Include the resampler used by common 48 kHz microphone uploads.
            # Exercise both models even if VAD classifies the input as silence.
            source = io.BytesIO()
            with wave.open(source, 'wb') as wav:
                wav.setparams((1, 2, 48000, 0, 'NONE', ''))
                wav.writeframes(bytes(48000 * 2))
            source.seek(0)
            samples = decode_audio(source)
            with torch.random.fork_rng(devices=[torch.device(self.device).index or 0]):
                if model.vad_model is not None:
                    self._vad_segments(samples)
                self._raw_text(samples, "auto", True)
                torch.cuda.synchronize(self.device)
            self.startup_ms["warmup"] = round((time.perf_counter() - before) * 1000)

    def _load_fallback_vad(self):
        """仅在旧版 FunASR 未暴露内置 VAD 推理接口时加载。"""
        if self._fallback_vad is not None:
            return self._fallback_vad
        from funasr import AutoModel

        kwargs = dict(
            model=self.vad_dir,
            device=self.device,
            disable_update=True,
            disable_pbar=True,
            disable_log=True,
            log_level="ERROR",
        )
        kwargs = _filter_kwargs(AutoModel.__init__, kwargs)
        self._fallback_vad = AutoModel(**kwargs)
        return self._fallback_vad

    @property
    def loaded(self) -> bool:
        return self._model is not None and self.device == self._target

    def resource_status(self) -> dict:
        gate = self._gate
        state = "loaded" if self.loaded else "offloaded" if self._target else "unloaded"
        if gate.paused:
            state = "paused"
        return {
            "enabled": self._target.startswith("cuda"), "loaded": self.loaded,
            "state": gate.transition or state, "active_requests": gate.active_requests, "paused": gate.paused,
            "target_device": self._target, "device": self.device,
            **torch_memory(self._target),
        }

    def _move(self, device: str):
        try:
            move_funasr(self._model, self._fallback_vad, self._vad_kwargs, device)
        except Exception:
            # 部分模块迁移失败时不要留下混合设备的模型；下次请求重新构造。
            self._model = self._fallback_vad = self._vad_kwargs = None
            self.device = self._target
            raise
        self.device = device

    def control(self, loading: bool, hold: bool = False) -> bool:
        """只对实际使用 CUDA 的后端生效。hold=False 解除暂停，不主动回载。"""
        with self._gate.control(loading):
            if not self._target.startswith("cuda"):
                return False
            before = (self.loaded, self._gate.paused)
            if loading:
                self._ensure_loaded()
                self._gate.paused = False
            else:
                if self.loaded:
                    if self.backend == "funasr":
                        self._move("cpu")
                        import torch
                        gc.collect()
                        torch.cuda.empty_cache()
                    else:
                        self._model = None
                        self.device = ""
                        gc.collect()
                self._gate.paused = hold
            return before != (self.loaded, self._gate.paused)

    # ---------------- 内部：识别 ----------------
    def _raw_text(self, samples, language: str, use_itn: bool) -> str:
        if self.backend != "funasr":
            return self._model.recognize_samples(samples, language or "auto", bool(use_itn))
        # AutoModel.generate would run the configured VAD again on every slice.
        result = self._model.inference(input=samples, cache={}, language=language or "auto",
                                       use_itn=bool(use_itn), fs=self.sample_rate)
        items = result if isinstance(result, list) else [result]
        return " ".join(item["text"] for item in items if isinstance(item, dict) and item.get("text")).strip()

    def _vad_segments(self, samples) -> List[Tuple[float, float]]:
        if not os.path.isdir(self.vad_dir):
            return []
        if self._vad_kwargs is not None:
            res = self._model.inference(input=samples, model=self._model.vad_model,
                                        kwargs=self._vad_kwargs.copy(), cache={})
        else:
            res = self._load_fallback_vad().generate(input=samples, cache={})
        values = res[0].get("value") if isinstance(res, list) and res else None
        return [(float(a) / 1000.0, float(b) / 1000.0) for a, b in (values or [])]

    def _bounds(self, samples, timestamps):
        if self.backend != "funasr":
            return light_audio.energy_segments(samples, self.sample_rate, timestamps)
        if os.path.isdir(self.vad_dir):
            try:
                bounds = self._vad_segments(samples)
            except Exception as exc:
                logging.warning("VAD 失败，使用有界整段识别: %s", exc)
            else:
                # A successful empty VAD result is silence, not a reason to retry.
                if not timestamps and len(bounds) > 1:
                    if self.loader == "lite":
                        merge_vad = self._model.merge
                    else:
                        from funasr.utils.vad_utils import merge_vad
                    merged = merge_vad([[round(a * 1000), round(b * 1000)] for a, b in bounds], 15000)
                    return [(a / 1000, b / 1000) for a, b in merged]
                return bounds
        return light_audio.energy_segments(samples, self.sample_rate, False)

    def _segment(self, start: float, end: float, raw: str) -> Dict:
        if self.loader == "lite":
            rich = self._model.postprocess(raw).strip()
        else:
            rich = rich_text(raw) if self.backend == "funasr" else light_audio.render(raw)
        return {
            "start": round(start, 3), "end": round(end, 3), "raw": raw,
            "text": _plain_text(rich), "text_rich": rich,
        }

    def transcribe(self, audio_path, language: str = "auto", use_itn: bool = True,
                   timestamps: bool = True) -> Dict:
        with self._gate.inference():
            self._ensure_loaded()
            return self._transcribe(audio_path, language, use_itn, timestamps)

    def _transcribe(self, audio_path, language: str, use_itn: bool, timestamps: bool) -> Dict:
        t0 = time.perf_counter()
        data = decode_audio(audio_path)
        duration = len(data) / self.sample_rate
        decoded = time.perf_counter()
        bounds = self._bounds(data, timestamps)
        segmented = time.perf_counter()
        segments = []
        inference = 0.0
        for start, end in bounds:
            begin = max(0, round(start * self.sample_rate))
            stop = min(len(data), round(end * self.sample_rate))
            if stop <= begin:
                continue
            before = time.perf_counter()
            raw = self._raw_text(data[begin:stop], language, use_itn)
            inference += time.perf_counter() - before
            if raw:
                segments.append(self._segment(begin / self.sample_rate, stop / self.sample_rate, raw))

        text = _join_text([s["text"] for s in segments])

        raws = [s.get("raw", "") for s in segments]
        languages = sorted({m for raw in raws for m in LANG_RE.findall(raw)})
        emotions = sorted({m for raw in raws for m in EMO_RE.findall(raw)})
        events = sorted({m for raw in raws for m in EVENT_RE.findall(raw)})

        elapsed = time.perf_counter() - t0
        timings = {"decode": decoded - t0, "vad": segmented - decoded, "inference": inference,
                   "postprocess": max(0.0, elapsed - (segmented - t0) - inference), "total": elapsed}
        return {
            "timing_ms": {key: round(value * 1000, 2) for key, value in timings.items()},
            "text": text,
            "text_rich": _join_text([s.get("text_rich", "") for s in segments]),
            "segments": segments if timestamps else [],
            "duration": round(duration, 3),
            "elapsed": round(elapsed, 3),
            "rtf": round(elapsed / duration, 3),
            "language": languages[0] if languages else (language or "auto"),
            "languages": languages,
            "emotion": emotions,
            "events": events,
            "backend": self.backend,
            "device": self.device,
            "model": os.path.basename(self.model_dir),
        }

    # ---------------- 输出格式 ----------------
    @staticmethod
    def to_srt(segments: List[Dict]) -> str:
        lines = []
        for i, seg in enumerate(segments, 1):
            lines.append(str(i))
            lines.append(f"{fmt_ts(seg['start'])} --> {fmt_ts(seg['end'])}")
            lines.append(seg["text"])
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def to_vtt(segments: List[Dict]) -> str:
        lines = ["WEBVTT", ""]
        for seg in segments:
            lines.append(f"{fmt_ts(seg['start'], '.')} --> {fmt_ts(seg['end'], '.')}")
            lines.append(seg["text"])
            lines.append("")
        return "\n".join(lines).strip() + "\n"


_engine: Optional[ASREngine] = None
_engine_lock = threading.Lock()


def get_engine() -> ASREngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = ASREngine()
    return _engine


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(json.dumps({"error": "usage: python -m app.engine <audio>"}, ensure_ascii=False))
        raise SystemExit(2)
    out = get_engine().transcribe(sys.argv[1])
    print(json.dumps(out, ensure_ascii=False, indent=2))
