# -*- coding: utf-8 -*-
"""SenseVoiceSmall 推理封装（基于 FunASR）。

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

说明：
    SenseVoice 本身不输出时间戳，因此 `timestamps=True` 时用 fsmn-vad
    先切分音频，再逐段识别，得到真实的段级起止时间；关闭时整段一次识别，更快。
"""
from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
DEFAULT_VAD_DIR = os.path.join(ROOT, "models", "fsmn-vad")
OUT_DIR = os.path.join(ROOT, "outputs", "asr")
TMP_DIR = os.path.join(OUT_DIR, "tmp")

MODEL_DIR = os.environ.get("ASR_MODEL_DIR") or DEFAULT_MODEL_DIR
VAD_DIR = os.environ.get("ASR_VAD_DIR") or DEFAULT_VAD_DIR

LANG_RE = re.compile(r"<\|(zh|en|yue|ja|ko|nospeech)\|>")
EMO_RE = re.compile(r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|EMO_UNKNOWN)\|>")
EVENT_RE = re.compile(r"<\|(BGM|Speech|Applause|Laughter|Cry|Sneeze|Cough|Breath)\|>")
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


def probe_duration(path: str) -> float:
    """优先用 ffprobe，其次 soundfile，最后返回 0。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        import soundfile as sf
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return 0.0


def clean_text(raw: str) -> str:
    """去掉 SenseVoice 的富文本标签，保留标点（ITN 已处理）。"""
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    text = rich_transcription_postprocess(raw)
    text = EMOJI_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", text).strip()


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
        if out and re.search(r"[A-Za-z0-9]$", out) and re.match(r"[A-Za-z0-9]", part):
            out += " "
        out += part
    return re.sub(r"\s{2,}", " ", out).strip()


class ASREngine:
    """懒加载的 SenseVoice 推理单例。"""

    def __init__(self, model_dir: Optional[str] = None, vad_dir: Optional[str] = None,
                 device: Optional[str] = None):
        self.model_dir = model_dir or os.environ.get("ASR_MODEL_DIR") or MODEL_DIR
        self.vad_dir = vad_dir or os.environ.get("ASR_VAD_DIR") or VAD_DIR
        self.device = device or os.environ.get("ASR_DEVICE") or ""
        self.sample_rate = 16000
        self.load_seconds = 0.0
        self.startup_ms: Dict[str, int] = {}
        self._model = None
        self._vad_kwargs = None
        self._fallback_vad = None
        # Gradio 回调和 HTTP 请求在不同线程，共用同一个有运行时状态的模型。
        self._inference_lock = threading.Lock()

    # ---------------- 加载 ----------------
    def load(self):
        if self._model is not None:
            return self

        self.startup_ms.clear()
        if not os.path.isdir(self.model_dir):
            raise RuntimeError(
                f"SenseVoice 权重不存在: {self.model_dir}\n"
                f"请先运行 ASR\\scripts\\download-model.ps1"
            )

        t0 = time.perf_counter()
        import torch
        self.startup_ms["torch"] = round((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        from funasr import AutoModel
        self.startup_ms["funasr"] = round((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        if not self.device:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device_arg = self.device
        if device_arg.startswith("cuda") and not torch.cuda.is_available():
            device_arg = "cpu"
        self.device = device_arg
        self.startup_ms["device"] = round((time.perf_counter() - t0) * 1000)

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
        return self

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
        return self._model is not None

    # ---------------- 内部：识别 ----------------
    def _raw_text(self, audio_path: str, language: str, use_itn: bool) -> str:
        gen_kwargs = dict(
            input=audio_path,
            cache={},
            language=language or "auto",
            use_itn=bool(use_itn),
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        gen_kwargs = _filter_kwargs(self._model.generate, gen_kwargs)
        with self._inference_lock:
            res = self._model.generate(**gen_kwargs)
        items = res if isinstance(res, list) else [res]
        return " ".join(
            (item.get("text") or "") for item in items
            if isinstance(item, dict) and item.get("text")
        ).strip()

    def _decode_wav(self, src: str) -> str:
        """用 ffmpeg 统一解码为 16k 单声道 wav；失败则原样返回。"""
        os.makedirs(TMP_DIR, exist_ok=True)
        dst = os.path.join(TMP_DIR, f"{uuid.uuid4().hex[:8]}.wav")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                 "-ar", str(self.sample_rate), "-ac", "1", dst],
                check=True, capture_output=True, timeout=600,
            )
            return dst
        except (OSError, subprocess.SubprocessError):
            return src

    def _vad_segments(self, wav_path: str) -> List[Tuple[float, float]]:
        """返回 [(start_s, end_s), ...]，失败返回空列表。"""
        if not os.path.isdir(self.vad_dir):
            return []
        try:
            with self._inference_lock:
                if self._vad_kwargs is not None:
                    res = self._model.inference(
                        input=wav_path, model=self._model.vad_model,
                        kwargs=self._vad_kwargs.copy(), cache={},
                    )
                else:
                    res = self._load_fallback_vad().generate(input=wav_path, cache={})
            values = res[0].get("value") if isinstance(res, list) and res else None
            if not values:
                return []
            return [(float(a) / 1000.0, float(b) / 1000.0) for a, b in values]
        except Exception:
            return []

    def _segment_transcribe(self, wav_path: str, language: str,
                            use_itn: bool) -> List[Dict]:
        import soundfile as sf

        try:
            data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        except Exception:
            return []

        bounds = self._vad_segments(wav_path)
        if not bounds:
            return []

        segments: List[Dict] = []
        os.makedirs(TMP_DIR, exist_ok=True)
        for start, end in bounds:
            i0 = max(0, int(start * sr))
            i1 = min(len(data), int(end * sr))
            if i1 - i0 < int(0.1 * sr):
                continue
            chunk = os.path.join(TMP_DIR, f"chunk_{uuid.uuid4().hex[:8]}.wav")
            sf.write(chunk, data[i0:i1], sr)
            try:
                raw = self._raw_text(chunk, language, use_itn)
            finally:
                try:
                    os.remove(chunk)
                except OSError:
                    pass
            if not raw:
                continue
            segments.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "raw": raw,
                "text": clean_text(raw),
                "text_rich": rich_text(raw),
            })
        return segments

    # ---------------- 对外 ----------------
    def transcribe(self, audio_path: str, language: str = "auto",
                   use_itn: bool = True, timestamps: bool = True) -> Dict:
        self.load()
        duration = probe_duration(audio_path)
        t0 = time.time()
        work_path = audio_path
        decoded = None

        if timestamps:
            decoded = self._decode_wav(audio_path)
            work_path = decoded
            segments = self._segment_transcribe(work_path, language, use_itn)
        else:
            segments = []

        if not segments:
            raw = self._raw_text(audio_path, language, use_itn)
            segments = [{
                "start": 0.0,
                "end": duration,
                "raw": raw,
                "text": clean_text(raw) if raw else "",
                "text_rich": rich_text(raw) if raw else "",
            }] if raw else []

        if decoded and decoded != audio_path:
            try:
                os.remove(decoded)
            except OSError:
                pass

        elapsed = time.time() - t0

        text = _join_text([s["text"] for s in segments])
        rtf = (elapsed / duration) if duration > 0 else 0.0

        raws = [s.get("raw", "") for s in segments]
        languages = sorted({m for raw in raws for m in LANG_RE.findall(raw)})
        emotions = sorted({m for raw in raws for m in EMO_RE.findall(raw)})
        events = sorted({m for raw in raws for m in EVENT_RE.findall(raw)})

        return {
            "text": text,
            "text_rich": _join_text([s.get("text_rich", "") for s in segments]),
            "segments": segments if timestamps else [],
            "duration": round(duration, 3),
            "elapsed": round(elapsed, 3),
            "rtf": round(rtf, 3),
            "language": languages[0] if languages else (language or "auto"),
            "languages": languages,
            "emotion": emotions,
            "events": events,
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


def get_engine() -> ASREngine:
    global _engine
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
