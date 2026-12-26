"""SenseVoiceSmall 单段离线推理；不依赖 FunASR、PyTorch 或外部解码器。"""
from __future__ import annotations

import wave
from itertools import groupby
from pathlib import Path

import numpy as np

_LANGUAGES = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
_MODELS = {"onnx_cpu": "model.onnx", "onnx_cuda": "model.onnx", "onnx_int8": "model.int8.onnx"}


def _read_cmvn(path: Path) -> np.ndarray:
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = {}
    for header, values in zip(lines, lines[1:]):
        if header[0] in ("<AddShift>", "<Rescale>") and values[0] == "<LearnRateCoef>":
            stats[header[0]] = values[3:-1]
    cmvn = np.array([stats.get("<AddShift>", []), stats.get("<Rescale>", [])], dtype=np.float32)
    if cmvn.shape != (2, 560) or not np.isfinite(cmvn).all():
        raise ValueError(f"无效的 SenseVoiceSmall CMVN 数据: {path}")
    return cmvn


def _mel_filters() -> np.ndarray:
    # Kaldi 在 mel 域构造三角窗，512 点 FFT 的 Nyquist bin 权重为 0。
    def mel(hz):
        return 1127.0 * np.log1p(hz / 700.0)

    edges = np.linspace(mel(20), mel(8000), 82)
    bins = mel(np.arange(257)[:, None] * (16000 / 512))
    distance = (bins - edges[1:-1]) / (edges[1] - edges[0])
    return np.maximum(0, 1 - np.abs(distance)).astype(np.float32)


_MEL = _mel_filters()
_HAMMING = np.hamming(400).astype(np.float32)


def _features(pcm: np.ndarray, cmvn: np.ndarray) -> np.ndarray:
    """PCM16 幅值 → Kaldi log fbank → LFR 7:6 → CMVN。"""
    if not pcm.size:
        raise ValueError("WAV 音频为空")
    if pcm.size < 400:
        pcm = np.pad(pcm, (0, 400 - pcm.size))
    # 25 ms 窗、10 ms 步长；离线推理关闭 dither，重复请求得到相同特征。
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 400)[::160].astype(np.float32)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 1 - 0.97
    power = np.abs(np.fft.rfft(frames * _HAMMING, n=512)) ** 2
    fbank = np.log(np.maximum(power.astype(np.float32) @ _MEL, np.finfo(np.float32).eps))
    # 每 6 帧取一个中心，首尾复制边界帧，不丢弃不足 7 帧的末尾。
    indices = np.arange(0, len(fbank), 6)[:, None] + np.arange(-3, 4)
    lfr = fbank[indices.clip(0, len(fbank) - 1)].reshape(-1, 560)
    return (lfr + cmvn[0]) * cmvn[1]


def _ctc_ids(ids) -> list[int]:
    # 先合并连续相同 token 再去 blank；a, blank, a 应输出两个 a。
    return [int(token) for token, _ in groupby(ids) if token != 0]


def _session(path: Path, cuda: bool):
    import onnxruntime as ort

    provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"ONNX Runtime 未提供 {provider}")
    if cuda and hasattr(ort, "preload_dlls"):
        # ORT 1.21+ 可从本地 torch/lib 加载 CUDA 和 cuDNN，无需 import torch。
        ort.preload_dlls()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=[provider])
    # ORT 在 CUDA DLL 或驱动缺失时可能静默创建 CPU 会话。
    if provider not in session.get_providers():
        raise RuntimeError(f"ONNX Runtime 无法启用 {provider}，请检查驱动及 CUDA/cuDNN 依赖")
    session.disable_fallback()
    return session


class OnnxBackend:
    def __init__(self, model_dir: str, backend: str):
        if backend not in _MODELS:
            raise ValueError(f"不支持的 ONNX 后端: {backend}")
        root = Path(model_dir)
        path = root / "onnx" / _MODELS[backend]
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path}，请先运行 scripts/export_onnx.py --model-dir \"{root}\"")
        import sentencepiece as spm

        self.device = "cuda:0" if backend == "onnx_cuda" else "cpu"
        self._cmvn = _read_cmvn(root / "am.mvn")
        self._tokenizer = spm.SentencePieceProcessor(model_file=str(root / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
        self._session = _session(path, backend == "onnx_cuda")

    def recognize(self, wav_path: str, language: str, use_itn: bool) -> str:
        """读取单声道 16 kHz PCM16 WAV；返回未后处理的含标签文本。"""
        if language not in _LANGUAGES:
            raise ValueError(f"不支持的 SenseVoice 语言: {language}")
        with wave.open(str(wav_path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError("需要 16 kHz 单声道 PCM16 WAV")
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        return self._recognize_pcm(pcm, language, use_itn)

    def recognize_samples(self, samples, language: str, use_itn: bool) -> str:
        """Use an in-memory 16 kHz mono slice with the original PCM16 scaling."""
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype(np.int16)
        return self._recognize_pcm(pcm, language, use_itn)

    def _recognize_pcm(self, pcm, language, use_itn):
        if language not in _LANGUAGES:
            raise ValueError(f"不支持的 SenseVoice 语言: {language}")
        features = _features(pcm, self._cmvn)
        logits, lengths = self._session.run(["ctc_logits", "encoder_out_lens"], {
            "speech": features[None, :, :],
            "speech_lengths": np.array([len(features)], np.int32),
            "language": np.array([_LANGUAGES[language]], np.int32),
            "textnorm": np.array([14 if use_itn else 15], np.int32),
        })
        ids = _ctc_ids(logits[0, :int(lengths[0])].argmax(axis=-1))
        return self._tokenizer.decode(ids)
