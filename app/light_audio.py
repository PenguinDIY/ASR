"""ONNX 路径的轻量分段和标签后处理，不依赖 FunASR 或 torch。"""
from __future__ import annotations

import re

_TAG = re.compile(r"<\|([^|<>]+)\|>")
_EVENTS = {"BGM": "🎼", "Applause": "👏", "Laughter": "😀", "Cry": "😭", "Sneeze": "🤧", "Cough": "😷"}
_EMOTIONS = {"HAPPY": "😊", "SAD": "😔", "ANGRY": "😡", "FEARFUL": "😰", "DISGUSTED": "🤢", "SURPRISED": "😮"}


def render(raw: str) -> str:
    tags = _TAG.findall(raw)
    text = " ".join(_TAG.sub("", raw).replace("▁", " ").split())
    if "ja" in tags:
        # Some Japanese pieces carry SentencePiece word boundaries. Preserve
        # spaces inside embedded Latin phrases, not between Japanese tokens.
        text = re.sub(r"(?<=[ぁ-ヿ一-鿿]) +| +(?=[ぁ-ヿ一-鿿])", "", text)
    events = "".join(icon for tag, icon in _EVENTS.items() if tag in tags)
    emotion = next((_EMOTIONS[tag] for tag in tags if tag in _EMOTIONS), "")
    return events + text + emotion


def energy_segments(data, rate: int, split_silence: bool):
    """单声道浮点 PCM；20ms RMS 检测停顿，首尾留白，连续片段最长 30s。"""
    import numpy as np

    duration = len(data) / rate
    if not duration:
        return []
    spans = []
    if split_silence:
        frame = rate // 50
        frames = np.pad(data, (0, -len(data) % frame)).reshape(-1, frame)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        voiced = np.flatnonzero(rms >= max(0.002, float(np.percentile(rms, 95)) * 0.05))
        for group in np.split(voiced, np.flatnonzero(np.diff(voiced) > 25) + 1):
            if len(group) >= 3:
                start = max(0, int(group[0]) - 10) * frame / rate
                end = min(duration, (int(group[-1]) + 11) * frame / rate)
                spans.append((start, end))
    # 无边界时保留整段，仍限制单次模型输入，避免长音频耗尽内存。
    bounds = []
    for start, end in spans or [(0.0, duration)]:
        while end - start > 30:
            cut = min(start + 30, end - 1)
            bounds.append((start, cut))
            start = cut
        bounds.append((start, end))
    return bounds
