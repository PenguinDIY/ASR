# -*- coding: utf-8 -*-
"""下载 / 校验 SenseVoiceSmall 与 fsmn-vad 权重到 <BASE>\\models。

用法（在 asr venv 下）：
    python scripts\\download-model.py
"""
from __future__ import annotations

import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(BASE, "models")

TARGETS = [
    ("iic/SenseVoiceSmall", "SenseVoiceSmall", "model.pt", 800 * 1024 * 1024),
    ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "fsmn-vad", "model.pt", 1 * 1024 * 1024),
]


def main() -> int:
    from modelscope import snapshot_download

    tmp = os.path.join(MODELS, "_ms_cache")
    ok = True
    for model_id, folder, key_file, min_size in TARGETS:
        target = os.path.join(MODELS, folder)
        key_path = os.path.join(target, key_file)
        if os.path.isfile(key_path) and os.path.getsize(key_path) >= min_size:
            print(f"[skip] {folder} 已存在（{os.path.getsize(key_path)/2**20:.0f} MB）")
            continue

        print(f"[download] {model_id}")
        path = snapshot_download(model_id, cache_dir=tmp)
        if os.path.isdir(target):
            shutil.rmtree(target)
        shutil.move(path, target)

        if not (os.path.isfile(key_path) and os.path.getsize(key_path) >= min_size):
            print(f"[error] {folder} 校验失败：{key_path}")
            ok = False
        else:
            print(f"[ok] {folder} -> {target}（{os.path.getsize(key_path)/2**20:.0f} MB）")

    try:
        shutil.rmtree(tmp)
    except OSError:
        pass

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
