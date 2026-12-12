# -*- coding: utf-8 -*-
"""冒烟测试：逐条转写 SenseVoiceSmall 自带示例，打印文本、耗时、RTF、显存。"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

ASR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ASR)

from app.engine import get_engine  # noqa: E402

MODEL_DIR = os.environ.get("ASR_MODEL_DIR") or os.path.join(
    os.path.dirname(ASR), "models", "SenseVoiceSmall")


def main() -> int:
    examples = sorted(glob.glob(os.path.join(MODEL_DIR, "example", "*.mp3")) +
                      glob.glob(os.path.join(MODEL_DIR, "example", "*.wav")))
    if not examples:
        raise SystemExit(f"没有找到示例音频，检查目录：{MODEL_DIR}\\example")

    engine = get_engine()
    t0 = time.time()
    engine.load()
    print(f"model loaded in {time.time()-t0:.2f}s on {engine.device}")

    total_audio = total_wall = 0.0
    for path in examples:
        res = engine.transcribe(path, language="auto", use_itn=True)
        total_audio += res["duration"]
        total_wall += res["elapsed"]
        print(f"\n[{os.path.basename(path)}] {res['duration']:.2f}s audio, "
              f"{res['elapsed']:.2f}s wall, rtf {res['rtf']:.3f}, "
              f"lang {res['language']}, emotion {','.join(res['emotion']) or '-'}")
        print(res["text"])

    if total_audio > 0:
        print(f"\nTOTAL: {total_audio:.2f}s audio, {total_wall:.2f}s wall, "
              f"rtf {total_wall/total_audio:.3f}")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
