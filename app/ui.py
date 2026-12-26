# -*- coding: utf-8 -*-
"""Gradio 界面：上传/录音 -> 转写 -> 文本 + 分段 + SRT。"""
from __future__ import annotations

import os

import gradio as gr

from .engine import MODEL_DIR, get_engine

LANGS = [
    ("自动检测", "auto"),
    ("中文", "zh"),
    ("英语", "en"),
    ("粤语", "yue"),
    ("日语", "ja"),
    ("韩语", "ko"),
]


def _examples():
    ex_dir = os.path.join(MODEL_DIR, "example")
    if not os.path.isdir(ex_dir):
        return []
    return [[os.path.join(ex_dir, f)] for f in sorted(os.listdir(ex_dir))
            if f.lower().endswith((".mp3", ".wav", ".flac", ".m4a"))]


def transcribe(audio_path: str, language: str, use_itn: bool, timestamps: bool):
    if not audio_path:
        return "", "", "请先上传或录制音频。"
    try:
        res = get_engine().transcribe(
            audio_path, language=language, use_itn=use_itn, timestamps=timestamps
        )
    except Exception as exc:
        return "", "", f"转写失败：{type(exc).__name__}: {exc}"

    rows = ["| # | 开始 | 结束 | 文本 |", "|---|---|---|---|"]
    for i, seg in enumerate(res["segments"], 1):
        rows.append(f"| {i} | {seg['start']:.2f}s | {seg['end']:.2f}s | {seg['text']} |")

    meta = (
        f"**耗时** {res['elapsed']:.2f}s ｜ **音频** {res['duration']:.2f}s ｜ "
        f"**RTF** {res['rtf']:.3f} ｜ **语种** {res['language']} ｜ "
        f"**后端** {res['backend']} ｜ **设备** {res['device']}"
    )
    if res["emotion"]:
        meta += f" ｜ **情感** {', '.join(res['emotion'])}"
    if res["events"]:
        meta += f" ｜ **事件** {', '.join(res['events'])}"
    return res["text"], "\n".join(rows) if res["segments"] else "（未返回分段）", meta


def build_ui():
    with gr.Blocks(title="SenseVoiceSmall 本地语音识别") as demo:
        gr.Markdown(
            "# 🎙️ SenseVoiceSmall 本地语音识别\n"
            f"当前后端：`{get_engine().backend}` ｜ 中 / 英 / 粤 / 日 / 韩 ｜ 本地推理，音频不出本机\n\n"
            "HTTP API：`POST /v1/audio/transcriptions`（OpenAI 兼容）、`POST /asr`；"
            "接口文档 `/docs`。"
        )
        with gr.Row():
            with gr.Column(scale=3):
                audio_in = gr.Audio(
                    label="音频（上传或麦克风录制）", type="filepath",
                    sources=["upload", "microphone"],
                )
                with gr.Row():
                    lang = gr.Dropdown(
                        choices=LANGS, value="auto", label="语种", scale=2
                    )
                    use_itn = gr.Checkbox(value=True, label="标点/数字规整 (ITN)")
                    ts = gr.Checkbox(value=True, label="返回分段")
                btn = gr.Button("开始转写", variant="primary")
                examples = _examples()
                if examples:
                    gr.Examples(examples=examples, inputs=[audio_in], label="示例音频")
            with gr.Column(scale=4):
                text_out = gr.Textbox(label="转写文本", lines=8, show_copy_button=True)
                seg_out = gr.Markdown(label="分段")
                meta_out = gr.Markdown()

        btn.click(transcribe, [audio_in, lang, use_itn, ts], [text_out, seg_out, meta_out])
        audio_in.change(transcribe, [audio_in, lang, use_itn, ts], [text_out, seg_out, meta_out])
    return demo
