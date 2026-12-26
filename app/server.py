# -*- coding: utf-8 -*-
"""FastAPI 服务：OpenAI 兼容转写接口 + 原生接口 + Gradio 界面。

启动：
    python -m app.server --port 50010
浏览器：
    http://127.0.0.1:50010/            -> 自动跳转 /ui
    http://127.0.0.1:50010/ui          -> Gradio 页面
    http://127.0.0.1:50010/docs        -> Swagger
"""
from __future__ import annotations

import time

# 从服务模块开始导入计时，包含 FastAPI、路由注册及启动器初始化。
START_TS = time.perf_counter()

import argparse
import asyncio
import importlib
import ipaddress
import os
import shutil
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse

from . import __version__
from .engine import BACKENDS, MODEL_DIR, OUT_DIR, get_engine
from .resources import ResourceBusy, ResourcePaused

STATE = {"ready": False, "error": "", "startup_ms": {"total": 0}}
LOCK = asyncio.Lock()  # 模型 generate 非线程安全，串行化请求


def _save_upload(upload: UploadFile) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = os.path.splitext(upload.filename or "")[1].lower() or ".wav"
    path = os.path.join(OUT_DIR, f"upload_{uuid.uuid4().hex[:8]}{suffix}")
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f, 1024 * 1024)
    return path


def _cleanup(path: str):
    try:
        os.remove(path)
    except OSError:
        pass


def _segments_payload(segments):
    return [
        {"id": i, "start": s["start"], "end": s["end"], "text": s["text"]}
        for i, s in enumerate(segments)
    ]


async def _build_ui_app():
    # 仅将导入移出事件循环。Gradio 5.4 构造队列锁时需要当前线程有事件循环。
    gr = await asyncio.to_thread(importlib.import_module, "gradio")
    from .ui import build_ui

    # 外层已挂到 /ui，子应用单独托管 Gradio 路由、队列和生命周期。
    return gr.mount_gradio_app(FastAPI(), build_ui(), path="/")


async def _lazy_ui(scope, receive, send):
    state = scope["app"].state
    async with state.ui_lock:
        if state.ui_app is None:
            try:
                ui = await _build_ui_app()
                await state.ui_stack.enter_async_context(ui.router.lifespan_context(ui))
            except Exception as exc:
                raise HTTPException(503, f"Gradio 界面加载失败：{exc}") from exc
            state.ui_app = ui
    await state.ui_app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    startup_ms = {"server": round((time.perf_counter() - START_TS) * 1000)}
    STATE.update(ready=False, error="", startup_ms=startup_ms)
    engine = get_engine()
    try:
        engine.load()
        STATE["ready"] = True
    except Exception as exc:  # 让 /health 能看到失败原因，而不是起不来
        STATE["error"] = f"{type(exc).__name__}: {exc}"
    startup_ms.update(engine.startup_ms)
    startup_ms["total"] = round((time.perf_counter() - START_TS) * 1000)
    async with AsyncExitStack() as stack:
        app.state.ui_lock = asyncio.Lock()
        app.state.ui_stack = stack
        app.state.ui_app = None
        yield


app = FastAPI(
    title="SenseVoiceSmall ASR",
    description="本地语音识别服务（SenseVoiceSmall，FunASR / ONNX Runtime）",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    engine = get_engine()
    return {
        "status": "ok" if STATE["ready"] else "loading" if not STATE["error"] else "error",
        "ready": STATE["ready"],
        "error": STATE["error"],
        "model": os.path.basename(engine.model_dir),
        "model_dir": engine.model_dir,
        "vad_dir": engine.vad_dir if engine.backend == "funasr" and os.path.isdir(engine.vad_dir) else None,
        "backend": engine.backend,
        "requested_backend": engine.requested_backend,
        "backend_error": engine.backend_error,
        "offload": engine.resource_status(),
        "device": engine.device,
        "version": __version__,
        "startup_ms": STATE["startup_ms"],
        "uptime_s": round(time.perf_counter() - START_TS, 1),
    }


def _control(request: Request, *, loading: bool, hold: bool = False):
    # 只认实际连接地址；不信任 Host、X-Forwarded-For 或浏览器的跨域请求。
    try:
        address = ipaddress.ip_address(request.client.host if request.client else "")
        local = address.is_loopback
    except ValueError:
        local = False
    if (not local or "origin" in request.headers
            or request.headers.getlist("x-soulmate-control") != ["1"]):
        raise HTTPException(403, "仅限本机控制请求")

    engine = get_engine()
    changed, status = False, 200
    error = ""
    if not STATE["ready"]:
        status, error = 503, STATE["error"] or "模型仍在加载"
    else:
        try:
            changed = engine.control(loading=loading, hold=hold)
        except ResourceBusy as exc:
            status, error = 409, str(exc)
        except Exception as exc:
            status, error = 500, f"{type(exc).__name__}: {exc}"
    result = {"ok": status == 200, "changed": changed, "offload": engine.resource_status()}
    if error:
        result["error"] = error
    return JSONResponse(result, status_code=status)


@app.post("/api/offload")
def offload(request: Request, hold: bool = False):
    return _control(request, loading=False, hold=hold)


@app.post("/api/load")
def load(request: Request):
    return _control(request, loading=True)


@app.get("/")
def index():
    return RedirectResponse("/ui")


@app.get("/api")
def api_index():
    return {
        "name": "SenseVoiceSmall ASR",
        "version": __version__,
        "ui": "/ui",
        "docs": "/docs",
        "endpoints": {
            "GET /health": "健康检查与模型状态",
            "POST /api/offload": "本机释放 GPU 资源，可选 hold=true 暂停自动回载",
            "POST /api/load": "本机恢复 GPU 资源，解除暂停",
            "POST /v1/audio/transcriptions": "OpenAI 兼容转写（file/model/language/response_format）",
            "POST /asr": "原生转写，可返回分段、语种、情感、事件",
            "GET /v1/models": "OpenAI 兼容模型列表",
        },
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": "sensevoice", "object": "model", "owned_by": "local"}],
    }


async def _transcribe_upload(upload: UploadFile, language: str, use_itn: bool,
                             timestamps: bool) -> dict:
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail=STATE["error"] or "模型仍在加载")
    path = _save_upload(upload)
    try:
        async with LOCK:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, lambda: get_engine().transcribe(
                    path, language=language, use_itn=use_itn, timestamps=timestamps
                )
            )
    except ResourcePaused as exc:
        raise HTTPException(503, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    finally:
        _cleanup(path)


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("sensevoice"),
    language: str = Form("auto"),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    prompt: str = Form(""),
):
    """OpenAI 兼容端点：任何 OpenAI SDK 改 base_url 即可调用。"""
    result = await _transcribe_upload(file, language, use_itn=True, timestamps=True)
    fmt = (response_format or "json").lower()

    if fmt == "text":
        return PlainTextResponse(result["text"])
    if fmt in ("srt", "vtt"):
        segs = result["segments"]
        if not segs:
            return PlainTextResponse("")
        conv = get_engine().to_srt if fmt == "srt" else get_engine().to_vtt
        return PlainTextResponse(conv(segs))
    if fmt in ("verbose_json", "verbose"):
        return JSONResponse({
            "task": "transcribe",
            "language": result["language"],
            "duration": result["duration"],
            "text": result["text"],
            "segments": _segments_payload(result["segments"]),
            "emotion": result["emotion"],
            "events": result["events"],
            "rtf": result["rtf"],
            "model": model,
        })
    return JSONResponse({"text": result["text"]})


@app.post("/asr")
async def asr(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    use_itn: bool = Form(True),
    timestamps: bool = Form(True),
    response_format: str = Form("json"),
):
    result = await _transcribe_upload(file, language, use_itn, timestamps)
    fmt = (response_format or "json").lower()
    if fmt == "text":
        return PlainTextResponse(result["text"])
    if fmt == "srt":
        return PlainTextResponse(get_engine().to_srt(result["segments"]))
    if fmt == "vtt":
        return PlainTextResponse(get_engine().to_vtt(result["segments"]))
    result["segments"] = _segments_payload(result["segments"])
    return JSONResponse(result)


app.mount("/ui", _lazy_ui)


def main():
    parser = argparse.ArgumentParser(description="SenseVoiceSmall ASR server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50010)
    parser.add_argument("--backend", choices=BACKENDS, help="默认读取 ASR_BACKEND 或使用 funasr")
    parser.add_argument("--device", default="", help="FunASR 使用 cuda:0 或 cpu，默认自动")
    parser.add_argument("--model-dir", default="", help=f"默认 {MODEL_DIR}")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    if args.backend:
        os.environ["ASR_BACKEND"] = args.backend
    if args.device:
        os.environ["ASR_DEVICE"] = args.device
    if args.model_dir:
        os.environ["ASR_MODEL_DIR"] = args.model_dir

    # 覆盖参数可能在模块导入后才生效，重置单例让 lifespan 重新加载
    from . import engine as engine_mod
    engine_mod._engine = None

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, proxy_headers=False)


if __name__ == "__main__":
    main()
