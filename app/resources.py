"""ASR 资源操作：不在检查状态或使用 ONNX 时导入 torch。"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager


class ResourceBusy(RuntimeError):
    pass


class ResourcePaused(RuntimeError):
    pass


class RequestGate:
    """HTTP 和 Gradio 共用：推理串行，控制不排队，健康检查不等待模型。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.active_requests = 0
        self.transition = ""
        self.paused = False

    @contextmanager
    def inference(self):
        with self._lock:
            if self.paused:
                raise ResourcePaused("ASR 已暂停，请先通过 /api/load 恢复")
            self.active_requests = 1
            try:
                yield
            finally:
                self.active_requests = 0

    @contextmanager
    def control(self, loading: bool):
        if not self._lock.acquire(blocking=False):
            raise ResourceBusy("ASR 正在推理或切换设备")
        try:
            self.transition = "loading" if loading else "offloading"
            yield
        finally:
            self.transition = ""
            self._lock.release()


def torch_memory(device: str) -> dict:
    allocated = reserved = 0
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if device.startswith("cuda") and cuda is not None and cuda.is_initialized():
        allocated = cuda.memory_allocated(device)
        reserved = cuda.memory_reserved(device)
    return {
        "torch_vram_allocated_mb": round(allocated / 1024**2, 2),
        "torch_vram_reserved_mb": round(reserved / 1024**2, 2),
    }


def move_funasr(model, fallback_vad, vad_kwargs, device: str):
    """同步实际权重和运行配置（FunASR 1.4 每次 generate 会恢复配置快照）。"""
    for wrapper in (model, fallback_vad):
        if wrapper is None:
            continue
        wrapper.model.to(device)
        if getattr(wrapper, "vad_model", None) is not None:
            wrapper.vad_model.to(device)
        baseline = getattr(wrapper, "_base_kwargs_map", None)
        for key in ("kwargs", "vad_kwargs"):
            for config in (getattr(wrapper, key, None),
                           baseline.get(key) if isinstance(baseline, dict) else None):
                if isinstance(config, dict):
                    config["device"] = device
    if vad_kwargs is not None:
        vad_kwargs["device"] = device
