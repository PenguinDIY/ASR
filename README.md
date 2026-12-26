# SenseVoiceSmall 本地语音识别（FunASR / ONNX Runtime）

> 仓库：<https://github.com/PenguinDIY/ASR> ｜ 许可证：MIT（权重另见文末）

阿里通义实验室 **SenseVoiceSmall**（多语言 ASR + 语种/情感/事件识别）的本地部署层，基于 [FunASR](https://github.com/modelscope/FunASR)（MIT）推理框架，Windows + RTX 5060 8GB 实测可用。

- 模型：`iic/SenseVoiceSmall`（约 0.9 GB）
- 语言：中文、英语、粤语、日语、韩语，自动语种检测
- 输出：文本（含标点/ITN）、分段、语种、情感、声学事件
- 接口：OpenAI 兼容 `POST /v1/audio/transcriptions` + 原生 `POST /asr` + Gradio 页面

## FunASR 实测指标（本机 RTX 5060 8GB）

| 指标 | 数值 |
|---|---|
| 模型加载 | 约 5–11 s（首次含初始化，之后常驻） |
| 推理 RTF | **0.016**（70 s 长音频，含 VAD 分段）/ 0.02–0.06（短句纯识别） |
| 峰值显存 | **0.92 GB** |
| 5 条示例（29.8 s 音频）总耗时 | 0.92 s |
| 70 s 音频（4 段）总耗时 | 1.12 s |

> `timestamps=true` 返回 VAD 分段，`false` 时合并相邻语段并只返回整段文本。FunASR 对一次请求只做一次 VAD，再对内存切片直接推理。

## 目录结构

```
C:\projects\voice\
├─ ASR\                          # 本项目
│  ├─ app\
│  │  ├─ engine.py               # SenseVoice 封装（加载/推理/VAD 分段/SRT）
│  │  ├─ server.py               # FastAPI：OpenAI 兼容 + 原生接口
│  │  └─ ui.py                   # Gradio 界面
│  ├─ scripts\
│  │  ├─ start-asr.ps1 / .bat    # 启动器
│  │  ├─ download-model.ps1/.py  # 下载/校验权重
│  │  └─ test-asr.py             # 冒烟测试（5 语种示例）
│  ├─ requirements.txt
│  └─ README.md
├─ models\SenseVoiceSmall\       # 权重（893 MB）
├─ models\fsmn-vad\              # VAD 权重（1.6 MB，长音频切分）
├─ tools\venvs\asr\              # 独立 venv（复用宿主 torch/gradio）
└─ outputs\asr\                  # 上传缓存（请求结束自动删除）
```

> `tools\venvs\asr` 是 Python 环境目录（小写），与项目目录 `ASR` 是两回事；Windows 路径大小写不敏感，但建议统一按本文写作 `ASR\`。

## 快速开始

```powershell
# 启动（模型已就绪）
C:\projects\voice\ASR\scripts\start-asr.bat
# 或
powershell -NoProfile -ExecutionPolicy Bypass -File C:\projects\voice\ASR\scripts\start-asr.ps1 -Port 50010
```

打开：

- 界面：<http://127.0.0.1:50010/>（或 `/ui`）
- Swagger：<http://127.0.0.1:50010/docs>
- 健康检查：<http://127.0.0.1:50010/health>

以 `/health` 返回 `ready: true` 为准。`startup_ms.total` 是从服务模块开始导入到模型初始化和预热结束的毫秒数（失败时也返回）。分项为 `server`、`torch`、`funasr`、`device`、`model` 和可选的 `warmup`，其中 `model` 包含内置 VAD。

### FunASR 轻量加载

默认后端仍为 `funasr`，不转换 ONNX、不量化。对本地标准 SenseVoiceSmall 和 FSMN-VAD，使用已安装的 FunASR 1.4.29，在进程专用临时目录中仅载入推理依赖，保留原模型、特征提取和后处理实现，不改动安装目录或替换全局 FunASR 包。只从可信环境及可信模型目录加载。权重使用 `mmap`、`meta` 和 `assign=True` 严格加载，保留检查点精度。CUDA 默认用一秒静音预热重采样、VAD 和主模型，不使用个人录音。

`/health.loader` 显示 `lite`、`auto_model` 或 `onnxruntime`。版本、配置、临时目录权限或检查点不兼容时会尝试标准 AutoModel，并在 `loader_error` 给出原因。设置 `ASR_FUNASR_LITE=0` 可使用标准加载路径，`ASR_WARMUP=0` 可关闭轻量路径的 CUDA 预热；修改后重启服务。标准路径仍保留内存转写优化。

仅调用 API 不加载 Gradio；首次访问 `/` 或 `/ui` 才初始化界面，耗时不计入启动时间。时间戳分段复用已加载的 VAD，只有旧版 FunASR 未暴露所需接口时才另行加载。未配置 VAD 或检测出错时按最长 30 秒分块转写；成功检测为静音时返回空结果。

上传文件直接从 FastAPI 提供的文件对象读取，SoundFile 解码并按需混音、重采样到 16 kHz；不支持的格式回退到 ffmpeg 管道，不额外创建上传副本或分段 WAV。`/asr` 和 OpenAI 兼容的 `verbose_json` 返回 `timing_ms`（解码、分段、推理、后处理、总计），不含网络、排队和模型换入时间。时长和 RTF 按解码采样数计算。

## 选择推理后端

默认使用 FunASR。ONNX 需另备 ONNX Runtime、SentencePiece 和导出权重，详见 [ONNX 部署与导出](ONNX.md)。无需改 API 请求或 Gradio 操作。

```powershell
# 以下任选一种；-Backend / --backend 优先于 ASR_BACKEND
.\scripts\start-asr.ps1 -Backend onnx_cpu
..\tools\venvs\asr\Scripts\python.exe -m app.server --backend onnx_int8
```

| `ASR_BACKEND` | 运行设备 | 模型 |
|---|---|---|
| `funasr` | `ASR_DEVICE` 或自动检测 | 原始 SenseVoiceSmall + 可选 fsmn-vad |
| `onnx_cpu` | CPU | `onnx/model.onnx` |
| `onnx_int8` | CPU | `onnx/model.int8.onnx` |
| `onnx_cuda` | CUDA:0 | `onnx/model.onnx`，需要 CUDAExecutionProvider |

- ONNX 的设备由后端名决定。启动时 ONNX 加载失败会尝试 FunASR；`onnx_cpu` / `onnx_int8` 回退也固定在 CPU。`/health` 的 `requested_backend`、`backend` 和 `backend_error` 分别表示选择、实际后端、回退原因；启动失败另见 `error`。ONNX 的 `startup_ms.onnx` 是导入和创建会话时间，成功时也计为 `model`，勿相加。
- ONNX 推理不依赖 torch/FunASR。使用相同的内存解码流程（变采样率需 SciPy），在内存中转换为 PCM16 幅值。`timestamps=true` 使用 20 ms 能量帧与约 0.5 s 停顿切分，并在语音两端留约 0.2 s；嘈杂环境、低音量和呼吸停顿的边界可能与 fsmn-vad 不同。连续音频最多每 30 s 切一次，即使 `timestamps=false` 也限制模型输入并仅合并文本，不返回分段。
- `language`、`use_itn` 仍传给模型；从原始标签提取语言、情感、事件，保留模型标点与数字。ONNX 使用轻量标签清理和表情映射，`text_rich` 的表情合并、空格等可能与 FunASR 有差异。

## HTTP API

### 本机显存控制

仅允许回环地址、无 `Origin` 且带 `X-SoulMate-Control: 1` 的 POST。勿将这两个路由经反向代理暴露给远端；此请求头不是身份凭证。

```powershell
$headers = @{ 'X-SoulMate-Control' = '1' }
Invoke-RestMethod -Method Post -Headers $headers http://127.0.0.1:50010/api/offload
Invoke-RestMethod -Method Post -Headers $headers http://127.0.0.1:50010/api/load
```

- `POST /api/offload` 将 FunASR 主模型、内置及已加载的备用 VAD 搬到 CPU，或销毁 ONNX CUDA 会话；下次推理按需恢复。加 `?hold=true` 可暂停自动恢复，转写请求返回 503；`?hold=false` 解除暂停且保持卸载。`POST /api/load` 立即恢复原设备并解除暂停。固定 CPU 后端不会转 GPU 或暂停。
- 控制响应含 `ok`、`changed`、`offload`。重复操作返回 `changed=false`。推理（包括 Gradio）或设备切换进行中，控制请求立即返回 409；不符合本机检查则为 403。
- `GET /health` 的 `ready` 表示服务初始化成功；`offload.enabled` 表示支持 GPU 换出，`loaded` 表示模型在目标设备上，`paused` 表示暂停，另有 `state`、`active_requests`、`device`、`target_device`。`torch_vram_allocated_mb` 和 `torch_vram_reserved_mb` 仅统计本进程 PyTorch 分配器，不含 ONNX Runtime 与驱动的显存，不能据此判断 CUDA 会话是否存在。

### OpenAI 兼容

```bash
curl -X POST http://127.0.0.1:50010/v1/audio/transcriptions ^
  -F "file=@C:\path\audio.mp3" ^
  -F "model=sensevoice" ^
  -F "language=auto" ^
  -F "response_format=json"
# -> {"text":"..."}
```

`response_format` 支持 `json` / `text` / `srt` / `vtt` / `verbose_json`。任何 OpenAI SDK 改 `base_url` 即可：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:50010/v1", api_key="not-needed")
print(client.audio.transcriptions.create(
    model="sensevoice", file=open(r"C:\path\audio.wav", "rb")).text)
```

### 原生接口（含分段/情感/事件）

```bash
curl -X POST http://127.0.0.1:50010/asr ^
  -F "file=@C:\path\audio.wav" ^
  -F "language=auto" ^
  -F "use_itn=true" ^
  -F "timestamps=true"
```

返回：

```json
{
  "text": "开饭时间早上9点至下午5点。",
  "segments": [{"id": 0, "start": 0.0, "end": 5.62, "text": "开饭时间早上9点至下午5点。"}],
  "language": "zh",
  "emotion": ["NEUTRAL"],
  "events": ["Speech"],
  "duration": 5.62,
  "elapsed": 0.11,
  "rtf": 0.02
}
```

### Python 进程内调用

```python
import sys
sys.path.insert(0, r"C:\projects\voice\ASR")
from app.engine import get_engine

res = get_engine().transcribe(r"C:\path\audio.mp3", language="auto")
print(res["text"])
```

## 环境

| 项 | 值 |
|---|---|
| Python | `tools\venvs\asr`（基于宿主 3.10.22，`--system-site-packages`） |
| torch | 2.8.0+cu128（复用宿主，含 sm_120） |
| funasr | 1.4.29 |
| numpy | 1.26.4（与宿主一致，避免 matplotlib 冲突） |
| ffmpeg | `tools\ffmpeg\bin`（mp3/m4a 解码） |

环境变量（启动脚本已处理大部分）：

| 变量 | 作用 | 默认 |
|---|---|---|
| `ASR_MODEL_DIR` | 模型目录 | `<BASE>\models\SenseVoiceSmall` |
| `ASR_VAD_DIR` | VAD 目录 | `<BASE>\models\fsmn-vad` |
| `ASR_BACKEND` | `funasr` / `onnx_cpu` / `onnx_cuda` / `onnx_int8` | `funasr` |
| `ASR_DEVICE` | FunASR 的 `cuda:0` / `cpu` | 自动 |
| `ASR_PY` | python.exe | `tools\venvs\asr\Scripts\python.exe` |

## 重新安装 / 换机

```powershell
# 1. 创建隔离环境（复用宿主 torch/gradio，不重复下载 2.5 GB）
C:\projects\voice\tools\miniconda3\envs\cosyvoice\python.exe -m venv --system-site-packages C:\projects\voice\tools\venvs\asr

# 2. 安装 funasr
$env:NO_PROXY='*'
C:\projects\voice\tools\venvs\asr\Scripts\python.exe -m pip install -r C:\projects\voice\ASR\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 下载权重
C:\projects\voice\ASR\scripts\download-model.ps1
```

## 冒烟测试

```powershell
$env:Path = "C:\projects\voice\tools\ffmpeg\bin;$env:Path"
C:\projects\voice\tools\venvs\asr\Scripts\python.exe C:\projects\voice\ASR\scripts\test-asr.py
```

在 `ASR` 目录运行回归测试（无需启动服务）。默认使用模拟模型；设置 `ASR_TEST_CPU=1` 后还会用本地权重及五语种示例验证分段、字幕和 Gradio 上传与队列转写。

```powershell
$env:Path = "$(Resolve-Path ..\tools\ffmpeg\bin);$env:Path"
$env:ASR_TEST_CPU = '1'
..\tools\venvs\asr\Scripts\python.exe -B -m unittest discover -s tests -v
```

## 已知问题

**1. 首次请求超时 / 503**
服务启动期间可能尚未监听。等 `/health` 里 `"ready": true` 再请求；模型加载失败时查看 `error`，此时转写接口返回 503。

**2. mp3/m4a 解码失败**
启动脚本会把 `tools\ffmpeg\bin` 加到 PATH；手动调用时也要加，否则 torchaudio 找不到 ffmpeg（`Couldn't find ffmpeg` 警告）。

**3. 长音频**
已启用 `fsmn-vad`（`max_single_segment_time=30000`）+ 逐段识别，小时级音频可直接喂，接口一次返回全部分段。内存占用随时长增长，超长文件建议先切分。

**4. 与 TTS 同时跑**
两个服务独立进程、独立端口（TTS 50000 / ASR 50010），显存合计约 2.6 GB，8 GB 卡足够。可用 `-Device cpu` 切 CPU（RTF 约 0.1–0.3）。

**5. 系统代理**
本机系统代理 `127.0.0.1:7897` 若未启动会导致 pip/modelscope 卡住；启动脚本已设 `NO_PROXY=*`，手动安装依赖时也要设。

**6. 同一音频偶发个别字不同**
GPU 推理存在极少数非确定性（CTC 近边界翻转），连续识别同一文件可能出现「开饭时间 / 开放时间」这类一字之差；属模型特性，不是服务 bug。需要完全可复现时可用 `-Device cpu`。

## 许可

- FunASR 代码：MIT（Copyright © 2025 FunASR）
- SenseVoice 代码：MIT
- SenseVoiceSmall 权重：FunASR Model License v1.1（免费使用/修改/分享/商用，需注明出处并保留模型名称）

本项目代码为本目录下的 `app\` 与 `scripts\`，可自行修改、分发。
