<#
.SYNOPSIS
    SenseVoiceSmall 本地语音识别服务启动器（FunASR / ONNX Runtime）

.DESCRIPTION
    自动定位 ASR venv、模型目录与 ffmpeg，默认监听 127.0.0.1:50010。
    目录布局假设：

        <BASE>\
        ├─ ASR\                    本目录
        ├─ models\SenseVoiceSmall\
        ├─ models\fsmn-vad\
        └─ tools\
           ├─ venvs\asr\Scripts\python.exe
           └─ ffmpeg\bin\

.PARAMETER Port
    监听端口，默认 50010。

.PARAMETER Device
    FunASR 使用 cuda:0 或 cpu，默认自动检测。

.PARAMETER Backend
    funasr（默认）、onnx_cpu、onnx_cuda 或 onnx_int8。未指定时读取 ASR_BACKEND。

.PARAMETER ModelDir
    模型目录，默认 <BASE>\models\SenseVoiceSmall。

.EXAMPLE
    .\start-asr.ps1
    .\start-asr.ps1 -Port 50011 -Device cpu
#>
param(
    [int]$Port = 50010,
    [string]$HostAddress = '127.0.0.1',
    [string]$Device = '',
    [string]$ModelDir = '',
    [ValidateSet('funasr', 'onnx_cpu', 'onnx_cuda', 'onnx_int8')]
    [string]$Backend = $(if ($env:ASR_BACKEND) { $env:ASR_BACKEND } else { 'funasr' })
)

$ErrorActionPreference = 'Stop'

$Here = $PSScriptRoot                       # ...\ASR\scripts
$Asr  = Split-Path -Parent $Here            # ...\ASR
$Base = Split-Path -Parent $Asr             # ...\voice

# ---- Python ----
$Py = $env:ASR_PY
if (-not $Py) {
    foreach ($c in @(
        (Join-Path $Base 'tools\venvs\asr\Scripts\python.exe'),
        (Join-Path $Base 'tools\miniconda3\envs\cosyvoice\python.exe')
    )) {
        if (Test-Path $c) { $Py = $c; break }
    }
}
if (-not $Py -or -not (Test-Path $Py)) {
    throw "找不到 python.exe。请先按 README 创建 tools\venvs\asr 并安装 funasr。"
}

# ---- 模型 ----
if (-not $ModelDir) { $ModelDir = $env:ASR_MODEL_DIR }
if (-not $ModelDir) { $ModelDir = Join-Path $Base 'models\SenseVoiceSmall' }
if (-not (Test-Path $ModelDir)) {
    throw "找不到模型目录：$ModelDir`n请先运行 scripts\download-model.ps1"
}

# ---- ffmpeg（mp3/m4a 解码）----
$FFmpegBin = $env:ASR_FFMPEG
if (-not $FFmpegBin) {
    $cand = Join-Path $Base 'tools\ffmpeg\bin'
    if (Test-Path $cand) { $FFmpegBin = $cand }
}
if ($FFmpegBin -and (Test-Path $FFmpegBin)) {
    $env:Path = "$FFmpegBin;$env:Path"
} else {
    Write-Host 'warn: 未找到 ffmpeg（mp3 等压缩格式可能解码失败）' -ForegroundColor Yellow
}

$env:PYTHONIOENCODING         = 'utf-8'
$env:PYTHONUTF8               = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:NO_PROXY                 = '*'
if ($Device)   { $env:ASR_DEVICE = $Device }
if ($ModelDir) { $env:ASR_MODEL_DIR = $ModelDir }

Write-Host "python : $Py"
Write-Host "asr    : $Asr"
Write-Host "model  : $ModelDir"
Write-Host "ffmpeg : $(if ($FFmpegBin) { $FFmpegBin } else { '(未找到)' })"
Write-Host "backend: $Backend"
if ($Backend -eq 'funasr') {
    Write-Host "device : $(if ($env:ASR_DEVICE) { $env:ASR_DEVICE } else { 'auto' })"
}
Write-Host "url    : http://$HostAddress`:$Port"
Write-Host "stop   : Ctrl+C"
Write-Host ''

Set-Location $Asr
$asrArgs = @('-m', 'app.server', '--host', $HostAddress, '--port', "$Port", '--log-level', 'info', '--backend', $Backend.ToLowerInvariant())
if ($Device)   { $asrArgs += @('--device', $Device) }
if ($ModelDir) { $asrArgs += @('--model-dir', $ModelDir) }
& $Py @asrArgs
