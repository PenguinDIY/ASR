<#
.SYNOPSIS
    下载 SenseVoiceSmall 与 fsmn-vad 权重到 models\。
#>
param(
    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Asr  = Split-Path -Parent $Here
$Base = Split-Path -Parent $Asr

if (-not $Python) {
    foreach ($c in @(
        (Join-Path $Base 'tools\venvs\asr\Scripts\python.exe'),
        (Join-Path $Base 'tools\miniconda3\envs\cosyvoice\python.exe')
    )) {
        if (Test-Path $c) { $Python = $c; break }
    }
}
if (-not $Python -or -not (Test-Path $Python)) { throw '找不到 python.exe，请用 -Python 指定。' }

$env:NO_PROXY = '*'
& $Python (Join-Path $Here 'download-model.py')
exit $LASTEXITCODE
