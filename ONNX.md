# SenseVoiceSmall 离线 ONNX 后端

以下命令从 ASR 仓库根目录运行。导出、量化、验证都只使用 CPU，无需联网或启动服务。

```powershell
$py = '..\tools\venvs\asr\Scripts\python.exe'
& $py -B scripts/export_onnx.py
```

默认模型目录为 `../models/SenseVoiceSmall/`，可通过 `ASR_MODEL_DIR` 或优先级更高的 `--model-dir` 指定。脚本直接读取本地 `config.yaml`、`model.pt` 和 `chn_jpn_yue_eng_ko_spectok.bpe.model`，不调用在线模型下载或加载远程代码。推理还需要原目录的 `am.mvn` 和同一份 SentencePiece 词表。

| backend | `.device` | 模型目录下的可再生产物 | 说明 |
|---|---|---|---|
| `onnx_cpu` | `cpu` | `onnx/model.onnx` | FP32，约 894 MiB |
| `onnx_cuda` | `cuda:0` | `onnx/model.onnx` | 共用 FP32 模型，要求 CUDAExecutionProvider 及匹配的驱动、CUDA 和 cuDNN |
| `onnx_int8` | `cpu` | `onnx/model.int8.onnx` | 约 230 MiB，常量权重 MatMul 按通道动态量化，卷积保持浮点 |

- 可用 `--fp32-only` 跳过 INT8，稍后不加此参数重跑即可补齐。脚本跳过已有文件，不覆盖或自动更新。切换原始权重时应使用新的模型目录，或先另行备份并移走旧 `onnx/`，避免新旧模型混用。
- 每个新模型在同目录的临时子目录内生成，使用 CPU 校验两种长度后再以硬链接发布，要求文件系统支持硬链接（如 NTFS）。不要提交模型产物。
- 本机导出环境：Python 3.10、PyTorch 2.8、FunASR 1.4.29、ONNX 1.16、ONNX Runtime GPU 1.22、PyYAML、NumPy、SentencePiece。使用传统导出器，opset 17，不要求 onnxscript。纯推理仅需 NumPy、SentencePiece 和 ONNX Runtime；CPU 也可使用含 CPU provider 的 GPU 包。Windows CUDA 模式调用 ORT 的 `preload_dlls()`，不主动导入 PyTorch。CUDA provider 不可用或整个会话退回 CPU 时会报错，不伪报显卡运行。

## 单段调用

```python
from app.onnx_backend import OnnxBackend

model = OnnxBackend('../models/SenseVoiceSmall', 'onnx_cpu')
raw = model.recognize('sample.wav', language='auto', use_itn=True)
print(model.device, raw)  # 如 cpu <|en|><|NEUTRAL|><|Speech|><|withitn|>The ...
```

输入为 16 kHz、单声道、PCM16 WAV。语言可用 `auto`、`zh`、`en`、`yue`、`ja`、`ko` 或 `nospeech`。按原始 PCM 幅值计算 25 ms Hamming 窗、10 ms 步长、80 维 Kaldi log fbank（关闭随机抖动），再做 7:6 LFR 拼帧及 560 维 CMVN。图内加入四个查询帧；按实际输出长度做 CTC 贪心解码，先合并重复再去除 blank，保留语言、情绪、事件和 ITN 标签。返回结果不做富文本处理。与 FunASR 默认随机抖动或不同量化精度相比，个别识别字词可能不同。

时间维动态，推理不按导出样本长度补齐或截断。注意力内存随时长呈平方增长，长录音请由上层解码、分段后分别调用；后端不执行 VAD 或时间戳估算。

## CPU 验证

```powershell
$env:ASR_TEST_ONNX = '1'
& $py -B -m unittest discover -s tests -p test_onnx.py -v
```

不设 `ASR_TEST_ONNX=1` 时只跑不依赖本地权重的单元测试。启用后还需 SoundFile、SciPy 和模型目录中的 `example/{zh,en,yue,ja,ko}.mp3`。测试临时转成 PCM16 WAV，在 FP32 CPU 与 INT8 CPU 上分别验证五语种自动识别、正文关键词、标签及关闭 ITN 的结果。CUDA 回退检查只用模拟会话，不代表显卡实测。
