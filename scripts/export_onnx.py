"""仅从本地 SenseVoiceSmall 权重生成 ONNX 和 CPU 动态量化模型。"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "SenseVoiceSmall"


def export_fp32(root: Path, dst: Path) -> None:
    import sentencepiece as spm
    import torch
    import yaml
    from funasr.models.sense_voice.model import SenseVoiceSmall

    # 不调用 AutoModel 的下载、版本检查或远程代码加载路径。
    conf = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    frontend = conf["frontend_conf"]
    if conf["model"] != "SenseVoiceSmall" or any(frontend[k] != v for k, v in {
        "fs": 16000, "window": "hamming", "frame_length": 25, "frame_shift": 10,
        "n_mels": 80, "lfr_m": 7, "lfr_n": 6,
    }.items()):
        raise ValueError("需要标准 SenseVoiceSmall 16k / 80 mel / LFR 7:6 配置")
    vocab = spm.SentencePieceProcessor(model_file=str(root / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    torch.set_num_threads(2)
    model = SenseVoiceSmall(encoder=conf["encoder"], encoder_conf=conf["encoder_conf"],
                            input_size=560, vocab_size=vocab.vocab_size(), **conf["model_conf"])
    state = torch.load(root / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.export(device="cpu").eval()
    with torch.no_grad():
        torch.onnx.export(
            model, model.export_dummy_inputs(), str(dst), opset_version=17, dynamo=False,
            input_names=model.export_input_names(), output_names=model.export_output_names(),
            dynamic_axes=model.export_dynamic_axes(), verbose=False,
        )


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # FunASR 默认启用 INFO，ORT 会为每个算子输出一条记录。
    logging.getLogger().setLevel(logging.WARNING)
    # 只量化常量权重矩阵，避免对深度卷积引入 CPU 不支持的 ConvInteger。
    quantize_dynamic(str(src), str(dst), op_types_to_quantize=["MatMul"],
                     weight_type=QuantType.QInt8, per_channel=True)


def check_model(path: Path) -> None:
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    # 不使用导出样本的 batch 或时长，防止 trace 把动态时间轴固化。
    for frames in (1, 47):
        logits, lengths = session.run(None, {
            "speech": np.zeros((1, frames, 560), np.float32),
            "speech_lengths": np.array([frames], np.int32),
            "language": np.array([0], np.int32), "textnorm": np.array([14], np.int32),
        })
        if (lengths.tolist() != [frames + 4] or logits.shape[:2] != (1, frames + 4)
                or not np.isfinite(logits).all()):
            raise RuntimeError(f"动态长度校验失败: {path}, {logits.shape}, {lengths}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=os.getenv("ASR_MODEL_DIR") or DEFAULT_MODEL)
    parser.add_argument("--fp32-only", action="store_true", help="跳过 INT8 量化")
    args = parser.parse_args()
    root = args.model_dir.resolve(strict=True)
    output = root / "onnx"
    output.mkdir(exist_ok=True)
    fp32 = output / "model.onnx"
    targets = [fp32] if args.fp32_only else [fp32, output / "model.int8.onnx"]
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    with TemporaryDirectory(dir=output, prefix="export-") as tmp:
        for target in targets:
            if target.exists():
                print(f"保留已有文件: {target}", flush=True)
                continue
            print(f"生成并校验: {target}", flush=True)
            staged = Path(tmp) / target.name
            if target == fp32:
                export_fp32(root, staged)
            else:
                quantize(fp32, staged)
            check_model(staged)
            # 同一卷上原子发布；若并发任务已写入同名文件，也绝不覆盖。
            os.link(staged, target)
            print(f"完成: {target.name} ({target.stat().st_size / 2**20:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
