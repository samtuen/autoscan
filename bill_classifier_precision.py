#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
纸币编号识别 - 高精度版本

这个版本保留原来的高精度 OCR 参数，同时补上了 Windows 场景下最容易出问题的两件事：
1. 启动时打印解释器、工作目录、CUDA 状态，方便判断到底有没有真的跑在 GPU 上。
2. 所有默认目录都改成相对脚本目录，而不是相对“当前工作目录”，避免双击和终端运行读到不同位置。

识别与分类逻辑见 bill_utils.py。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from bill_utils import (
    PRECISION_SETTINGS,
    BillClassifier,
    WarningReporter,
    create_reader,
)

try:
    import torch
except Exception:  # pragma: no cover - 运行环境问题时只做诊断输出
    torch = None


SCRIPT_DIR = Path(__file__).resolve().parent


def detect_runtime() -> dict[str, str | bool]:
    info: dict[str, str | bool] = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "cwd": str(Path.cwd()),
        "script_dir": str(SCRIPT_DIR),
        "torch_version": "not-installed",
        "cuda_available": False,
        "cuda_device_name": "CPU",
    }

    if torch is None:
        info["torch_version"] = "import-failed"
        return info

    info["torch_version"] = torch.__version__
    try:
        cuda_available = torch.cuda.is_available()
        info["cuda_available"] = cuda_available
        if cuda_available:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - 仅用于启动诊断
        info["cuda_available"] = False
        info["cuda_device_name"] = f"CUDA check failed: {exc}"

    return info


def build_classifier(prefer_gpu: bool = True) -> BillClassifier:
    """打印运行环境诊断并创建高精度分类器。"""
    runtime = detect_runtime()
    use_gpu = bool(prefer_gpu and runtime["cuda_available"])

    print("=" * 60)
    print("运行环境诊断")
    print("=" * 60)
    print(f"Python: {runtime['python_executable']}")
    print(f"Version: {runtime['python_version']}")
    print(f"CWD: {runtime['cwd']}")
    print(f"Script Dir: {runtime['script_dir']}")
    print(f"Torch: {runtime['torch_version']}")
    print(f"CUDA Available: {runtime['cuda_available']}")
    print(f"CUDA Device: {runtime['cuda_device_name']}")
    print(f"EasyOCR Device: {'GPU' if use_gpu else 'CPU'}")
    if prefer_gpu and not use_gpu:
        print("Warning: 你请求了 GPU，但当前这次启动没有检测到可用 CUDA，EasyOCR 会退回 CPU。")
        print("Hint: 这通常说明当前启动方式没有进入和终端相同的 Python / CUDA 环境。")
    print("=" * 60)

    started_at = time.perf_counter()
    reader = create_reader(gpu=use_gpu, message="初始化 EasyOCR（高精度模式）...")
    print(f"EasyOCR 初始化完成，用时 {time.perf_counter() - started_at:.2f}s")
    print()

    return BillClassifier(
        settings=PRECISION_SETTINGS,
        gpu=use_gpu,
        reporter=WarningReporter(),
        show_timing=True,
        base_dir=SCRIPT_DIR,
        empty_message="没有可处理的图片",
        reader=reader,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="纸币编号识别 - 高精度版本")
    parser.add_argument("--input-dir", default="photos", help="输入图片目录，默认是脚本目录下的 photos")
    parser.add_argument("--output-dir", default="output", help="输出目录，默认是脚本目录下的 output")
    parser.add_argument(
        "--unrecognized-dir",
        default="unrecognized",
        help="未识别图片目录，默认是脚本目录下的 unrecognized",
    )
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU，方便对比速度")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("纸币编号识别 - 高精度版本")
    print("=" * 60)
    print("参数设置:")
    print("  beamWidth: 15")
    print("  width_ths/height_ths: 0.7")
    print("  decoder: greedy")
    print("说明: 这个版本比快速版更慢，但识别容错更高。")
    print("=" * 60)
    print()

    classifier = build_classifier(prefer_gpu=not args.cpu)
    classifier.process_images(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        unrecognized_dir=args.unrecognized_dir,
    )


if __name__ == "__main__":
    main()
