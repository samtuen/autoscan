#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
纸币编号识别 - 高精度版本

这个版本保留原来的高精度 OCR 参数，同时补上了 Windows 场景下最容易出问题的两件事：
1. 启动时打印解释器、工作目录、CUDA 状态，方便判断到底有没有真的跑在 GPU 上。
2. 所有默认目录都改成相对脚本目录，而不是相对“当前工作目录”，避免双击和终端运行读到不同位置。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import easyocr
import numpy as np

from file_ops import (
    IMAGE_SUFFIXES,
    DirectoryScanError,
    FileMoveError,
    ImageReadError,
    ensure_dir,
    list_images,
    move_file,
)

try:
    import torch
except Exception:  # pragma: no cover - 运行环境问题时只做诊断输出
    torch = None


SCRIPT_DIR = Path(__file__).resolve().parent

# 支持更多格式变体
BILL_NUMBER_PATTERNS = [
    re.compile(r"[A-Z]{2}\d{7,8}"),
    re.compile(r"[A-Z]{3}\d{6,7}"),
    re.compile(r"[A-Z]{1}\d{8}"),
    re.compile(r"[A-Z]{2}\d{6}"),
]

# 改进的纠错规则，保留你原先的策略
COMMON_CORRECTIONS = {
    "|": "1",
    "/": "",
    "l": "1",
    "I": "1",
    "O": "0",
    "o": "0",
    "S": "5",
    "Z": "2",
    "B": "8",
    "\\": "",
    "-": "",
    "_": "",
}


def resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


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


class PrecisionClassifier:
    """高精度纸币分类器。"""

    def __init__(self, prefer_gpu: bool = True):
        self.runtime = detect_runtime()
        self.prefer_gpu = prefer_gpu
        self.use_gpu = bool(prefer_gpu and self.runtime["cuda_available"])
        self.classification_counts = defaultdict(int)

        print("=" * 60)
        print("运行环境诊断")
        print("=" * 60)
        print(f"Python: {self.runtime['python_executable']}")
        print(f"Version: {self.runtime['python_version']}")
        print(f"CWD: {self.runtime['cwd']}")
        print(f"Script Dir: {self.runtime['script_dir']}")
        print(f"Torch: {self.runtime['torch_version']}")
        print(f"CUDA Available: {self.runtime['cuda_available']}")
        print(f"CUDA Device: {self.runtime['cuda_device_name']}")
        print(f"EasyOCR Device: {'GPU' if self.use_gpu else 'CPU'}")
        if prefer_gpu and not self.use_gpu:
            print("Warning: 你请求了 GPU，但当前这次启动没有检测到可用 CUDA，EasyOCR 会退回 CPU。")
            print("Hint: 这通常说明当前启动方式没有进入和终端相同的 Python / CUDA 环境。")
        print("=" * 60)
        print("初始化 EasyOCR（高精度模式）...")

        started_at = time.perf_counter()
        try:
            self.reader = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
        except Exception as exc:
            raise RuntimeError(
                f"EasyOCR 初始化失败: {exc}\n"
                "请检查依赖安装、模型下载（首次运行需要网络）以及 GPU/CUDA 环境。"
            ) from exc
        elapsed = time.perf_counter() - started_at

        print(f"EasyOCR 初始化完成，用时 {elapsed:.2f}s")
        print()

    def read_image(self, image_path: Path):
        """读取图片，支持中文路径。

        Raises:
            ImageReadError: 文件无法读取或无法解码。
        """
        try:
            img_array = np.fromfile(str(image_path), dtype=np.uint8)
        except OSError as exc:
            raise ImageReadError(f"读取文件失败: {exc}") from exc

        if img_array.size == 0:
            raise ImageReadError("文件为空")

        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageReadError("解码失败（文件可能损坏或格式不支持）")
        return img

    def move_to(self, image_file: Path, target_dir: Path) -> bool:
        """移动图片到目标目录，失败时打印错误并返回 False。"""
        try:
            move_file(image_file, target_dir)
        except FileMoveError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
            return False
        return True

    def try_match_patterns(self, text: str):
        """尝试匹配所有编号模式。"""
        for pattern in BILL_NUMBER_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(0)
        return None

    def extract_number_from_region(self, img, region_name: str = ""):
        """从图片区域提取编号，高精度模式。"""
        try:
            results = self.reader.readtext(
                img,
                detail=1,
                paragraph=False,
                width_ths=0.7,
                height_ths=0.7,
                decoder="greedy",
                beamWidth=15,
            )

            if not results:
                return None, 0, []

            # 策略1：先直接匹配，尽量相信 OCR 原始结果
            for _, text, confidence in results:
                upper_text = (
                    text.upper()
                    .replace(" ", "")
                    .replace("/", "")
                    .replace("|", "")
                    .replace("\\", "")
                )
                number = self.try_match_patterns(upper_text)
                if number:
                    return number, confidence, results

            # 策略2：轻量纠错
            for _, text, confidence in results:
                cleaned = text.upper()
                cleaned = cleaned.replace(" ", "").replace("|", "1")
                cleaned = cleaned.replace("/", "").replace("\\", "")
                cleaned = cleaned.replace("-", "").replace("_", "")
                number = self.try_match_patterns(cleaned)
                if number:
                    return number, confidence, results

            # 策略3：完整纠错
            for _, text, confidence in results:
                cleaned = text.upper()
                for wrong, right in COMMON_CORRECTIONS.items():
                    cleaned = cleaned.replace(wrong, right)
                cleaned = cleaned.replace(" ", "")
                number = self.try_match_patterns(cleaned)
                if number:
                    return number, confidence, results

            # 策略4：组合所有文本后直接匹配
            all_text = "".join(text.upper() for _, text, _ in results)
            all_text = (
                all_text.replace(" ", "")
                .replace("/", "")
                .replace("|", "")
                .replace("\\", "")
            )
            number = self.try_match_patterns(all_text)
            if number:
                avg_conf = float(np.mean([confidence for _, _, confidence in results]))
                return number, avg_conf, results

            # 策略5：组合后轻量纠错
            all_text = "".join(text.upper() for _, text, _ in results)
            all_text = all_text.replace(" ", "").replace("|", "1")
            all_text = all_text.replace("/", "").replace("\\", "")
            all_text = all_text.replace("-", "").replace("_", "")
            number = self.try_match_patterns(all_text)
            if number:
                avg_conf = float(np.mean([confidence for _, _, confidence in results]))
                return number, avg_conf, results

        except Exception as exc:
            print(
                f"[WARN] OCR region failed ({region_name or 'unknown'}): {exc}",
                file=sys.stderr,
                flush=True,
            )

        return None, 0, []

    def extract_bill_number(self, img):
        """提取纸币编号。"""
        height, width = img.shape[:2]

        crop_regions = [
            (0, height // 2, width // 2, height, "左下1/4"),
            (0, height * 3 // 5, width // 2, height, "左下中下部"),
            (0, height * 2 // 3, width, height, "左下半部分"),
            (width // 20, height * 3 // 5, width // 2, height, "优化左下区"),
            (0, 0, width, height, "全图"),
        ]

        best_result = None
        best_confidence = 0.0
        best_region = ""

        for x_start, y_start, x_end, y_end, name in crop_regions:
            x1 = max(0, int(x_start))
            y1 = max(0, int(y_start))
            x2 = min(width, int(x_end))
            y2 = min(height, int(y_end))

            cropped = img[y1:y2, x1:x2]
            if cropped.size == 0:
                continue

            number, confidence, results = self.extract_number_from_region(cropped, name)
            if number and confidence > best_confidence:
                best_result = (number, confidence, results)
                best_confidence = confidence
                best_region = name

        return best_result, best_region

    def process_images(
        self,
        input_dir: str | Path = "photos",
        output_dir: str | Path = "output",
        unrecognized_dir: str | Path = "unrecognized",
    ) -> int:
        """批量处理图片。

        Returns:
            int: 移动失败的图片数量，0 表示全部处理成功。
        """
        input_path = resolve_path(input_dir)
        output_path = resolve_path(output_dir)
        unrecognized_path = resolve_path(unrecognized_dir)

        for directory in (input_path, output_path, unrecognized_path):
            ensure_dir(directory)

        print(f"Input Dir: {input_path}")
        print(f"Output Dir: {output_path}")
        print(f"Unrecognized Dir: {unrecognized_path}")

        image_files = list_images(input_path, IMAGE_SUFFIXES)

        print(f"找到 {len(image_files)} 张图片")
        if not image_files:
            return 0

        success_count = 0
        failed_count = 0
        error_count = 0
        batch_started_at = time.perf_counter()

        for index, image_file in enumerate(image_files, start=1):
            started_at = time.perf_counter()
            print(f"[{index}/{len(image_files)}] {image_file.name}...", end=" ", flush=True)

            try:
                img = self.read_image(image_file)
            except ImageReadError as exc:
                print(f"X 无法读取: {exc}")
                img = None

            if img is None:
                if self.move_to(image_file, unrecognized_path):
                    failed_count += 1
                else:
                    error_count += 1
                continue

            result = self.extract_bill_number(img)

            if result and result[0]:
                (number, confidence, _ocr_results), region = result
                elapsed = time.perf_counter() - started_at
                print(f"OK {number} [{region}] {elapsed:.2f}s")

                key = number[:5]
                if self.move_to(image_file, output_path / key):
                    self.classification_counts[key] += 1
                    success_count += 1
                else:
                    error_count += 1
            else:
                elapsed = time.perf_counter() - started_at
                print(f"X 未识别 {elapsed:.2f}s")
                if self.move_to(image_file, unrecognized_path):
                    failed_count += 1
                else:
                    error_count += 1

        total = success_count + failed_count
        total_elapsed = time.perf_counter() - batch_started_at

        print()
        print("=" * 60)
        print("处理完成")
        if total > 0:
            print(f"成功分类: {success_count} 张 ({success_count / total * 100:.1f}%)")
            print(f"识别失败: {failed_count} 张 ({failed_count / total * 100:.1f}%)")
            print(f"总耗时: {total_elapsed:.2f}s")
            print(f"平均每张: {total_elapsed / total:.2f}s")
        else:
            print("没有可处理的图片")
        if error_count:
            print(f"移动失败: {error_count} 张（详见上面的 ERROR 行）")
        print("=" * 60)

        print()
        print("分类统计 (按数量排序):")
        for key, count in sorted(self.classification_counts.items(), key=lambda item: -item[1])[:20]:
            print(f"  {key}: {count} 张")

        print()
        print("可疑分类 (少于 3 张):")
        suspicious = [(key, count) for key, count in self.classification_counts.items() if count < 3]
        if suspicious:
            for key, count in suspicious:
                print(f"  ! {key}: {count} 张")
        else:
            print("  无")

        return error_count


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

    try:
        classifier = PrecisionClassifier(prefer_gpu=not args.cpu)
        error_count = classifier.process_images(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            unrecognized_dir=args.unrecognized_dir,
        )
    except (RuntimeError, DirectoryScanError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130

    return 1 if error_count else 0


if __name__ == "__main__":
    sys.exit(main())
