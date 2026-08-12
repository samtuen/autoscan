#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纸币编号识别 - 公共工具模块

各个脚本（快速版 / 增强版 / 高精度版 / 诊断版 / 清理 / 合并）原先各自复制了同一套
常量、OCR 策略、目录扫描和文件移动逻辑，这里统一收敛，脚本只保留自己的差异部分。
"""

from __future__ import annotations

import re
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
EXTENDED_IMAGE_SUFFIXES = IMAGE_SUFFIXES | {".tiff", ".tif"}

# 支持更多格式变体
BILL_NUMBER_PATTERNS = [
    re.compile(r"[A-Z]{2}\d{7,8}"),      # AA + 7-8位数字
    re.compile(r"[A-Z]{3}\d{6,7}"),      # AAA + 6-7位数字
    re.compile(r"[A-Z]{1}\d{8}"),        # A + 8位数字
    re.compile(r"[A-Z]{2}\d{6}"),        # AA + 6位数字
]

# 改进的纠错规则 - 移除 G/6 互转
COMMON_CORRECTIONS = {
    "|": "1",          # | -> 1
    "/": "",           # / -> 删除
    "l": "1",          # l -> 1
    "I": "1",          # I -> 1
    "O": "0",          # O -> 0
    "o": "0",          # o -> 0
    "S": "5",          # S -> 5
    "Z": "2",          # Z -> 2
    "B": "8",          # B -> 8
    "\\": "",          # \ -> 删除
    "-": "",           # - -> 删除
    "_": "",           # _ -> 删除
}


# ---------------------------------------------------------------- 文本处理


def clean_direct(text: str) -> str:
    """只转大写并去掉明显的干扰字符，保留 OCR 原始判断。"""
    return (
        text.upper()
        .replace(" ", "")
        .replace("/", "")
        .replace("|", "")
        .replace("\\", "")
    )


def clean_light(text: str) -> str:
    """轻量纠错：| -> 1，去掉分隔符。"""
    cleaned = text.upper().replace(" ", "").replace("|", "1")
    cleaned = cleaned.replace("/", "").replace("\\", "")
    return cleaned.replace("-", "").replace("_", "")


def clean_full(text: str) -> str:
    """完整纠错：应用 COMMON_CORRECTIONS 全部规则。"""
    cleaned = text.upper()
    for wrong, right in COMMON_CORRECTIONS.items():
        cleaned = cleaned.replace(wrong, right)
    return cleaned.replace(" ", "")


def try_match_patterns(text: str) -> str | None:
    """尝试匹配所有编号模式。"""
    for pattern in BILL_NUMBER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


# ---------------------------------------------------------------- 文件处理


def read_image(image_path: str | Path):
    """读取图片（支持中文路径）。"""
    img_array = np.fromfile(str(image_path), dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


def list_image_files(directory: str | Path,
                     suffixes: Iterable[str] = IMAGE_SUFFIXES) -> list[Path]:
    """列出文件夹下的图片文件（已排序）。"""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        item for item in directory.iterdir()
        if item.is_file() and item.suffix.lower() in set(suffixes)
    )


def count_images(folder: str | Path,
                 suffixes: Iterable[str] = IMAGE_SUFFIXES) -> int:
    """获取文件夹中的图片数量。"""
    return len(list_image_files(folder, suffixes))


def unique_target_path(target_folder: Path, name: str) -> Path:
    """在目标文件夹里生成不重名的路径。"""
    target_path = target_folder / name
    stem, suffix = target_path.stem, target_path.suffix
    counter = 1
    while target_path.exists():
        target_path = target_folder / f"{stem}_{counter}{suffix}"
        counter += 1
    return target_path


def move_to_folder(image_file: Path, target_folder: Path,
                   create: bool = False) -> Path:
    """把图片移动到目标文件夹，自动处理重名。"""
    if create:
        target_folder.mkdir(parents=True, exist_ok=True)
    target_path = unique_target_path(target_folder, image_file.name)
    shutil.move(str(image_file), str(target_path))
    return target_path


def move_images(source_folder: Path, target_folder: Path,
                dry_run: bool = False,
                suffixes: Iterable[str] = IMAGE_SUFFIXES,
                indent: str = "  ") -> int:
    """把源文件夹里的图片全部移动到目标文件夹，返回成功移动的数量。"""
    moved = 0
    for image_file in list_image_files(source_folder, suffixes):
        if dry_run:
            target_path = unique_target_path(target_folder, image_file.name)
            print(f"{indent}[预览] {image_file.name} -> {target_path.name}")
            continue
        try:
            move_to_folder(image_file, target_folder)
            moved += 1
        except Exception as exc:
            print(f"{indent}[错误] 移动失败 {image_file.name}: {exc}")
    return moved


def remove_empty_folder(folder: Path, indent: str = "  ",
                        moved: int | None = None) -> bool:
    """删除已经空掉的分类文件夹，返回是否删除成功。"""
    suffix = f"已移动 {moved} 张，" if moved is not None else ""
    try:
        folder.rmdir()
        print(f"{indent}✓ {suffix}已删除文件夹")
        return True
    except Exception as exc:
        print(f"{indent}⚠ {suffix}但删除文件夹失败: {exc}")
        return False


# ---------------------------------------------------------------- OCR 流程


@dataclass(frozen=True)
class OcrSettings:
    """OCR 参数，各版本的唯一实质差异。"""

    width_ths: float = 0.5
    height_ths: float = 0.5
    decoder: str = "greedy"
    beam_width: int | None = None

    def as_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "detail": 1,
            "paragraph": False,
            "width_ths": self.width_ths,
            "height_ths": self.height_ths,
            "decoder": self.decoder,
        }
        if self.beam_width is not None:
            kwargs["beamWidth"] = self.beam_width
        return kwargs


FAST_SETTINGS = OcrSettings(width_ths=0.5, height_ths=0.5)
ENHANCED_SETTINGS = OcrSettings(width_ths=0.6, height_ths=0.6, beam_width=10)
PRECISION_SETTINGS = OcrSettings(width_ths=0.7, height_ths=0.7, beam_width=15)


class OcrReporter:
    """OCR 过程回调，默认全部静默；诊断版可以覆盖需要的钩子。"""

    def on_no_text(self, region_name: str) -> None:
        pass

    def on_results(self, region_name: str, results: Sequence) -> None:
        pass

    def on_text(self, index: int, text: str, confidence: float,
                cleaned: str) -> None:
        pass

    def on_corrected(self, text: str) -> None:
        pass

    def on_combined(self, label: str, text: str) -> None:
        pass

    def on_match(self, strategy: str, number: str) -> None:
        pass

    def on_no_match(self) -> None:
        pass

    def on_error(self, region_name: str, exc: Exception) -> None:
        pass

    def on_best(self, region_name: str, number: str, confidence: float) -> None:
        pass


class WarningReporter(OcrReporter):
    """只在 OCR 抛异常时打印告警。"""

    def on_error(self, region_name: str, exc: Exception) -> None:
        print(f"[WARN] OCR region failed ({region_name or 'unknown'}): {exc}")


def crop_regions(width: int, height: int) -> list[tuple[int, int, int, int, str]]:
    """纸币编号的候选区域，按优先级排列。"""
    return [
        (0, height // 2, width // 2, height, "左下1/4"),
        (0, height * 3 // 5, width // 2, height, "左下中下部"),
        (0, height * 2 // 3, width, height, "左下半部分"),
        (width // 20, height * 3 // 5, width // 2, height, "优化左下区"),
        (0, 0, width, height, "全图"),
    ]


def iter_cropped_regions(img) -> Iterator[tuple[str, Any]]:
    """依次产出裁剪后的区域及其名称，跳过空区域。"""
    height, width = img.shape[:2]
    for x_start, y_start, x_end, y_end, name in crop_regions(width, height):
        x1 = max(0, int(x_start))
        y1 = max(0, int(y_start))
        x2 = min(width, int(x_end))
        y2 = min(height, int(y_end))

        cropped = img[y1:y2, x1:x2]
        if cropped.size == 0:
            continue
        yield name, cropped


def extract_number_from_results(results: Sequence,
                                reporter: OcrReporter) -> tuple[str | None, float]:
    """按五个策略从 OCR 结果里提取编号。"""
    # 策略1: 不纠错直接匹配（保留 OCR 原始判断）
    for index, (_bbox, text, confidence) in enumerate(results):
        cleaned = clean_direct(text)
        reporter.on_text(index, text, confidence, cleaned)
        number = try_match_patterns(cleaned)
        if number:
            reporter.on_match("direct", number)
            return number, confidence

    # 策略2: 轻量纠错
    for _bbox, text, confidence in results:
        number = try_match_patterns(clean_light(text))
        if number:
            reporter.on_match("light", number)
            return number, confidence

    # 策略3: 完整纠错
    for _bbox, text, confidence in results:
        cleaned = clean_full(text)
        if cleaned != text.upper():
            reporter.on_corrected(cleaned)
        number = try_match_patterns(cleaned)
        if number:
            reporter.on_match("full", number)
            return number, confidence

    avg_conf = float(np.mean([confidence for _b, _t, confidence in results]))
    joined = "".join(text.upper() for _b, text, _c in results)

    # 策略4: 组合所有文本（不纠错）
    combined = clean_direct(joined)
    reporter.on_combined("组合文本", combined)
    number = try_match_patterns(combined)
    if number:
        reporter.on_match("combined", number)
        return number, avg_conf

    # 策略5: 组合后轻量纠错
    combined = clean_light(joined)
    reporter.on_combined("组合纠错", combined)
    number = try_match_patterns(combined)
    if number:
        reporter.on_match("combined_light", number)
        return number, avg_conf

    reporter.on_no_match()
    return None, 0


def extract_number_from_region(reader, img, settings: OcrSettings,
                               region_name: str = "",
                               reporter: OcrReporter | None = None):
    """从单个图片区域提取编号，返回 (编号, 置信度, OCR结果)。"""
    reporter = reporter or OcrReporter()
    try:
        results = reader.readtext(img, **settings.as_kwargs())

        if not results:
            reporter.on_no_text(region_name)
            return None, 0, []

        reporter.on_results(region_name, results)
        number, confidence = extract_number_from_results(results, reporter)
        if number:
            return number, confidence, results
    except Exception as exc:
        reporter.on_error(region_name, exc)

    return None, 0, []


def extract_bill_number(reader, img, settings: OcrSettings,
                        reporter: OcrReporter | None = None):
    """在所有候选区域里挑置信度最高的编号，返回 (最佳结果, 区域名)。"""
    reporter = reporter or OcrReporter()

    best_result = None
    best_confidence = 0.0
    best_region = ""

    for name, cropped in iter_cropped_regions(img):
        number, confidence, results = extract_number_from_region(
            reader, cropped, settings, name, reporter
        )
        if number and confidence > best_confidence:
            best_result = (number, confidence, results)
            best_confidence = confidence
            best_region = name

    if best_result:
        reporter.on_best(best_region, best_result[0], best_result[1])

    return best_result, best_region


def create_reader(gpu: bool = True, message: str = "初始化 EasyOCR..."):
    """创建 EasyOCR reader（延迟导入，方便不需要 OCR 的脚本复用本模块）。"""
    import easyocr

    print(message)
    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    return reader


# ---------------------------------------------------------------- 统计输出


def print_classification_report(counts: dict[str, int], success_count: int,
                                failed_count: int, *,
                                empty_message: str | None = None,
                                extra_lines: Sequence[str] = (),
                                top_n: int = 20,
                                suspicious_threshold: int = 3) -> None:
    """打印分类结果、分类统计和可疑分类。"""
    total = success_count + failed_count

    print()
    print("=" * 60)
    print("处理完成！")
    if total > 0:
        print(f"成功分类: {success_count} 张 ({success_count / total * 100:.1f}%)")
        print(f"识别失败: {failed_count} 张 ({failed_count / total * 100:.1f}%)")
        for line in extra_lines:
            print(line)
    else:
        print(f"成功分类: {success_count} 张")
        print(f"识别失败: {failed_count} 张")
        if empty_message:
            print(empty_message)
    print("=" * 60)

    print()
    print("分类统计 (按数量排序):")
    for key, count in sorted(counts.items(), key=lambda item: -item[1])[:top_n]:
        print(f"  {key}: {count} 张")

    print()
    print(f"可疑分类 (少于{suspicious_threshold}张):")
    suspicious = [(key, count) for key, count in counts.items()
                  if count < suspicious_threshold]
    if suspicious:
        for key, count in suspicious:
            print(f"  ! {key}: {count} 张")
    else:
        print("  无")


# ---------------------------------------------------------------- 批量分类


@dataclass
class BillClassifier:
    """批量识别并按编号前 5 位分类，快速/增强/高精度版共用。"""

    settings: OcrSettings = FAST_SETTINGS
    gpu: bool = True
    init_message: str = "初始化 EasyOCR..."
    reporter: OcrReporter = field(default_factory=OcrReporter)
    show_timing: bool = False
    base_dir: Path | None = None
    empty_message: str = "⚠ photos文件夹中没有找到图片文件"
    reader: Any = None
    classification_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )

    def resolve_path(self, path_str: str | Path) -> Path:
        """相对路径按 base_dir 解析（未设置时相对当前工作目录）。"""
        path = Path(path_str)
        if path.is_absolute() or self.base_dir is None:
            return path
        return self.base_dir / path

    def ensure_reader(self) -> None:
        if self.reader is None:
            self.reader = create_reader(gpu=self.gpu, message=self.init_message)
            print("初始化完成\n")

    def extract_bill_number(self, img):
        self.ensure_reader()
        return extract_bill_number(self.reader, img, self.settings, self.reporter)

    def process_images(self, input_dir: str | Path = "photos",
                       output_dir: str | Path = "output",
                       unrecognized_dir: str | Path = "unrecognized") -> None:
        self.ensure_reader()

        input_path = self.resolve_path(input_dir)
        output_path = self.resolve_path(output_dir)
        unrecognized_path = self.resolve_path(unrecognized_dir)

        for directory in (input_path, output_path, unrecognized_path):
            directory.mkdir(exist_ok=True)

        if self.show_timing:
            print(f"Input Dir: {input_path}")
            print(f"Output Dir: {output_path}")
            print(f"Unrecognized Dir: {unrecognized_path}")

        image_files = list_image_files(input_path)
        print(f"找到 {len(image_files)} 张图片\n")

        success_count = 0
        failed_count = 0
        batch_started_at = time.perf_counter()

        for index, image_file in enumerate(image_files, start=1):
            started_at = time.perf_counter()
            print(f"[{index}/{len(image_files)}] {image_file.name}...",
                  end=" ", flush=True)

            img = read_image(image_file)
            if img is None:
                print("X 无法读取")
                move_to_folder(image_file, unrecognized_path)
                failed_count += 1
                continue

            result, region = self.extract_bill_number(img)
            elapsed = time.perf_counter() - started_at

            if result:
                number = result[0]
                if self.show_timing:
                    print(f"OK {number} [{region}] {elapsed:.2f}s")
                else:
                    print(f"OK {number}")

                key = number[:5]
                move_to_folder(image_file, output_path / key, create=True)
                self.classification_counts[key] += 1
                success_count += 1
            else:
                print(f"X 未识别 {elapsed:.2f}s" if self.show_timing else "X 未识别")
                move_to_folder(image_file, unrecognized_path)
                failed_count += 1

        extra_lines: list[str] = []
        total = success_count + failed_count
        if self.show_timing and total > 0:
            total_elapsed = time.perf_counter() - batch_started_at
            extra_lines = [
                f"总耗时: {total_elapsed:.2f}s",
                f"平均每张: {total_elapsed / total:.2f}s",
            ]

        print_classification_report(
            self.classification_counts,
            success_count,
            failed_count,
            empty_message=self.empty_message,
            extra_lines=extra_lines,
        )
