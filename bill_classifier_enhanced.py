#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纸币编号识别 - 增强版 V2

参数调整：
  1. beamWidth: 5 -> 10 (适度增加搜索范围)
  2. width_ths/height_ths: 0.5 -> 0.6 (适度放宽组合条件)
  3. 保持 decoder='greedy' (最稳定)

比快速版略慢，但更稳定
"""

import re
import sys
from pathlib import Path
import cv2
import numpy as np
import easyocr
from collections import defaultdict

from file_ops import (
    IMAGE_SUFFIXES,
    DirectoryScanError,
    FileMoveError,
    ImageReadError,
    ensure_dir,
    list_images,
    move_file,
)

# 支持更多格式变体
BILL_NUMBER_PATTERNS = [
    re.compile(r'[A-Z]{2}\d{7,8}'),      # AA + 7-8位数字 (支持8位)
    re.compile(r'[A-Z]{3}\d{6,7}'),      # AAA + 6-7位数字
    re.compile(r'[A-Z]{1}\d{8}'),        # A + 8位数字
    re.compile(r'[A-Z]{2}\d{6}'),        # AA + 6位数字
]

# 改进的纠错规则 - 移除 G/6 互转
COMMON_CORRECTIONS = {
    '|': '1',          # | -> 1 (新增)
    '/': '',           # / -> 删除
    'l': '1',          # l -> 1
    'I': '1',          # I -> 1
    'O': '0',          # O -> 0
    'o': '0',          # o -> 0
    'S': '5',          # S -> 5
    'Z': '2',          # Z -> 2
    'B': '8',          # B -> 8
    '\\': '',          # \ -> 删除
    '-': '',           # - -> 删除
    '_': '',           # _ -> 删除
}


class EnhancedClassifier:
    """增强版纸币分类器"""

    def __init__(self):
        print("初始化 EasyOCR (增强模式)...")
        try:
            self.reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        except Exception as exc:
            raise RuntimeError(
                f"EasyOCR 初始化失败: {exc}\n"
                "请检查依赖安装、模型下载（首次运行需要网络）以及 GPU/CUDA 环境。"
            ) from exc
        print("初始化完成\n")

        self.classification_counts = defaultdict(int)

    def read_image(self, image_path):
        """读取图片（支持中文路径）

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

    def move_to(self, image_file, target_dir):
        """移动图片到目标目录，失败时打印错误并返回 False"""
        try:
            move_file(image_file, target_dir)
        except FileMoveError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
            return False
        return True

    def try_match_patterns(self, text):
        """尝试匹配所有模式"""
        for pattern in BILL_NUMBER_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(0)
        return None

    def extract_number_from_region(self, img, region_name=""):
        """从图片区域提取编号 - 增强模式"""
        try:
            results = self.reader.readtext(
                img,
                detail=1,
                paragraph=False,
                width_ths=0.6,           # 适度提高宽度阈值
                height_ths=0.6,          # 适度提高高度阈值
                decoder='greedy',
                beamWidth=10,            # 适度增加beam宽度
            )

            if not results:
                return None, 0, []

            # 策略1: 先尝试不纠错，直接匹配（保留OCR原始判断）
            for bbox, text, confidence in results:
                # 直接转大写，不纠错
                upper_text = text.upper().replace(' ', '').replace('/', '').replace('|', '').replace('\\', '')
                number = self.try_match_patterns(upper_text)
                if number:
                    return number, confidence, results

            # 策略2: 尝试轻量纠错（只纠明显的错误）
            for bbox, text, confidence in results:
                cleaned = text.upper()
                # 只应用安全纠错
                cleaned = cleaned.replace(' ', '').replace('|', '1')
                cleaned = cleaned.replace('/', '').replace('\\', '')
                cleaned = cleaned.replace('-', '').replace('_', '')

                number = self.try_match_patterns(cleaned)
                if number:
                    return number, confidence, results

            # 策略3: 尝试完整纠错
            for bbox, text, confidence in results:
                cleaned = text.upper()
                for wrong, right in COMMON_CORRECTIONS.items():
                    cleaned = cleaned.replace(wrong, right)
                cleaned = cleaned.replace(' ', '')

                number = self.try_match_patterns(cleaned)
                if number:
                    return number, confidence, results

            # 策略4: 组合所有文本（不纠错）
            all_text = ''.join([t.upper() for b, t, c in results])
            all_text = all_text.replace(' ', '').replace('/', '').replace('|', '').replace('\\', '')
            number = self.try_match_patterns(all_text)
            if number:
                avg_conf = np.mean([c for b, t, c in results])
                return number, avg_conf, results

            # 策略5: 组合后轻量纠错
            all_text = ''.join([t.upper() for b, t, c in results])
            all_text = all_text.replace(' ', '').replace('|', '1')
            all_text = all_text.replace('/', '').replace('\\', '')
            all_text = all_text.replace('-', '').replace('_', '')
            number = self.try_match_patterns(all_text)
            if number:
                avg_conf = np.mean([c for b, t, c in results])
                return number, avg_conf, results

        except Exception as exc:
            print(f"\n[WARN] OCR 区域识别失败 ({region_name or '未命名区域'}): {exc}",
                  file=sys.stderr, flush=True)

        return None, 0, []

    def extract_bill_number(self, img):
        """提取纸币编号"""
        height, width = img.shape[:2]

        # 裁剪区域
        crop_regions = [
            (0, height//2, width//2, height, "左下1/4"),
            (0, height*3//5, width//2, height, "左下中下部"),
            (0, height*2//3, width, height, "左下半部分"),
            (width//20, height*3//5, width//2, height, "优化左下区"),
            (0, 0, width, height, "全图"),
        ]

        best_result = None
        best_confidence = 0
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

    def process_images(self, input_dir="photos", output_dir="output",
                       unrecognized_dir="unrecognized"):
        """处理图片

        Returns:
            int: 移动失败的图片数量，0 表示全部处理成功。
        """

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        unrecognized_path = Path(unrecognized_dir)

        for d in (input_path, output_path, unrecognized_path):
            ensure_dir(d)

        image_files = list_images(input_path, IMAGE_SUFFIXES)

        print(f"找到 {len(image_files)} 张图片\n")

        success_count = 0
        failed_count = 0
        error_count = 0

        for i, image_file in enumerate(image_files, 1):
            print(f"[{i}/{len(image_files)}] {image_file.name}...", end=" ", flush=True)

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
                (number, confidence, ocr_results), region = result
                print(f"OK {number}")

                key = number[:5]
                if self.move_to(image_file, output_path / key):
                    self.classification_counts[key] += 1
                    success_count += 1
                else:
                    error_count += 1
            else:
                print("X 未识别")
                if self.move_to(image_file, unrecognized_path):
                    failed_count += 1
                else:
                    error_count += 1

        # 统计报告
        total = success_count + failed_count
        print()
        print("=" * 60)
        print("处理完成！")
        if total > 0:
            print(f"成功分类: {success_count} 张 ({success_count/total*100:.1f}%)")
            print(f"识别失败: {failed_count} 张 ({failed_count/total*100:.1f}%)")
        else:
            print(f"成功分类: {success_count} 张")
            print(f"识别失败: {failed_count} 张")
            print("⚠ photos文件夹中没有找到图片文件")
        if error_count:
            print(f"⚠ 移动失败: {error_count} 张（详见上面的 ERROR 行）")
        print("=" * 60)

        # 分类统计
        print()
        print("分类统计 (按数量排序):")
        for key, count in sorted(self.classification_counts.items(),
                                 key=lambda x: -x[1])[:20]:
            print(f"  {key}: {count} 张")

        # 可疑分类
        print()
        print("可疑分类 (少于3张):")
        suspicious = [(k, v) for k, v in self.classification_counts.items() if v < 3]
        if suspicious:
            for k, v in suspicious:
                print(f"  ! {k}: {v} 张")
        else:
            print("  无")

        return error_count


def main():
    print("=" * 60)
    print("纸币编号识别 - 增强版 V2")
    print("=" * 60)
    print("参数设置:")
    print("  beamWidth: 10 (适度增加搜索范围)")
    print("  width_ths/height_ths: 0.6 (适度放宽组合条件)")
    print("=" * 60)
    print("比快速版略慢约10-20%，精度略有提升")
    print("=" * 60)
    print()

    try:
        classifier = EnhancedClassifier()
        error_count = classifier.process_images()
    except (RuntimeError, DirectoryScanError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130

    return 1 if error_count else 0


if __name__ == "__main__":
    sys.exit(main())
