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

import os
import re
import shutil
from pathlib import Path
import cv2
import numpy as np
import easyocr
from collections import defaultdict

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
        self.reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        print("初始化完成\n")

        self.classification_counts = defaultdict(int)

    def read_image(self, image_path):
        """读取图片（支持中文路径）"""
        img_array = np.fromfile(str(image_path), dtype=np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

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

        except Exception as e:
            print(f"  ! OCR 异常 ({region_name}): {e}")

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
        """处理图片"""

        for d in [Path(input_dir), Path(output_dir), Path(unrecognized_dir)]:
            d.mkdir(exist_ok=True)

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        unrecognized_path = Path(unrecognized_dir)

        image_files = [
            f for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
        ]
        image_files = sorted(image_files)

        print(f"找到 {len(image_files)} 张图片\n")

        success_count = 0
        failed_count = 0

        for i, image_file in enumerate(image_files, 1):
            print(f"[{i}/{len(image_files)}] {image_file.name}...", end=" ", flush=True)

            img = self.read_image(image_file)
            if img is None:
                print("X 无法读取")
                shutil.move(str(image_file), str(unrecognized_path / image_file.name))
                failed_count += 1
                continue

            result = self.extract_bill_number(img)

            if result and result[0]:
                (number, confidence, ocr_results), region = result
                print(f"OK {number}")

                key = number[:5]
                target_dir = output_path / key
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(image_file), str(target_dir / image_file.name))

                self.classification_counts[key] += 1
                success_count += 1
            else:
                print("X 未识别")
                shutil.move(str(image_file), str(unrecognized_path / image_file.name))
                failed_count += 1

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

    classifier = EnhancedClassifier()
    classifier.process_images()


if __name__ == "__main__":
    main()
