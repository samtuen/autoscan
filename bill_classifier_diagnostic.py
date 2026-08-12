#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断版本 - 显示OCR检测到的所有内容
用于分析为什么清晰的图片识别不出来

使用方法:
1. python bill_classifier_diagnostic.py              # 交互式选择
2. python bill_classifier_diagnostic.py unrecognized  # 诊断unrecognized文件夹
3. python bill_classifier_diagnostic.py output/WG069  # 诊断特定分类文件夹
4. python bill_classifier_diagnostic.py photo.jpg     # 诊断单张图片
5. python bill_classifier_diagnostic.py --all         # 诊断所有文件夹
"""

import os
import re
import argparse
from pathlib import Path
import cv2
import numpy as np
import easyocr
from collections import defaultdict

# 支持更多格式变体
BILL_NUMBER_PATTERNS = [
    re.compile(r'[A-Z]{2}\d{7,8}'),      # AA + 7-8位数字
    re.compile(r'[A-Z]{3}\d{6,7}'),      # AAA + 6-7位数字
    re.compile(r'[A-Z]{1}\d{8}'),        # A + 8位数字
    re.compile(r'[A-Z]{2}\d{6}'),        # AA + 6位数字
]

# 改进的纠错规则 - 移除 G/6 互转
COMMON_CORRECTIONS = {
    '|': '1',          # | -> 1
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


class DiagnosticClassifier:
    """诊断分类器 - 显示详细信息"""

    def __init__(self):
        print("初始化 EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=True, verbose=False)
        print("初始化完成\n")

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

    def extract_number_from_region(self, img, region_name="", verbose=True):
        """从图片区域提取编号 - 改进版"""
        try:
            results = self.reader.readtext(
                img,
                detail=1,
                paragraph=False,
                width_ths=0.5,
                height_ths=0.5,
                decoder='greedy'
            )

            if not results:
                if verbose:
                    print(f"    [{region_name}] 未检测到任何文字")
                return None, 0, []

            if verbose:
                print(f"\n    [{region_name}] OCR检测到 {len(results)} 个文本:")

            # 策略1: 先尝试不纠错，直接匹配（保留OCR原始判断）
            for i, (bbox, text, confidence) in enumerate(results):
                if verbose:
                    print(f"      {i+1}. '{text}' (置信度: {confidence:.2f})")

                # 直接转大写，只移除明显的干扰字符
                upper_text = text.upper().replace(' ', '').replace('/', '').replace('|', '').replace('\\', '')
                number = self.try_match_patterns(upper_text)
                if number:
                    if verbose:
                        print(f"         ✓ 直接匹配成功: {number}")
                    return number, confidence, results
                elif verbose and upper_text != text.upper():
                    print(f"         (直接匹配失败)")

            # 策略2: 尝试轻量纠错（只纠明显的错误）
            for i, (bbox, text, confidence) in enumerate(results):
                cleaned = text.upper()
                cleaned = cleaned.replace(' ', '').replace('|', '1')
                cleaned = cleaned.replace('/', '').replace('\\', '')
                cleaned = cleaned.replace('-', '').replace('_', '')

                number = self.try_match_patterns(cleaned)
                if number:
                    if verbose:
                        print(f"         ✓ 轻量纠错后匹配: {number}")
                    return number, confidence, results

            # 策略3: 尝试完整纠错
            for i, (bbox, text, confidence) in enumerate(results):
                cleaned = text.upper()
                for wrong, right in COMMON_CORRECTIONS.items():
                    cleaned = cleaned.replace(wrong, right)
                cleaned = cleaned.replace(' ', '')

                if verbose and cleaned != text.upper():
                    print(f"         (完整纠错: '{cleaned}')")

                number = self.try_match_patterns(cleaned)
                if number:
                    if verbose:
                        print(f"         ✓ 完整纠错后匹配: {number}")
                    return number, confidence, results

            # 策略4: 组合所有文本（不纠错）
            all_text = ''.join([t.upper() for b, t, c in results])
            all_text = all_text.replace(' ', '').replace('/', '').replace('|', '').replace('\\', '')

            if verbose:
                print(f"      组合文本: '{all_text}'")

            number = self.try_match_patterns(all_text)
            if number:
                if verbose:
                    print(f"         ✓ 组合匹配成功: {number}")
                avg_conf = np.mean([c for b, t, c in results])
                return number, avg_conf, results

            # 策略5: 组合后轻量纠错
            all_text = ''.join([t.upper() for b, t, c in results])
            all_text = all_text.replace(' ', '').replace('|', '1')
            all_text = all_text.replace('/', '').replace('\\', '')
            all_text = all_text.replace('-', '').replace('_', '')

            if verbose:
                print(f"      组合纠错: '{all_text}'")

            number = self.try_match_patterns(all_text)
            if number:
                if verbose:
                    print(f"         ✓ 组合纠错后匹配: {number}")
                avg_conf = np.mean([c for b, t, c in results])
                return number, avg_conf, results
            else:
                if verbose:
                    print(f"         ✗ 未找到符合格式的编号")

        except Exception as e:
            if verbose:
                print(f"    [{region_name}] 错误: {e}")

        return None, 0, []

    def extract_bill_number(self, img, verbose=True):
        """提取纸币编号，显示详细过程"""
        height, width = img.shape[:2]

        # 定义多个裁剪区域
        crop_regions = [
            # (x_start, y_start, x_end, y_end, name)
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
            x1, y1 = int(x_start), int(y_start)
            x2, y2 = int(x_end), int(y_end)

            # 确保不越界
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            cropped = img[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            number, confidence, results = self.extract_number_from_region(cropped, name, verbose)

            if number and confidence > best_confidence:
                best_result = (number, confidence, results)
                best_confidence = confidence
                best_region = name

        if best_result and verbose:
            print(f"\n  >> 最终选择: [{best_region}] {best_result[0]} (置信度: {best_result[1]:.2f})")

        return best_result, best_region

    def process_single_image(self, image_path, show_prompt=True):
        """处理单张图片，显示详细信息"""
        print(f"\n{'='*70}")
        print(f"处理图片: {image_path.name}")
        print(f"路径: {image_path}")
        print(f"{'='*70}")

        img = self.read_image(image_path)
        if img is None:
            print("X 无法读取图片")
            return False, None

        print(f"图片尺寸: {img.shape[1]}x{img.shape[0]}")

        result = self.extract_bill_number(img, verbose=True)

        if result and result[0]:
            (number, confidence, ocr_results), region = result
            print(f"\n✓ 识别成功: {number}")
            if show_prompt:
                input("\n按 Enter 继续...")
            return True, number
        else:
            print(f"\n✗ 识别失败")
            if show_prompt:
                input("\n按 Enter 继续...")
            return False, None

    def process_images(self, image_files, show_prompt=True):
        """批量处理图片"""
        print(f"\n将诊断 {len(image_files)} 张图片...\n")

        success = 0
        failed = 0
        results = []

        for i, img_file in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}]", end=" ")
            ok, number = self.process_single_image(img_file, show_prompt)
            if ok:
                success += 1
                results.append(('OK', img_file.name, number))
            else:
                failed += 1
                results.append(('FAIL', img_file.name, None))

        # 总结
        print(f"\n\n{'='*70}")
        print(f"诊断完成！")
        print(f"  成功: {success} 张")
        print(f"  失败: {failed} 张")
        print(f"{'='*70}")

        return results


def parse_positive_int(raw, default=None):
    """解析用户输入的正整数，非法输入返回默认值"""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"无效的数字: {raw!r}，使用默认值")
        return default
    if value <= 0:
        print(f"数字必须大于0: {value}，使用默认值")
        return default
    return value


def resolve_subdirectory(base_dir: Path, name: str):
    """解析 base_dir 下的子目录名，拒绝越界路径"""
    if not name or name in {'.', '..'} or Path(name).is_absolute():
        print(f"无效的分类名称: {name!r}")
        return None

    base_resolved = base_dir.resolve()
    candidate = (base_dir / name).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        print(f"分类名称超出 {base_dir} 范围: {name!r}")
        return None
    return candidate


def get_image_files_from_path(path_str):
    """从路径获取图片文件"""
    path = Path(path_str)

    if not path.exists():
        print(f"错误: 路径不存在: {path_str}")
        return []

    # 如果是单个文件
    if path.is_file():
        return [path]

    # 如果是文件夹，获取所有图片
    image_files = [
        f for f in path.iterdir()
        if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
    ]
    return sorted(image_files)


def interactive_mode(classifier):
    """交互模式"""
    print("\n" + "="*70)
    print("交互模式")
    print("="*70)
    print("\n请选择要诊断的内容:")
    print("1. unrecognized 文件夹")
    print("2. output 文件夹下特定分类")
    print("3. 指定文件夹路径")
    print("4. 指定单张图片")
    print("5. 随机抽样 unrecognized")
    print()

    choice = input("请选择 (1-5): ").strip()

    image_files = []

    if choice == "1":
        unrecognized_dir = Path("unrecognized")
        if unrecognized_dir.exists():
            image_files = get_image_files_from_path(unrecognized_dir)
            print(f"\n找到 {len(image_files)} 张未识别图片")
            num = parse_positive_int(input(f"要诊断几张？(默认全部): "))
            if num:
                image_files = image_files[:num]
        else:
            print("unrecognized 文件夹不存在")

    elif choice == "2":
        output_dir = Path("output")
        if output_dir.exists():
            print(f"\noutput 文件夹下的分类:")
            dirs = [d for d in output_dir.iterdir() if d.is_dir()]
            for i, d in enumerate(sorted(dirs), 1):
                count = len(list(d.glob('*.*')))
                print(f"  {i}. {d.name} ({count} 张)")

            dir_choice = input("\n请输入分类名称或编号: ").strip()
            if dir_choice.isdigit():
                idx = int(dir_choice) - 1
                if 0 <= idx < len(dirs):
                    target_dir = sorted(dirs)[idx]
                    image_files = get_image_files_from_path(target_dir)
                else:
                    print(f"编号超出范围: {dir_choice}")
            else:
                target_dir = resolve_subdirectory(output_dir, dir_choice)
                if target_dir is not None:
                    image_files = get_image_files_from_path(target_dir)
        else:
            print("output 文件夹不存在")

    elif choice == "3":
        folder_path = input("请输入文件夹路径: ").strip()
        image_files = get_image_files_from_path(folder_path)
        print(f"找到 {len(image_files)} 张图片")

    elif choice == "4":
        file_path = input("请输入图片路径: ").strip()
        image_files = get_image_files_from_path(file_path)

    elif choice == "5":
        unrecognized_dir = Path("unrecognized")
        if unrecognized_dir.exists():
            import random
            image_files = get_image_files_from_path(unrecognized_dir)
            num = parse_positive_int(input("抽样几张？(默认5): "), default=5)
            image_files = random.sample(image_files, min(num, len(image_files)))
        else:
            print("unrecognized 文件夹不存在")

    if image_files:
        show_prompt = input("\n每张图片后暂停？(y/n, 默认y): ").strip().lower() != 'n'
        classifier.process_images(image_files, show_prompt)
    else:
        print("没有找到图片文件")


def main():
    parser = argparse.ArgumentParser(
        description='纸币编号识别诊断工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  python bill_classifier_diagnostic.py                  # 交互模式
  python bill_classifier_diagnostic.py unrecognized     # 诊断unrecognized文件夹
  python bill_classifier_diagnostic.py output/WG069     # 诊断特定分类
  python bill_classifier_diagnostic.py photo.jpg        # 诊断单张图片
  python bill_classifier_diagnostic.py --no-pause unrecognized  # 不暂停
        '''
    )

    parser.add_argument(
        'path',
        nargs='?',
        help='要诊断的文件夹或图片路径（留空进入交互模式）'
    )

    parser.add_argument(
        '--no-pause',
        action='store_true',
        help='不在每张图片后暂停'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("纸币编号识别 - 诊断版本 V2")
    print("=" * 70)
    print()

    classifier = DiagnosticClassifier()

    if args.path:
        # 命令行指定了路径
        image_files = get_image_files_from_path(args.path)
        if image_files:
            show_prompt = not args.no_pause
            classifier.process_images(image_files, show_prompt)
        else:
            print(f"错误: 无法从 '{args.path}' 获取图片")
    else:
        # 交互模式
        interactive_mode(classifier)


if __name__ == "__main__":
    main()
