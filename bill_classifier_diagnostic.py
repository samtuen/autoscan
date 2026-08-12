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

识别逻辑本身见 bill_utils.py，这里只负责把每一步的中间结果打印出来。
"""

import argparse
import random
from pathlib import Path

from bill_utils import (
    FAST_SETTINGS,
    OcrReporter,
    count_images,
    create_reader,
    extract_bill_number,
    list_image_files,
    read_image,
)

MATCH_MESSAGES = {
    "direct": "直接匹配成功",
    "light": "轻量纠错后匹配",
    "full": "完整纠错后匹配",
    "combined": "组合匹配成功",
    "combined_light": "组合纠错后匹配",
}


class VerboseReporter(OcrReporter):
    """把 OCR 每一步的中间结果打印出来。"""

    def on_no_text(self, region_name):
        print(f"    [{region_name}] 未检测到任何文字")

    def on_results(self, region_name, results):
        print(f"\n    [{region_name}] OCR检测到 {len(results)} 个文本:")

    def on_text(self, index, text, confidence, cleaned):
        print(f"      {index + 1}. '{text}' (置信度: {confidence:.2f})")
        if cleaned != text.upper():
            print("         (直接匹配失败)")

    def on_corrected(self, text):
        print(f"         (完整纠错: '{text}')")

    def on_combined(self, label, text):
        print(f"      {label}: '{text}'")

    def on_match(self, strategy, number):
        print(f"         ✓ {MATCH_MESSAGES[strategy]}: {number}")

    def on_no_match(self):
        print("         ✗ 未找到符合格式的编号")

    def on_error(self, region_name, exc):
        print(f"    [{region_name}] 错误: {exc}")

    def on_best(self, region_name, number, confidence):
        print(f"\n  >> 最终选择: [{region_name}] {number} (置信度: {confidence:.2f})")


class DiagnosticClassifier:
    """诊断分类器 - 显示详细信息"""

    def __init__(self):
        self.reader = create_reader()
        print("初始化完成\n")
        self.reporter = VerboseReporter()

    def process_single_image(self, image_path, show_prompt=True):
        """处理单张图片，显示详细信息"""
        print(f"\n{'='*70}")
        print(f"处理图片: {image_path.name}")
        print(f"路径: {image_path}")
        print(f"{'='*70}")

        img = read_image(image_path)
        if img is None:
            print("X 无法读取图片")
            return False, None

        print(f"图片尺寸: {img.shape[1]}x{img.shape[0]}")

        result, _region = extract_bill_number(
            self.reader, img, FAST_SETTINGS, self.reporter
        )

        if result:
            print(f"\n✓ 识别成功: {result[0]}")
        else:
            print("\n✗ 识别失败")

        if show_prompt:
            input("\n按 Enter 继续...")

        return (True, result[0]) if result else (False, None)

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
        print("诊断完成！")
        print(f"  成功: {success} 张")
        print(f"  失败: {failed} 张")
        print(f"{'='*70}")

        return results


def get_image_files_from_path(path_str):
    """从路径获取图片文件（支持单张图片或文件夹）"""
    path = Path(path_str)

    if not path.exists():
        print(f"错误: 路径不存在: {path_str}")
        return []

    if path.is_file():
        return [path]

    return list_image_files(path)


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
            num = input("要诊断几张？(默认全部): ").strip()
            if num:
                image_files = image_files[:int(num)]
        else:
            print("unrecognized 文件夹不存在")

    elif choice == "2":
        output_dir = Path("output")
        if output_dir.exists():
            print("\noutput 文件夹下的分类:")
            dirs = sorted(d for d in output_dir.iterdir() if d.is_dir())
            for i, d in enumerate(dirs, 1):
                print(f"  {i}. {d.name} ({count_images(d)} 张)")

            dir_choice = input("\n请输入分类名称或编号: ").strip()
            if dir_choice.isdigit():
                idx = int(dir_choice) - 1
                if 0 <= idx < len(dirs):
                    image_files = get_image_files_from_path(dirs[idx])
            else:
                image_files = get_image_files_from_path(output_dir / dir_choice)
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
            image_files = get_image_files_from_path(unrecognized_dir)
            num = input("抽样几张？(默认5): ").strip() or "5"
            image_files = random.sample(image_files, min(int(num), len(image_files)))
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
            classifier.process_images(image_files, not args.no_pause)
        else:
            print(f"错误: 无法从 '{args.path}' 获取图片")
    else:
        # 交互模式
        interactive_mode(classifier)


if __name__ == "__main__":
    main()
