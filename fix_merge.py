#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案1：后处理合并脚本

运行在OCR识别完成后，自动合并可能的错误分类。
不修改OCR逻辑，安全可靠。
"""

import shutil
import argparse
from pathlib import Path
from collections import defaultdict


# 易混淆字符对（按优先级排序）
# 格式：(正确字符, 错误字符)
CONFUSION_FIXES = [
    ('G', '6'),  # G经常被识别成6
    ('0', 'O'),  # 0和O混淆
]


def get_image_count(folder: Path) -> int:
    """获取文件夹中的图片数量"""
    if not folder.exists():
        return 0
    return len([f for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}])


def find_similar_folders(output_dir: Path) -> list:
    """
    找出可能需要合并的文件夹

    Returns: [(正确文件夹, 错误文件夹列表)]
    """
    folders = {}
    for item in output_dir.iterdir():
        if item.is_dir():
            count = get_image_count(item)
            if count > 0:
                folders[item.name] = count

    merge_groups = []

    for folder_name, count in folders.items():
        # 检查所有可能的混淆
        for correct_char, wrong_char in CONFUSION_FIXES:
            # 尝试每个位置
            for pos in range(min(5, len(folder_name))):
                # 构建可能正确的名称
                if folder_name[pos] == wrong_char:
                    correct_name = folder_name[:pos] + correct_char + folder_name[pos+1:]

                    # 如果正确名称存在，说明可能是混淆
                    if correct_name in folders:
                        merge_groups.append({
                            'correct': correct_name,
                            'wrong': folder_name,
                            'correct_count': folders[correct_name],
                            'wrong_count': count,
                            'position': pos,
                            'confusion': (correct_char, wrong_char)
                        })
                        break  # 找到一个就跳出

    return merge_groups


def merge_folders(source: Path, target: Path, dry_run: bool = False) -> int:
    """合并文件夹：将source中的所有图片移动到target"""
    moved = 0
    for img_file in source.iterdir():
        if not img_file.is_file():
            continue
        if img_file.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp'}:
            continue

        # 处理重名
        target_path = target / img_file.name
        counter = 1
        while target_path.exists():
            stem = img_file.stem
            suffix = img_file.suffix
            target_path = target / f"{stem}_{counter}{suffix}"
            counter += 1

        if dry_run:
            print(f"  [预览] {img_file.name} -> {target_path.name}")
        else:
            try:
                shutil.move(str(img_file), str(target_path))
                moved += 1
            except Exception as e:
                print(f"  [错误] 移动失败: {e}")

    return moved


def main():
    parser = argparse.ArgumentParser(
        description='后处理合并：自动合并可能的错误分类',
        epilog='''
使用示例:
  python fix_merge.py --dry-run        # 预览模式
  python fix_merge.py                  # 执行合并
  python fix_merge.py --confidence 0.7 # 只合并置信度高的（正确>错误*0.7）
        '''
    )

    parser.add_argument(
        '--output', '-o',
        default='output',
        help='output文件夹路径'
    )

    parser.add_argument(
        '--dry-run', '-d',
        action='store_true',
        help='预览模式，不实际移动文件'
    )

    parser.add_argument(
        '--confidence', '-c',
        type=float,
        default=0.5,
        help='合并置信度阈值（默认0.5），只合并当正确数量>错误数量*阈值时'
    )

    parser.add_argument(
        '--force-all', '-f',
        action='store_true',
        help='强制合并所有可疑情况，忽略置信度检查'
    )

    args = parser.parse_args()

    output_dir = Path(args.output)

    if not output_dir.exists():
        print(f"错误: {output_dir} 不存在")
        return

    print("=" * 60)
    print("后处理合并脚本")
    print("=" * 60)
    print(f"目标文件夹: {output_dir}")
    print(f"模式: {'预览' if args.dry_run else '执行'}")
    print("=" * 60)
    print()

    # 找出需要合并的文件夹
    merge_groups = find_similar_folders(output_dir)

    if not merge_groups:
        print("未发现需要合并的文件夹")
        return

    # 显示结果
    print(f"发现 {len(merge_groups)} 组可能需要合并:")
    print("-" * 60)

    for group in merge_groups:
        correct = group['correct']
        wrong = group['wrong']
        correct_count = group['correct_count']
        wrong_count = group['wrong_count']
        pos = group['position']
        correct_char, wrong_char = group['confusion']

        ratio = wrong_count / correct_count if correct_count > 0 else 0

        print(f"\n{correct} ({correct_count}张) vs {wrong} ({wrong_count}张)")
        print(f"  位置{pos}: '{wrong_char}' 应该是 '{correct_char}'")
        print(f"  错误/正确比例: {ratio:.2f}")

        # 判断是否建议合并
        if args.force_all or correct_count >= wrong_count * args.confidence:
            print(f"  -> 建议: 合并 ({wrong} -> {correct})")
            group['should_merge'] = True
        else:
            print(f"  -> 建议: 跳过 (不确定{correct}是否正确)")
            group['should_merge'] = False

    print("\n" + "=" * 60)

    # 确认
    if not args.dry_run:
        to_merge = [g for g in merge_groups if g['should_merge']]
        if not to_merge:
            print("没有需要合并的文件夹")
            return

        print(f"\n将合并 {len(to_merge)} 组文件夹:")
        for g in to_merge:
            print(f"  {g['wrong']} -> {g['correct']}")

        response = input("\n确认执行？(y/n): ").strip().lower()
        if response != 'y':
            print("已取消")
            return

    # 执行合并
    print("\n开始处理...")
    print("-" * 60)

    total_moved = 0
    deleted_folders = []

    for group in merge_groups:
        if not group['should_merge']:
            continue

        wrong_folder = output_dir / group['wrong']
        correct_folder = output_dir / group['correct']

        print(f"\n合并: {group['wrong']} -> {group['correct']}")

        if args.dry_run:
            # 预览
            count = get_image_count(wrong_folder)
            print(f"  [预览] 将移动 {count} 张图片")
            total_moved += count
        else:
            # 实际合并
            moved = merge_folders(wrong_folder, correct_folder, dry_run=False)
            total_moved += moved

            # 删除空文件夹
            try:
                wrong_folder.rmdir()
                deleted_folders.append(group['wrong'])
                print(f"  ✓ 已移动 {moved} 张，已删除文件夹")
            except Exception as e:
                print(f"  ⚠ 已移动 {moved} 张，但删除文件夹失败: {e}")

    print("\n" + "=" * 60)
    print("处理完成！")
    print(f"  移动图片: {total_moved} 张")
    print(f"  删除文件夹: {len(deleted_folders)} 个")
    print("=" * 60)


if __name__ == "__main__":
    main()
