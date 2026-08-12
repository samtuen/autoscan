#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理可疑分类脚本

功能：
1. 扫描 output 文件夹下的所有子文件夹
2. 对于图片数量少于指定数量（默认5张）的文件夹
3. 将图片移动到 output 根目录
4. 删除空文件夹

使用方法：
    python clean_suspicious.py              # 默认阈值5张
    python clean_suspicious.py --threshold 3  # 自定义阈值
    python clean_suspicious.py --dry-run     # 预览模式，不实际移动
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from file_ops import (
    DirectoryScanError,
    FileMoveError,
    confirm,
    ensure_dir,
    list_images,
    move_file,
)

CLEAN_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def get_image_files(folder: Path) -> list[Path]:
    """获取文件夹中的图片文件

    Raises:
        DirectoryScanError: 目录不存在或无法读取。
    """
    return list_images(folder, CLEAN_SUFFIXES)


def get_image_count(folder: Path) -> int:
    """获取文件夹中的图片数量"""
    return len(get_image_files(folder))


def scan_output_folder(output_dir: Path, threshold: int = 5) -> dict:
    """
    扫描 output 文件夹，找出图片数量少于阈值的子文件夹

    Returns:
        dict: {文件夹名: 图片数量}

    Raises:
        DirectoryScanError: output 目录不存在或无法读取。
    """
    if not output_dir.exists():
        raise DirectoryScanError(f"{output_dir} 文件夹不存在")

    suspicious = {}
    total_folders = 0
    total_images = 0

    try:
        entries = list(output_dir.iterdir())
    except OSError as exc:
        raise DirectoryScanError(f"读取目录 {output_dir} 失败: {exc}") from exc

    for item in entries:
        if item.is_dir():
            total_folders += 1
            count = get_image_count(item)
            total_images += count

            if 0 < count < threshold:  # 大于0但小于阈值
                suspicious[item.name] = count

    # 显示统计信息
    print(f"\n扫描结果:")
    print(f"  总文件夹数: {total_folders}")
    print(f"  总图片数: {total_images}")
    print(f"  可疑文件夹数: {len(suspicious)} (图片 < {threshold}张)")

    return suspicious


def move_images_to_root(source_folder: Path, target_folder: Path) -> tuple[int, int]:
    """
    将源文件夹中的所有图片移动到目标文件夹

    Returns:
        tuple[int, int]: (成功移动数量, 失败数量)
    """
    moved_count = 0
    failed_count = 0

    for img_file in get_image_files(source_folder):
        try:
            move_file(img_file, target_folder)
            moved_count += 1
        except FileMoveError as exc:
            print(f"    [错误] {exc}", file=sys.stderr, flush=True)
            failed_count += 1

    return moved_count, failed_count


def clean_suspicious_folders(output_dir: Path, threshold: int = 5, dry_run: bool = False) -> int:
    """清理可疑分类文件夹

    Returns:
        int: 失败的操作数量（0 表示全部成功）。

    Raises:
        DirectoryScanError: 目录不存在或无法读取。
    """
    print("=" * 60)
    print("清理可疑分类脚本")
    print("=" * 60)
    print(f"目标文件夹: {output_dir}")
    print(f"阈值: 少于 {threshold} 张图片的文件夹将被清理")
    print(f"模式: {'预览模式（不会实际移动）' if dry_run else '执行模式'}")
    print("=" * 60)

    # 扫描
    suspicious = scan_output_folder(output_dir, threshold)

    if not suspicious:
        print("\n没有需要清理的文件夹")
        return 0

    # 显示可疑文件夹列表
    print(f"\n将处理以下 {len(suspicious)} 个文件夹:")
    print("-" * 60)

    # 按图片数量排序
    sorted_folders = sorted(suspicious.items(), key=lambda x: x[1])

    total_to_move = 0
    for folder_name, count in sorted_folders:
        print(f"  {folder_name}: {count} 张")
        total_to_move += count

    print("-" * 60)
    print(f"总共将移动 {total_to_move} 张图片")
    print()

    # 确认
    if not dry_run and not confirm("确认执行？(y/n): "):
        print("已取消")
        return 0

    # 创建待检查文件夹（可选，用于存放移出的图片）
    review_folder = output_dir / "_待检查_"
    if not dry_run:
        ensure_dir(review_folder)
        print(f"\n创建待检查文件夹: {review_folder}")

    # 执行移动
    print("\n开始处理...")
    print("-" * 60)

    total_moved = 0
    total_failed = 0
    deleted_folders = []

    for folder_name, count in sorted_folders:
        source_folder = output_dir / folder_name

        print(f"\n处理 [{folder_name}] ({count} 张):")

        if dry_run:
            for img_file in get_image_files(source_folder):
                print(f"  [预览] {img_file.name}")
            total_moved += count
            continue

        moved, failed = move_images_to_root(source_folder, review_folder)
        total_moved += moved
        total_failed += failed

        if failed:
            print(f"  ⚠ 已移动 {moved} 张，{failed} 张移动失败，保留原文件夹")
            continue

        # 删除空文件夹
        try:
            source_folder.rmdir()
            deleted_folders.append(folder_name)
            print(f"  ✓ 已移动 {moved} 张，已删除文件夹")
        except OSError as exc:
            total_failed += 1
            print(f"  ⚠ 已移动 {moved} 张，但删除文件夹失败: {exc}", file=sys.stderr)

    # 总结
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"  移动图片: {total_moved} 张")
    print(f"  删除文件夹: {len(deleted_folders)} 个")
    if total_failed:
        print(f"  失败操作: {total_failed} 个（详见上面的错误行）")

    if not dry_run and review_folder.exists():
        print(f"\n所有可疑图片已移至: {review_folder}")
        print("请人工检查这些图片，确认无误后可以手动移动到正确分类")

    return total_failed


def main():
    parser = argparse.ArgumentParser(
        description='清理可疑分类（图片数量少的文件夹）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  python clean_suspicious.py                  # 使用默认阈值5张
  python clean_suspicious.py --threshold 3    # 自定义阈值为3张
  python clean_suspicious.py --dry-run        # 预览模式，不实际移动
        '''
    )

    parser.add_argument(
        '--threshold', '-t',
        type=int,
        default=5,
        help='图片数量阈值（默认5）- 少于此数的文件夹将被清理'
    )

    parser.add_argument(
        '--dry-run', '-d',
        action='store_true',
        help='预览模式，只显示将要处理的文件夹，不实际移动文件'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output',
        help='output文件夹路径（默认: output）'
    )

    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.threshold < 1:
        print(f"错误: 阈值必须大于 0，当前为 {args.threshold}", file=sys.stderr)
        return 2

    try:
        failed = clean_suspicious_folders(
            output_dir=output_dir,
            threshold=args.threshold,
            dry_run=args.dry_run
        )
    except (DirectoryScanError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
