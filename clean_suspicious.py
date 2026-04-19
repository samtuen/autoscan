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

import shutil
import argparse
from pathlib import Path
from collections import defaultdict


def get_image_count(folder: Path) -> int:
    """获取文件夹中的图片数量"""
    if not folder.exists() or not folder.is_dir():
        return 0

    count = 0
    for f in folder.iterdir():
        if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
            count += 1
    return count


def scan_output_folder(output_dir: Path, threshold: int = 5) -> dict:
    """
    扫描 output 文件夹，找出图片数量少于阈值的子文件夹

    Returns:
        dict: {文件夹名: 图片数量}
    """
    if not output_dir.exists():
        print(f"错误: {output_dir} 文件夹不存在")
        return {}

    suspicious = {}
    total_folders = 0
    total_images = 0

    # 扫描所有子文件夹
    for item in output_dir.iterdir():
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


def move_images_to_root(source_folder: Path, target_folder: Path, dry_run: bool = False) -> int:
    """
    将源文件夹中的所有图片移动到目标文件夹

    Returns:
        int: 成功移动的图片数量
    """
    moved_count = 0
    image_files = [
        f for f in source_folder.iterdir()
        if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    ]

    for img_file in image_files:
        # 构建目标路径（如果重名则添加前缀）
        target_path = target_folder / img_file.name

        # 处理重名问题
        counter = 1
        original_target = target_path
        while target_path.exists():
            stem = original_target.stem
            suffix = original_target.suffix
            target_path = target_folder / f"{stem}_{counter}{suffix}"
            counter += 1

        if dry_run:
            print(f"    [预览] {img_file.name} -> {target_path.name}")
        else:
            try:
                shutil.move(str(img_file), str(target_path))
                moved_count += 1
            except Exception as e:
                print(f"    [错误] 移动失败 {img_file.name}: {e}")

    return moved_count


def clean_suspicious_folders(output_dir: Path, threshold: int = 5, dry_run: bool = False):
    """清理可疑分类文件夹"""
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
        return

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
    if not dry_run:
        response = input("确认执行？(y/n): ").strip().lower()
        if response != 'y':
            print("已取消")
            return

    # 创建待检查文件夹（可选，用于存放移出的图片）
    review_folder = output_dir / "_待检查_"
    if not dry_run:
        review_folder.mkdir(exist_ok=True)
        print(f"\n创建待检查文件夹: {review_folder}")

    # 执行移动
    print("\n开始处理...")
    print("-" * 60)

    total_moved = 0
    deleted_folders = []

    for folder_name, count in sorted_folders:
        source_folder = output_dir / folder_name

        print(f"\n处理 [{folder_name}] ({count} 张):")

        if dry_run:
            # 预览模式
            image_files = [
                f for f in source_folder.iterdir()
                if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
            ]
            for img_file in image_files:
                print(f"  [预览] {img_file.name}")
            total_moved += count
        else:
            # 实际移动到待检查文件夹
            target_folder = review_folder
            moved = move_images_to_root(source_folder, target_folder, dry_run=False)
            total_moved += moved

            # 删除空文件夹
            try:
                source_folder.rmdir()
                deleted_folders.append(folder_name)
                print(f"  ✓ 已移动 {moved} 张，已删除文件夹")
            except Exception as e:
                print(f"  ⚠ 已移动 {moved} 张，但删除文件夹失败: {e}")

    # 总结
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"  移动图片: {total_moved} 张")
    print(f"  删除文件夹: {len(deleted_folders)} 个")

    if not dry_run and review_folder.exists():
        print(f"\n所有可疑图片已移至: {review_folder}")
        print("请人工检查这些图片，确认无误后可以手动移动到正确分类")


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

    clean_suspicious_folders(
        output_dir=output_dir,
        threshold=args.threshold,
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
