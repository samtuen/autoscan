#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公共文件操作与交互辅助函数。

集中处理各脚本共用的错误场景：
1. 移动文件时不覆盖同名文件，失败时抛出异常而不是静默丢文件。
2. 目录扫描失败（权限、路径消失）时给出明确异常。
3. 交互式确认在无终端输入或用户中断时安全退出。
"""

from __future__ import annotations

import shutil
from pathlib import Path

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}


class ImageReadError(Exception):
    """图片无法读取或无法解码。"""


class FileMoveError(Exception):
    """文件移动失败。"""


class DirectoryScanError(Exception):
    """目录扫描失败。"""


def unique_target(target_dir: Path, name: str) -> Path:
    """返回目标目录中未被占用的路径，避免覆盖同名文件。"""
    target = target_dir / name
    stem, suffix = target.stem, target.suffix
    counter = 1
    while target.exists():
        target = target_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    return target


def move_file(source: Path, target_dir: Path) -> Path:
    """把文件移动到目标目录，返回实际写入的路径。

    Raises:
        FileMoveError: 创建目录或移动失败。
    """
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        target = unique_target(target_dir, source.name)
        shutil.move(str(source), str(target))
    except (OSError, shutil.Error) as exc:
        raise FileMoveError(f"移动 {source.name} 到 {target_dir} 失败: {exc}") from exc
    return target


def ensure_dir(path: Path) -> Path:
    """创建目录（含父目录），失败时抛出 OSError 并带上完整路径信息。"""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"创建目录 {path} 失败: {exc}") from exc
    return path


def list_images(folder: Path, suffixes: set[str] = IMAGE_SUFFIXES) -> list[Path]:
    """列出目录下的图片文件（已排序）。

    Raises:
        DirectoryScanError: 目录不存在或无法读取。
    """
    try:
        entries = list(folder.iterdir())
    except OSError as exc:
        raise DirectoryScanError(f"读取目录 {folder} 失败: {exc}") from exc

    images = []
    for entry in entries:
        try:
            is_file = entry.is_file()
        except OSError as exc:
            raise DirectoryScanError(f"检查 {entry} 失败: {exc}") from exc
        if is_file and entry.suffix.lower() in suffixes:
            images.append(entry)
    return sorted(images)


def count_images(folder: Path, suffixes: set[str] = IMAGE_SUFFIXES) -> int:
    """统计目录下的图片数量，目录不可读时抛出 DirectoryScanError。"""
    return len(list_images(folder, suffixes))


def confirm(prompt: str) -> bool:
    """交互式确认。没有可用输入或用户中断时视为取消。"""
    try:
        response = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消（没有读取到确认输入）")
        return False
    return response == 'y'


def prompt_text(prompt: str, default: str = "") -> str:
    """读取一行输入，无输入源或中断时返回默认值。"""
    try:
        response = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return response or default


def prompt_int(prompt: str, default: int | None = None) -> int | None:
    """读取整数输入，非法输入或无输入源时返回默认值。"""
    raw = prompt_text(prompt)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"无法识别的数字: {raw!r}，使用默认值 {default}")
        return default


def wait_for_exit(prompt: str = "\n按回车键退出...") -> None:
    """脚本结束时的暂停，在没有终端输入时直接返回。"""
    try:
        input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
