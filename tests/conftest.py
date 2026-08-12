#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共享测试夹具。

被测脚本在模块级别 import cv2 / easyocr / torch，这些依赖体积很大且需要下载模型，
所以在缺失时用轻量替身注入 sys.modules，使单元测试可以在纯 CPU 环境快速运行。
"""

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_cv2_stub():
    module = types.ModuleType("cv2")
    module.IMREAD_COLOR = 1

    def imdecode(buf, flags):
        data = bytes(np.asarray(buf, dtype=np.uint8).tobytes())
        if not data.startswith(b"IMG:"):
            return None
        height, width = (int(part) for part in data[4:].split(b"x"))
        return np.zeros((height, width, 3), dtype=np.uint8)

    module.imdecode = imdecode
    module.putText = lambda *args, **kwargs: None
    module.FONT_HERSHEY_SIMPLEX = 0
    sys.modules["cv2"] = module


def _install_easyocr_stub():
    module = types.ModuleType("easyocr")

    class Reader:
        instances = []

        def __init__(self, languages, gpu=False, verbose=True):
            self.languages = languages
            self.gpu = gpu
            self.verbose = verbose
            self.calls = []
            self.results = []
            Reader.instances.append(self)

        def readtext(self, img, **kwargs):
            self.calls.append(kwargs)
            return self.results

    module.Reader = Reader
    sys.modules["easyocr"] = module


def _install_torch_stub():
    module = types.ModuleType("torch")
    module.__version__ = "0.0.0-stub"
    cuda = types.SimpleNamespace(
        is_available=lambda: False,
        get_device_name=lambda index: "stub-device",
    )
    module.cuda = cuda
    sys.modules["torch"] = module


STUBBED = set()

for name, installer in (
    ("cv2", _install_cv2_stub),
    ("easyocr", _install_easyocr_stub),
    ("torch", _install_torch_stub),
):
    try:
        importlib.import_module(name)
    except Exception:
        installer()
        STUBBED.add(name)

# 真实 easyocr 会下载模型，涉及真实 Reader 初始化的测试只在使用替身时运行
requires_easyocr_stub = pytest.mark.skipif(
    "easyocr" not in STUBBED,
    reason="需要 easyocr 替身，真实 easyocr 会下载模型",
)


def make_image(width, height):
    """生成一张纯色图片，用于裁剪逻辑测试。"""
    return np.zeros((height, width, 3), dtype=np.uint8)


def write_fake_image(path, width=40, height=20):
    """写出一个能被 cv2 替身解码的假图片；真 cv2 环境下写出真实 PNG。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = sys.modules["cv2"]
    if getattr(cv2, "__file__", None) is None:
        path.write_bytes(f"IMG:{height}x{width}".encode())
    else:
        import cv2 as real_cv2

        real_cv2.imwrite(str(path), make_image(width, height))
    return path


@pytest.fixture
def image_factory():
    return make_image


@pytest.fixture
def fake_image_writer():
    return write_fake_image


def touch_images(folder, names):
    """在 folder 下创建若干空文件（只关心后缀和数量的测试用）。"""
    folder.mkdir(parents=True, exist_ok=True)
    created = []
    for name in names:
        target = folder / name
        target.write_bytes(b"")
        created.append(target)
    return created


@pytest.fixture
def images_in():
    return touch_images
