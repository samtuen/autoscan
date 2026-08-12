#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bill_classifier_precision.py 的测试：路径解析、运行环境诊断和批处理。"""

import sys
import types
from collections import defaultdict
from pathlib import Path

import pytest
from conftest import requires_easyocr_stub

import bill_classifier_precision as bcp


@pytest.fixture
def classifier():
    instance = bcp.PrecisionClassifier.__new__(bcp.PrecisionClassifier)
    instance.classification_counts = defaultdict(int)
    instance.reader = _StubReader()
    return instance


class _StubReader:
    def __init__(self):
        self.results = []
        self.calls = []

    def readtext(self, img, **kwargs):
        self.calls.append(kwargs)
        return self.results


def test_resolve_path_relative_is_anchored_to_script_dir():
    assert bcp.resolve_path("photos") == bcp.SCRIPT_DIR / "photos"
    assert bcp.resolve_path(Path("a/b")) == bcp.SCRIPT_DIR / "a" / "b"


def test_resolve_path_absolute_is_unchanged(tmp_path):
    assert bcp.resolve_path(tmp_path) == tmp_path
    assert bcp.resolve_path(str(tmp_path / "photos")) == tmp_path / "photos"


def test_detect_runtime_reports_interpreter_and_no_cuda(monkeypatch):
    fake_torch = types.SimpleNamespace(
        __version__="9.9.9",
        cuda=types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda i: "x"),
    )
    monkeypatch.setattr(bcp, "torch", fake_torch)

    info = bcp.detect_runtime()

    assert info["python_executable"] == sys.executable
    assert info["python_version"] == sys.version.split()[0]
    assert info["script_dir"] == str(bcp.SCRIPT_DIR)
    assert info["torch_version"] == "9.9.9"
    assert info["cuda_available"] is False
    assert info["cuda_device_name"] == "CPU"


def test_detect_runtime_reports_cuda_device(monkeypatch):
    fake_torch = types.SimpleNamespace(
        __version__="2.0.0",
        cuda=types.SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda index: f"GPU-{index}"
        ),
    )
    monkeypatch.setattr(bcp, "torch", fake_torch)

    info = bcp.detect_runtime()

    assert info["cuda_available"] is True
    assert info["cuda_device_name"] == "GPU-0"


def test_detect_runtime_without_torch(monkeypatch):
    monkeypatch.setattr(bcp, "torch", None)

    info = bcp.detect_runtime()

    assert info["torch_version"] == "import-failed"
    assert info["cuda_available"] is False


@requires_easyocr_stub
def test_init_falls_back_to_cpu_and_warns(monkeypatch, capsys):
    monkeypatch.setattr(
        bcp,
        "detect_runtime",
        lambda: {
            "python_executable": "py",
            "python_version": "3.10.0",
            "cwd": "/tmp",
            "script_dir": "/tmp",
            "torch_version": "2.0.0",
            "cuda_available": False,
            "cuda_device_name": "CPU",
        },
    )

    classifier = bcp.PrecisionClassifier(prefer_gpu=True)

    assert classifier.use_gpu is False
    assert classifier.reader.gpu is False
    out = capsys.readouterr().out
    assert "EasyOCR Device: CPU" in out
    assert "Warning" in out


@requires_easyocr_stub
def test_init_uses_gpu_when_available(monkeypatch, capsys):
    monkeypatch.setattr(
        bcp,
        "detect_runtime",
        lambda: {
            "python_executable": "py",
            "python_version": "3.10.0",
            "cwd": "/tmp",
            "script_dir": "/tmp",
            "torch_version": "2.0.0",
            "cuda_available": True,
            "cuda_device_name": "GPU-0",
        },
    )

    classifier = bcp.PrecisionClassifier(prefer_gpu=True)

    assert classifier.use_gpu is True
    assert classifier.reader.gpu is True
    out = capsys.readouterr().out
    assert "EasyOCR Device: GPU" in out
    assert "Warning" not in out


def test_extract_number_from_region_uses_high_precision_params(classifier, image_factory):
    classifier.reader.results = []

    classifier.extract_number_from_region(image_factory(10, 10), "全图")

    params = classifier.reader.calls[0]
    assert params["width_ths"] == 0.7
    assert params["height_ths"] == 0.7
    assert params["beamWidth"] == 15


def test_extract_number_from_region_logs_ocr_failure(classifier, image_factory, capsys):
    def boom(img, **kwargs):
        raise RuntimeError("cuda oom")

    classifier.reader.readtext = boom

    assert classifier.extract_number_from_region(image_factory(10, 10), "左下1/4") == (None, 0, [])
    assert "[WARN] OCR region failed (左下1/4): cuda oom" in capsys.readouterr().out


def test_extract_number_from_region_logs_unknown_region(classifier, image_factory, capsys):
    classifier.reader.readtext = lambda img, **kwargs: (_ for _ in ()).throw(ValueError("bad"))

    classifier.extract_number_from_region(image_factory(10, 10))

    assert "unknown" in capsys.readouterr().out


def test_process_images_classifies_and_reports_timing(
    classifier, tmp_path, fake_image_writer, monkeypatch, capsys
):
    photos = tmp_path / "photos"
    fake_image_writer(photos / "a.jpg")
    fake_image_writer(photos / "b.jpg")
    (photos / "skip.txt").write_text("x")

    numbers = iter(["WG06988685", None])
    monkeypatch.setattr(
        classifier,
        "extract_bill_number",
        lambda img: ((lambda n: ((n, 0.9, []), "左下1/4") if n else (None, ""))(next(numbers))),
    )

    classifier.process_images(
        input_dir=photos,
        output_dir=tmp_path / "output",
        unrecognized_dir=tmp_path / "unrecognized",
    )

    assert (tmp_path / "output" / "WG069" / "a.jpg").exists()
    assert (tmp_path / "unrecognized" / "b.jpg").exists()
    assert dict(classifier.classification_counts) == {"WG069": 1}

    out = capsys.readouterr().out
    assert "成功分类: 1 张 (50.0%)" in out
    assert "识别失败: 1 张 (50.0%)" in out
    assert "平均每张" in out
    assert "! WG069: 1 张" in out


def test_process_images_moves_unreadable_image(classifier, tmp_path, capsys):
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "broken.jpg").write_bytes(b"not an image")

    classifier.process_images(
        input_dir=photos,
        output_dir=tmp_path / "output",
        unrecognized_dir=tmp_path / "unrecognized",
    )

    assert (tmp_path / "unrecognized" / "broken.jpg").exists()
    assert "X 无法读取" in capsys.readouterr().out


def test_process_images_returns_early_without_images(classifier, tmp_path, capsys):
    classifier.process_images(
        input_dir=tmp_path / "photos",
        output_dir=tmp_path / "output",
        unrecognized_dir=tmp_path / "unrecognized",
    )

    out = capsys.readouterr().out
    assert "找到 0 张图片" in out
    assert "处理完成" not in out
    assert (tmp_path / "output").is_dir()


def test_process_images_reports_no_suspicious_folder(
    classifier, tmp_path, fake_image_writer, monkeypatch, capsys
):
    photos = tmp_path / "photos"
    for index in range(3):
        fake_image_writer(photos / f"{index}.jpg")
    monkeypatch.setattr(
        classifier, "extract_bill_number", lambda img: (("WG06988685", 0.9, []), "全图")
    )

    classifier.process_images(
        input_dir=photos,
        output_dir=tmp_path / "output",
        unrecognized_dir=tmp_path / "unrecognized",
    )

    assert capsys.readouterr().out.rstrip().endswith("无")


def test_parse_args_defaults_and_overrides(monkeypatch):
    monkeypatch.setattr("sys.argv", ["bill_classifier_precision.py"])
    args = bcp.parse_args()
    assert (args.input_dir, args.output_dir, args.unrecognized_dir, args.cpu) == (
        "photos",
        "output",
        "unrecognized",
        False,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "bill_classifier_precision.py",
            "--input-dir",
            "in",
            "--output-dir",
            "out",
            "--unrecognized-dir",
            "bad",
            "--cpu",
        ],
    )
    args = bcp.parse_args()
    assert (args.input_dir, args.output_dir, args.unrecognized_dir, args.cpu) == (
        "in",
        "out",
        "bad",
        True,
    )


@requires_easyocr_stub
def test_main_forwards_cpu_flag_and_dirs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "bill_classifier_precision.py",
            "--cpu",
            "--input-dir",
            str(tmp_path / "photos"),
            "--output-dir",
            str(tmp_path / "output"),
            "--unrecognized-dir",
            str(tmp_path / "unrecognized"),
        ],
    )

    captured = {}
    real_init = bcp.PrecisionClassifier.__init__

    def spy_init(self, prefer_gpu=True):
        captured["prefer_gpu"] = prefer_gpu
        real_init(self, prefer_gpu=prefer_gpu)

    monkeypatch.setattr(bcp.PrecisionClassifier, "__init__", spy_init)

    bcp.main()

    assert captured["prefer_gpu"] is False
    assert (tmp_path / "output").is_dir()
    assert "找到 0 张图片" in capsys.readouterr().out
