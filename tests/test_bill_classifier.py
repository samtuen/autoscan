#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bill_classifier.py / bill_classifier_enhanced.py 的批处理流程测试。"""

import importlib
from collections import defaultdict

import pytest
from conftest import requires_easyocr_stub

MODULES = [
    ("bill_classifier", "FixedClassifier", {"width_ths": 0.5, "height_ths": 0.5}),
    (
        "bill_classifier_enhanced",
        "EnhancedClassifier",
        {"width_ths": 0.6, "height_ths": 0.6, "beamWidth": 10},
    ),
]


@pytest.fixture(params=MODULES, ids=[name for name, _, _ in MODULES])
def case(request):
    module_name, class_name, expected_params = request.param
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    instance = cls.__new__(cls)
    instance.classification_counts = defaultdict(int)
    instance.reader = _StubReader()
    return module, cls, instance, expected_params


class _StubReader:
    def __init__(self):
        self.results = []
        self.calls = []

    def readtext(self, img, **kwargs):
        self.calls.append(kwargs)
        return self.results


@requires_easyocr_stub
def test_init_creates_reader_with_expected_ocr_params(case, image_factory):
    module, cls, _, expected_params = case
    classifier = cls()

    classifier.extract_number_from_region(image_factory(10, 10), "全图")

    assert classifier.reader.languages == ["en"]
    assert classifier.reader.gpu is True
    assert classifier.classification_counts == {}
    for key, value in expected_params.items():
        assert classifier.reader.calls[0][key] == value


def test_process_images_creates_directories_when_missing(case, tmp_path, monkeypatch, capsys):
    _, _, classifier, _ = case
    monkeypatch.chdir(tmp_path)

    classifier.process_images()

    assert (tmp_path / "photos").is_dir()
    assert (tmp_path / "output").is_dir()
    assert (tmp_path / "unrecognized").is_dir()
    out = capsys.readouterr().out
    assert "找到 0 张图片" in out
    assert "photos文件夹中没有找到图片文件" in out


def test_process_images_sorts_by_prefix_and_moves_files(
    case, tmp_path, fake_image_writer, monkeypatch, capsys
):
    _, _, classifier, _ = case
    photos = tmp_path / "photos"
    fake_image_writer(photos / "a.jpg")
    fake_image_writer(photos / "b.png")
    (photos / "notes.txt").write_text("ignored")

    numbers = iter(["WG06988685", "C8E053643"])
    monkeypatch.setattr(
        classifier,
        "extract_bill_number",
        lambda img: ((next(numbers), 0.9, []), "左下1/4"),
    )

    classifier.process_images(
        input_dir=str(photos),
        output_dir=str(tmp_path / "output"),
        unrecognized_dir=str(tmp_path / "unrecognized"),
    )

    assert (tmp_path / "output" / "WG069" / "a.jpg").exists()
    assert (tmp_path / "output" / "C8E05" / "b.png").exists()
    assert (photos / "notes.txt").exists()
    assert dict(classifier.classification_counts) == {"WG069": 1, "C8E05": 1}

    out = capsys.readouterr().out
    assert "成功分类: 2 张 (100.0%)" in out
    assert "可疑分类 (少于3张)" in out
    assert "! WG069: 1 张" in out


def test_process_images_moves_unreadable_and_unrecognized(
    case, tmp_path, fake_image_writer, monkeypatch, capsys
):
    _, _, classifier, _ = case
    photos = tmp_path / "photos"
    fake_image_writer(photos / "good.jpg")
    (photos / "broken.jpg").write_bytes(b"not an image")

    monkeypatch.setattr(classifier, "extract_bill_number", lambda img: (None, ""))

    classifier.process_images(
        input_dir=str(photos),
        output_dir=str(tmp_path / "output"),
        unrecognized_dir=str(tmp_path / "unrecognized"),
    )

    unrecognized = tmp_path / "unrecognized"
    assert sorted(p.name for p in unrecognized.iterdir()) == ["broken.jpg", "good.jpg"]
    assert dict(classifier.classification_counts) == {}

    out = capsys.readouterr().out
    assert "X 无法读取" in out
    assert "X 未识别" in out
    assert "识别失败: 2 张 (100.0%)" in out


def test_process_images_reports_no_suspicious_folders(
    case, tmp_path, fake_image_writer, monkeypatch, capsys
):
    _, _, classifier, _ = case
    photos = tmp_path / "photos"
    for index in range(3):
        fake_image_writer(photos / f"{index}.jpg")

    monkeypatch.setattr(
        classifier,
        "extract_bill_number",
        lambda img: (("WG06988685", 0.9, []), "左下1/4"),
    )

    classifier.process_images(
        input_dir=str(photos),
        output_dir=str(tmp_path / "output"),
        unrecognized_dir=str(tmp_path / "unrecognized"),
    )

    out = capsys.readouterr().out
    assert "WG069: 3 张" in out
    assert out.rstrip().endswith("无")


@requires_easyocr_stub
def test_main_runs_end_to_end(case, tmp_path, monkeypatch, capsys):
    module, _, _, _ = case
    monkeypatch.chdir(tmp_path)

    module.main()

    out = capsys.readouterr().out
    assert "找到 0 张图片" in out
    assert (tmp_path / "output").is_dir()
