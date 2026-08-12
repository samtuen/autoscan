#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四个分类器脚本共享的识别逻辑测试。

四个脚本的 OCR 后处理策略是同一套代码的不同副本，这里用参数化统一覆盖，
保证任何一份副本被改动时都能被测到。
"""

import importlib

import pytest

MODULES = [
    ("bill_classifier", "FixedClassifier"),
    ("bill_classifier_enhanced", "EnhancedClassifier"),
    ("bill_classifier_diagnostic", "DiagnosticClassifier"),
    ("bill_classifier_precision", "PrecisionClassifier"),
]


@pytest.fixture(params=MODULES, ids=[name for name, _ in MODULES])
def classifier(request):
    """构造一个不触发 EasyOCR 初始化的分类器实例。"""
    module_name, class_name = request.param
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)

    instance = cls.__new__(cls)
    instance.reader = _RecordingReader()
    instance.module = module
    if hasattr(cls, "process_images"):
        from collections import defaultdict

        instance.classification_counts = defaultdict(int)
    return instance


class _RecordingReader:
    def __init__(self):
        self.results = []
        self.calls = []
        self.error = None

    def readtext(self, img, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.results


def ocr(*texts_and_confidences):
    return [([[0, 0], [1, 1]], text, conf) for text, conf in texts_and_confidences]


def extract(classifier, img, region_name=""):
    """兼容 diagnostic 版本额外的 verbose 参数。"""
    if classifier.__class__.__name__ == "DiagnosticClassifier":
        return classifier.extract_number_from_region(img, region_name, verbose=False)
    return classifier.extract_number_from_region(img, region_name)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("WG06988685", "WG06988685"),  # AA + 8 位
        ("XX1234567", "XX1234567"),  # AA + 7 位
        ("ABC123456", "ABC123456"),  # AAA + 6 位
        ("A12345678", "A12345678"),  # A + 8 位
        ("AB123456", "AB123456"),  # AA + 6 位
        ("PREFIX WG06988685", "WG06988685"),  # 前缀噪声
        ("AB12345", None),  # 数字太少
        ("wg06988685", None),  # 小写不匹配（调用方负责转大写）
        ("", None),
    ],
)
def test_try_match_patterns(classifier, text, expected):
    assert classifier.try_match_patterns(text) == expected


def test_read_image_uses_binary_safe_path(classifier, tmp_path, fake_image_writer):
    path = tmp_path / "中文名.jpg"
    fake_image_writer(path, width=40, height=20)

    img = classifier.read_image(path)

    assert img is not None
    assert img.shape[:2] == (20, 40)


def test_read_image_returns_none_for_broken_file(classifier, tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")

    assert classifier.read_image(path) is None


def test_extract_number_from_region_no_ocr_results(classifier, image_factory):
    classifier.reader.results = []

    assert extract(classifier, image_factory(10, 10)) == (None, 0, [])


def test_extract_strategy1_direct_match(classifier, image_factory):
    classifier.reader.results = ocr(("noise", 0.1), ("wg 06988685", 0.9))

    number, confidence, results = extract(classifier, image_factory(10, 10))

    assert number == "WG06988685"
    assert confidence == 0.9
    assert results == classifier.reader.results


def test_extract_strategy2_light_correction(classifier, image_factory):
    classifier.reader.results = ocr(("WG-0698868|", 0.8),)

    number, confidence, _ = extract(classifier, image_factory(10, 10))

    assert number == "WG06988681"
    assert confidence == 0.8


def test_extract_strategy3_full_correction(classifier, image_factory):
    classifier.reader.results = ocr(("WGO69BB685", 0.7),)

    number, confidence, _ = extract(classifier, image_factory(10, 10))

    assert number == "WG06988685"
    assert confidence == 0.7


def test_extract_strategy4_joined_text(classifier, image_factory):
    classifier.reader.results = ocr(("WG069", 0.4), ("88685", 0.6))

    number, confidence, _ = extract(classifier, image_factory(10, 10))

    assert number == "WG06988685"
    assert confidence == pytest.approx(0.5)


def test_extract_strategy5_joined_text_with_correction(classifier, image_factory):
    classifier.reader.results = ocr(("WG-069", 0.4), ("8868|", 0.8))

    number, confidence, _ = extract(classifier, image_factory(10, 10))

    assert number == "WG06988681"
    assert confidence == pytest.approx(0.6)


def test_extract_returns_none_when_nothing_matches(classifier, image_factory):
    classifier.reader.results = ocr(("HELLO", 0.9), ("WORLD", 0.9))

    assert extract(classifier, image_factory(10, 10)) == (None, 0, [])


def test_extract_swallows_ocr_errors(classifier, image_factory):
    classifier.reader.error = RuntimeError("cuda oom")

    assert extract(classifier, image_factory(10, 10), "左下1/4") == (None, 0, [])


def test_extract_bill_number_picks_highest_confidence_region(classifier, image_factory):
    confidences = iter([0.2, 0.9, 0.5, 0.4, 0.3])
    seen_shapes = []

    def readtext(img, **kwargs):
        seen_shapes.append(img.shape[:2])
        return ocr(("WG06988685", next(confidences)))

    classifier.reader.readtext = readtext

    result, region = call_extract_bill_number(classifier, image_factory(100, 200))

    assert result[0] == "WG06988685"
    assert result[1] == 0.9
    assert region == "左下中下部"
    assert len(seen_shapes) == 5


def test_extract_bill_number_without_any_match(classifier, image_factory):
    classifier.reader.results = ocr(("NOPE", 0.9))

    result, region = call_extract_bill_number(classifier, image_factory(100, 200))

    assert result is None
    assert region == ""


def test_extract_bill_number_skips_empty_crops(classifier, image_factory):
    classifier.reader.results = ocr(("WG06988685", 0.9))

    result, region = call_extract_bill_number(classifier, image_factory(1, 1))

    # 1x1 图片时宽度为 0 的裁剪区域会被跳过，第一个非空区域给出结果
    assert result[0] == "WG06988685"
    assert region == "左下半部分"


def call_extract_bill_number(classifier, img):
    if classifier.__class__.__name__ == "DiagnosticClassifier":
        return classifier.extract_bill_number(img, verbose=False)
    return classifier.extract_bill_number(img)


def test_patterns_and_corrections_are_consistent_across_copies():
    modules = [importlib.import_module(name) for name, _ in MODULES]
    patterns = {tuple(p.pattern for p in m.BILL_NUMBER_PATTERNS) for m in modules}
    corrections = {tuple(sorted(m.COMMON_CORRECTIONS.items())) for m in modules}

    assert len(patterns) == 1
    assert len(corrections) == 1
