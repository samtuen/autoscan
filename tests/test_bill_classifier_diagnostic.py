#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bill_classifier_diagnostic.py 的测试：文件收集、单图诊断和交互模式。"""

import pytest
from conftest import requires_easyocr_stub

import bill_classifier_diagnostic as bcd


@pytest.fixture
def classifier():
    instance = bcd.DiagnosticClassifier.__new__(bcd.DiagnosticClassifier)
    instance.reader = _StubReader()
    return instance


class _StubReader:
    def __init__(self):
        self.results = []

    def readtext(self, img, **kwargs):
        return self.results


def ocr(*texts_and_confidences):
    return [([[0, 0], [1, 1]], text, conf) for text, conf in texts_and_confidences]


@requires_easyocr_stub
def test_init_prints_progress(capsys):
    classifier = bcd.DiagnosticClassifier()

    assert classifier.reader.languages == ["en"]
    assert "初始化完成" in capsys.readouterr().out


def test_get_image_files_from_path_missing(tmp_path, capsys):
    assert bcd.get_image_files_from_path(str(tmp_path / "nope")) == []
    assert "路径不存在" in capsys.readouterr().out


def test_get_image_files_from_path_single_file(tmp_path):
    path = tmp_path / "a.jpg"
    path.write_bytes(b"")

    assert bcd.get_image_files_from_path(str(path)) == [path]


def test_get_image_files_from_path_folder_is_sorted_and_filtered(tmp_path, images_in):
    images_in(tmp_path, ["b.jpg", "a.PNG", "c.bmp", "notes.txt"])
    (tmp_path / "sub").mkdir()

    files = bcd.get_image_files_from_path(str(tmp_path))

    assert [f.name for f in files] == ["a.PNG", "b.jpg", "c.bmp"]


def test_extract_number_from_region_verbose_output(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WG06988685", 0.6),)

    number, confidence, _ = classifier.extract_number_from_region(
        image_factory(10, 10), "左下1/4", verbose=True
    )

    out = capsys.readouterr().out
    assert number == "WG06988685"
    assert "OCR检测到 1 个文本" in out
    assert "直接匹配成功: WG06988685" in out


def test_extract_number_from_region_verbose_no_text(classifier, image_factory, capsys):
    classifier.reader.results = []

    assert classifier.extract_number_from_region(image_factory(10, 10), "全图", verbose=True) == (
        None,
        0,
        [],
    )
    assert "未检测到任何文字" in capsys.readouterr().out


def test_extract_number_from_region_verbose_failure_path(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("HELLO|", 0.5), ("WORLD-", 0.5))

    assert classifier.extract_number_from_region(image_factory(10, 10), "全图", verbose=True) == (
        None,
        0,
        [],
    )

    out = capsys.readouterr().out
    assert "组合文本" in out
    assert "组合纠错" in out
    assert "未找到符合格式的编号" in out


def test_extract_number_from_region_verbose_light_correction(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WG-0698868|", 0.7),)

    number, _, _ = classifier.extract_number_from_region(
        image_factory(10, 10), "全图", verbose=True
    )

    assert number == "WG06988681"
    assert "轻量纠错后匹配" in capsys.readouterr().out


def test_extract_number_from_region_verbose_full_correction(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WGO69BB685", 0.7),)

    number, _, _ = classifier.extract_number_from_region(
        image_factory(10, 10), "全图", verbose=True
    )

    assert number == "WG06988685"
    out = capsys.readouterr().out
    assert "完整纠错" in out
    assert "完整纠错后匹配" in out


def test_extract_number_from_region_verbose_joined_match(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WG069", 0.4), ("88685", 0.6))

    number, _, _ = classifier.extract_number_from_region(
        image_factory(10, 10), "全图", verbose=True
    )

    assert number == "WG06988685"
    assert "组合匹配成功" in capsys.readouterr().out


def test_extract_number_from_region_verbose_joined_correction(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WG-069", 0.4), ("8868|", 0.8))

    number, _, _ = classifier.extract_number_from_region(
        image_factory(10, 10), "全图", verbose=True
    )

    assert number == "WG06988681"
    assert "组合纠错后匹配" in capsys.readouterr().out


def test_extract_number_from_region_verbose_error(classifier, image_factory, capsys):
    classifier.reader.readtext = lambda img, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))

    assert classifier.extract_number_from_region(image_factory(10, 10), "全图", verbose=True) == (
        None,
        0,
        [],
    )
    assert "[全图] 错误: boom" in capsys.readouterr().out


def test_extract_bill_number_verbose_prints_final_choice(classifier, image_factory, capsys):
    classifier.reader.results = ocr(("WG06988685", 0.6),)

    result, region = classifier.extract_bill_number(image_factory(100, 200), verbose=True)

    assert result[0] == "WG06988685"
    assert "最终选择" in capsys.readouterr().out
    assert region == "左下1/4"


def test_process_single_image_success(classifier, tmp_path, fake_image_writer, monkeypatch, capsys):
    path = fake_image_writer(tmp_path / "a.jpg", width=40, height=20)
    monkeypatch.setattr(
        classifier, "extract_bill_number", lambda img, verbose=True: (("WG06988685", 0.9, []), "全图")
    )

    ok, number = classifier.process_single_image(path, show_prompt=False)

    assert (ok, number) == (True, "WG06988685")
    out = capsys.readouterr().out
    assert "图片尺寸: 40x20" in out
    assert "识别成功: WG06988685" in out


def test_process_single_image_failure(classifier, tmp_path, fake_image_writer, monkeypatch, capsys):
    path = fake_image_writer(tmp_path / "a.jpg")
    monkeypatch.setattr(classifier, "extract_bill_number", lambda img, verbose=True: (None, ""))

    assert classifier.process_single_image(path, show_prompt=False) == (False, None)
    assert "识别失败" in capsys.readouterr().out


def test_process_single_image_unreadable(classifier, tmp_path, capsys):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")

    assert classifier.process_single_image(path, show_prompt=False) == (False, None)
    assert "无法读取图片" in capsys.readouterr().out


def test_process_single_image_waits_for_enter(
    classifier, tmp_path, fake_image_writer, monkeypatch
):
    path = fake_image_writer(tmp_path / "a.jpg")
    monkeypatch.setattr(classifier, "extract_bill_number", lambda img, verbose=True: (None, ""))
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt))

    classifier.process_single_image(path, show_prompt=True)

    assert len(prompts) == 1


def test_process_images_summarizes_results(classifier, tmp_path, monkeypatch, capsys):
    files = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    outcomes = iter([(True, "WG06988685"), (False, None)])
    monkeypatch.setattr(
        classifier, "process_single_image", lambda path, show_prompt: next(outcomes)
    )

    results = classifier.process_images(files, show_prompt=False)

    assert results == [("OK", "a.jpg", "WG06988685"), ("FAIL", "b.jpg", None)]
    out = capsys.readouterr().out
    assert "成功: 1 张" in out
    assert "失败: 1 张" in out


def test_interactive_mode_unrecognized_folder_with_limit(
    classifier, tmp_path, images_in, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    images_in(tmp_path / "unrecognized", ["a.jpg", "b.jpg", "c.jpg"])
    answers = iter(["1", "2", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier,
        "process_images",
        lambda files, show_prompt: seen.update(files=[f.name for f in files], prompt=show_prompt),
    )

    bcd.interactive_mode(classifier)

    assert seen == {"files": ["a.jpg", "b.jpg"], "prompt": False}


def test_interactive_mode_missing_unrecognized_folder(classifier, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "1")

    bcd.interactive_mode(classifier)

    out = capsys.readouterr().out
    assert "unrecognized 文件夹不存在" in out
    assert "没有找到图片文件" in out


def test_interactive_mode_output_folder_by_index(classifier, tmp_path, images_in, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images_in(tmp_path / "output" / "C8E05", ["x.jpg"])
    images_in(tmp_path / "output" / "WG069", ["y.jpg"])
    answers = iter(["2", "2", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier,
        "process_images",
        lambda files, show_prompt: seen.update(files=[f.name for f in files], prompt=show_prompt),
    )

    bcd.interactive_mode(classifier)

    assert seen == {"files": ["y.jpg"], "prompt": True}


def test_interactive_mode_output_folder_by_name(classifier, tmp_path, images_in, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images_in(tmp_path / "output" / "WG069", ["y.jpg"])
    answers = iter(["2", "WG069", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier, "process_images", lambda files, show_prompt: seen.update(count=len(files))
    )

    bcd.interactive_mode(classifier)

    assert seen == {"count": 1}


def test_interactive_mode_missing_output_folder(classifier, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")

    bcd.interactive_mode(classifier)

    assert "output 文件夹不存在" in capsys.readouterr().out


def test_interactive_mode_custom_folder(classifier, tmp_path, images_in, monkeypatch):
    images_in(tmp_path / "custom", ["a.jpg"])
    answers = iter(["3", str(tmp_path / "custom"), "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier, "process_images", lambda files, show_prompt: seen.update(count=len(files))
    )

    bcd.interactive_mode(classifier)

    assert seen == {"count": 1}


def test_interactive_mode_single_file(classifier, tmp_path, monkeypatch):
    path = tmp_path / "a.jpg"
    path.write_bytes(b"")
    answers = iter(["4", str(path), "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier, "process_images", lambda files, show_prompt: seen.update(files=files)
    )

    bcd.interactive_mode(classifier)

    assert seen == {"files": [path]}


def test_interactive_mode_random_sample(classifier, tmp_path, images_in, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images_in(tmp_path / "unrecognized", ["a.jpg", "b.jpg", "c.jpg"])
    answers = iter(["5", "2", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier, "process_images", lambda files, show_prompt: seen.update(count=len(files))
    )

    bcd.interactive_mode(classifier)

    assert seen == {"count": 2}


def test_interactive_mode_random_sample_default_size(classifier, tmp_path, images_in, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images_in(tmp_path / "unrecognized", ["a.jpg", "b.jpg"])
    answers = iter(["5", "", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    seen = {}
    monkeypatch.setattr(
        classifier, "process_images", lambda files, show_prompt: seen.update(count=len(files))
    )

    bcd.interactive_mode(classifier)

    assert seen == {"count": 2}


def test_interactive_mode_random_sample_missing_folder(classifier, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "5")

    bcd.interactive_mode(classifier)

    assert "unrecognized 文件夹不存在" in capsys.readouterr().out


def test_interactive_mode_invalid_choice(classifier, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt="": "9")

    bcd.interactive_mode(classifier)

    assert "没有找到图片文件" in capsys.readouterr().out


@requires_easyocr_stub
def test_main_with_path_argument(tmp_path, images_in, monkeypatch):
    images_in(tmp_path / "unrecognized", ["a.jpg"])
    monkeypatch.setattr(
        "sys.argv",
        ["bill_classifier_diagnostic.py", "--no-pause", str(tmp_path / "unrecognized")],
    )

    seen = {}
    monkeypatch.setattr(
        bcd.DiagnosticClassifier,
        "process_images",
        lambda self, files, show_prompt: seen.update(count=len(files), prompt=show_prompt),
    )

    bcd.main()

    assert seen == {"count": 1, "prompt": False}


@requires_easyocr_stub
def test_main_with_empty_path_argument(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr("sys.argv", ["bill_classifier_diagnostic.py", str(empty)])

    bcd.main()

    assert "无法从" in capsys.readouterr().out


@requires_easyocr_stub
def test_main_without_path_enters_interactive_mode(monkeypatch):
    monkeypatch.setattr("sys.argv", ["bill_classifier_diagnostic.py"])
    called = {}
    monkeypatch.setattr(bcd, "interactive_mode", lambda classifier: called.update(ran=True))

    bcd.main()

    assert called == {"ran": True}
