#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fix_merge.py 的单元测试。"""

import fix_merge as fm


def test_get_image_count(tmp_path, images_in):
    folder = tmp_path / "WG069"
    images_in(folder, ["a.jpg", "b.JPG", "c.png", "d.bmp", "e.tiff", "f.txt"])

    # tiff 不在该脚本支持的后缀里
    assert fm.get_image_count(folder) == 4
    assert fm.get_image_count(tmp_path / "missing") == 0


def test_find_similar_folders_detects_g6_confusion(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "WG069", [f"{i}.jpg" for i in range(10)])
    images_in(output / "W6069", ["a.jpg", "b.jpg"])

    groups = fm.find_similar_folders(output)

    assert len(groups) == 1
    group = groups[0]
    assert group["correct"] == "WG069"
    assert group["wrong"] == "W6069"
    assert group["correct_count"] == 10
    assert group["wrong_count"] == 2
    assert group["position"] == 1
    assert group["confusion"] == ("G", "6")


def test_find_similar_folders_detects_o0_confusion(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "C8E05", ["a.jpg"])
    images_in(output / "C8EO5", ["b.jpg"])

    groups = fm.find_similar_folders(output)

    assert [(g["wrong"], g["correct"]) for g in groups] == [("C8EO5", "C8E05")]
    assert groups[0]["confusion"] == ("0", "O")


def test_find_similar_folders_ignores_unpaired_and_empty(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "W6069", ["a.jpg"])  # 没有对应的 WG069
    (output / "WG070").mkdir(parents=True)  # 空文件夹
    images_in(output / "W6070", ["b.jpg"])  # 对应文件夹为空，不参与

    assert fm.find_similar_folders(output) == []


def test_find_similar_folders_only_checks_first_five_chars(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "ABCDE6X", ["a.jpg"])
    images_in(output / "ABCDEGX", ["b.jpg"])

    assert fm.find_similar_folders(output) == []


def test_merge_folders_moves_and_renames(tmp_path, images_in):
    source = tmp_path / "W6069"
    target = tmp_path / "WG069"
    images_in(source, ["a.jpg", "b.png", "skip.txt"])
    images_in(target, ["a.jpg"])
    (source / "sub").mkdir()

    moved = fm.merge_folders(source, target, dry_run=False)

    assert moved == 2
    assert sorted(p.name for p in target.iterdir()) == ["a.jpg", "a_1.jpg", "b.png"]


def test_merge_folders_dry_run(tmp_path, images_in, capsys):
    source = tmp_path / "W6069"
    target = tmp_path / "WG069"
    images_in(source, ["a.jpg"])
    target.mkdir()

    assert fm.merge_folders(source, target, dry_run=True) == 0
    assert (source / "a.jpg").exists()
    assert "[预览]" in capsys.readouterr().out


def test_merge_folders_reports_failure(tmp_path, images_in, monkeypatch, capsys):
    source = tmp_path / "W6069"
    target = tmp_path / "WG069"
    images_in(source, ["a.jpg"])
    target.mkdir()
    monkeypatch.setattr(fm.shutil, "move", lambda *_: (_ for _ in ()).throw(OSError("nope")))

    assert fm.merge_folders(source, target, dry_run=False) == 0
    assert "[错误] 移动失败" in capsys.readouterr().out


def test_main_missing_output_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(tmp_path / "missing")])

    fm.main()

    assert "不存在" in capsys.readouterr().out


def test_main_no_merge_candidates(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", ["a.jpg"])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output)])

    fm.main()

    assert "未发现需要合并的文件夹" in capsys.readouterr().out


def test_main_dry_run_reports_without_moving(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", [f"{i}.jpg" for i in range(4)])
    images_in(output / "W6069", ["a.jpg", "b.jpg"])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output), "--dry-run"])

    fm.main()

    out = capsys.readouterr().out
    assert "建议: 合并 (W6069 -> WG069)" in out
    assert "移动图片: 2 张" in out
    assert (output / "W6069" / "a.jpg").exists()


def test_main_skips_low_confidence_group(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", ["a.jpg"])
    images_in(output / "W6069", [f"{i}.jpg" for i in range(10)])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output), "--dry-run"])

    fm.main()

    out = capsys.readouterr().out
    assert "建议: 跳过" in out
    assert "移动图片: 0 张" in out


def test_main_force_all_overrides_confidence(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", ["a.jpg"])
    images_in(output / "W6069", [f"{i}.jpg" for i in range(10)])
    monkeypatch.setattr(
        "sys.argv", ["fix_merge.py", "--output", str(output), "--dry-run", "--force-all"]
    )

    fm.main()

    assert "建议: 合并" in capsys.readouterr().out


def test_main_executes_merge_after_confirmation(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", [f"{i}.jpg" for i in range(4)])
    images_in(output / "W6069", ["a.jpg", "b.jpg"])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output)])
    monkeypatch.setattr("builtins.input", lambda *_: "y")

    fm.main()

    out = capsys.readouterr().out
    assert "移动图片: 2 张" in out
    assert "删除文件夹: 1 个" in out
    assert not (output / "W6069").exists()
    assert sorted(p.name for p in (output / "WG069").iterdir()) == [
        "0.jpg",
        "1.jpg",
        "2.jpg",
        "3.jpg",
        "a.jpg",
        "b.jpg",
    ]


def test_main_cancelled_by_user(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", [f"{i}.jpg" for i in range(4)])
    images_in(output / "W6069", ["a.jpg"])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output)])
    monkeypatch.setattr("builtins.input", lambda *_: "n")

    fm.main()

    assert "已取消" in capsys.readouterr().out
    assert (output / "W6069" / "a.jpg").exists()


def test_main_nothing_to_merge_after_confidence_filter(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", ["a.jpg"])
    images_in(output / "W6069", [f"{i}.jpg" for i in range(10)])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output)])

    fm.main()

    assert "没有需要合并的文件夹" in capsys.readouterr().out
    assert (output / "W6069" / "0.jpg").exists()


def test_main_reports_folder_deletion_failure(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "WG069", [f"{i}.jpg" for i in range(4)])
    images_in(output / "W6069", ["a.jpg", "keep.txt"])
    monkeypatch.setattr("sys.argv", ["fix_merge.py", "--output", str(output)])
    monkeypatch.setattr("builtins.input", lambda *_: "y")

    fm.main()

    out = capsys.readouterr().out
    assert "删除文件夹失败" in out
    assert (output / "W6069" / "keep.txt").exists()
