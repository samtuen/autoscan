#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""clean_suspicious.py 的单元测试。"""

import clean_suspicious as cs


def test_get_image_count_only_counts_image_files(tmp_path, images_in):
    folder = tmp_path / "WG069"
    images_in(folder, ["a.jpg", "b.JPEG", "c.png", "d.bmp", "e.TIFF", "f.txt"])
    (folder / "nested").mkdir()

    assert cs.get_image_count(folder) == 5


def test_get_image_count_missing_or_not_a_dir(tmp_path):
    file_path = tmp_path / "plain.txt"
    file_path.write_text("x")

    assert cs.get_image_count(tmp_path / "missing") == 0
    assert cs.get_image_count(file_path) == 0


def test_scan_output_folder_missing_dir(tmp_path, capsys):
    result = cs.scan_output_folder(tmp_path / "nope")

    assert result == {}
    assert "不存在" in capsys.readouterr().out


def test_scan_output_folder_flags_only_below_threshold(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "big", [f"{i}.jpg" for i in range(6)])
    images_in(output / "small", ["a.jpg", "b.jpg"])
    images_in(output / "exact", [f"{i}.jpg" for i in range(5)])
    (output / "empty").mkdir(parents=True)
    images_in(output, ["loose.jpg"])

    result = cs.scan_output_folder(output, threshold=5)

    assert result == {"small": 2}


def test_scan_output_folder_custom_threshold(tmp_path, images_in):
    output = tmp_path / "output"
    images_in(output / "a", ["1.jpg", "2.jpg"])
    images_in(output / "b", ["1.jpg", "2.jpg", "3.jpg"])

    assert cs.scan_output_folder(output, threshold=3) == {"a": 2}


def test_move_images_to_root_moves_and_renames_collisions(tmp_path, images_in):
    source = tmp_path / "src"
    target = tmp_path / "dst"
    images_in(source, ["a.jpg", "b.png", "notes.txt"])
    images_in(target, ["a.jpg", "a_1.jpg"])

    moved = cs.move_images_to_root(source, target, dry_run=False)

    assert moved == 2
    assert sorted(p.name for p in target.iterdir()) == ["a.jpg", "a_1.jpg", "a_2.jpg", "b.png"]
    assert sorted(p.name for p in source.iterdir()) == ["notes.txt"]


def test_move_images_to_root_dry_run_keeps_files(tmp_path, images_in, capsys):
    source = tmp_path / "src"
    target = tmp_path / "dst"
    images_in(source, ["a.jpg"])
    target.mkdir()

    moved = cs.move_images_to_root(source, target, dry_run=True)

    assert moved == 0
    assert (source / "a.jpg").exists()
    assert list(target.iterdir()) == []
    assert "[预览]" in capsys.readouterr().out


def test_move_images_to_root_reports_move_failure(tmp_path, images_in, monkeypatch, capsys):
    source = tmp_path / "src"
    target = tmp_path / "dst"
    images_in(source, ["a.jpg"])
    target.mkdir()

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(cs.shutil, "move", boom)

    assert cs.move_images_to_root(source, target, dry_run=False) == 0
    assert "[错误]" in capsys.readouterr().out


def test_clean_suspicious_folders_nothing_to_do(tmp_path, images_in, capsys):
    output = tmp_path / "output"
    images_in(output / "big", [f"{i}.jpg" for i in range(6)])

    cs.clean_suspicious_folders(output, threshold=5, dry_run=False)

    assert "没有需要清理的文件夹" in capsys.readouterr().out
    assert (output / "big" / "0.jpg").exists()


def test_clean_suspicious_folders_dry_run_does_not_touch_files(tmp_path, images_in, capsys):
    output = tmp_path / "output"
    images_in(output / "small", ["a.jpg", "b.jpg"])

    cs.clean_suspicious_folders(output, threshold=5, dry_run=True)

    out = capsys.readouterr().out
    assert "预览模式" in out
    assert "总共将移动 2 张图片" in out
    assert (output / "small" / "a.jpg").exists()
    assert not (output / "_待检查_").exists()


def test_clean_suspicious_folders_aborts_when_user_declines(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "small", ["a.jpg"])
    monkeypatch.setattr("builtins.input", lambda *_: "n")

    cs.clean_suspicious_folders(output, threshold=5, dry_run=False)

    assert "已取消" in capsys.readouterr().out
    assert (output / "small" / "a.jpg").exists()


def test_clean_suspicious_folders_moves_to_review_folder(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "small", ["a.jpg", "b.jpg"])
    images_in(output / "tiny", ["c.jpg"])
    images_in(output / "big", [f"{i}.jpg" for i in range(6)])
    monkeypatch.setattr("builtins.input", lambda *_: "y")

    cs.clean_suspicious_folders(output, threshold=5, dry_run=False)

    review = output / "_待检查_"
    assert sorted(p.name for p in review.iterdir()) == ["a.jpg", "b.jpg", "c.jpg"]
    assert not (output / "small").exists()
    assert not (output / "tiny").exists()
    assert (output / "big" / "0.jpg").exists()

    out = capsys.readouterr().out
    assert "移动图片: 3 张" in out
    assert "删除文件夹: 2 个" in out


def test_clean_suspicious_folders_reports_undeletable_folder(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "small", ["a.jpg"])
    (output / "small" / "leftover.txt").write_text("keep me")
    monkeypatch.setattr("builtins.input", lambda *_: "y")

    cs.clean_suspicious_folders(output, threshold=5, dry_run=False)

    out = capsys.readouterr().out
    assert "删除文件夹失败" in out
    assert "删除文件夹: 0 个" in out
    assert (output / "small" / "leftover.txt").exists()


def test_main_uses_cli_arguments(tmp_path, images_in, monkeypatch, capsys):
    output = tmp_path / "output"
    images_in(output / "small", ["a.jpg", "b.jpg"])
    monkeypatch.setattr(
        "sys.argv",
        ["clean_suspicious.py", "--output", str(output), "--threshold", "3", "--dry-run"],
    )

    cs.main()

    out = capsys.readouterr().out
    assert "阈值: 少于 3 张图片的文件夹将被清理" in out
    assert (output / "small" / "a.jpg").exists()


def test_main_defaults_to_output_folder(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["clean_suspicious.py"])

    cs.main()

    assert "错误: output 文件夹不存在" in capsys.readouterr().out
