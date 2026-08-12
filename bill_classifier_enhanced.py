#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纸币编号识别 - 增强版 V2

参数调整：
  1. beamWidth: 5 -> 10 (适度增加搜索范围)
  2. width_ths/height_ths: 0.5 -> 0.6 (适度放宽组合条件)
  3. 保持 decoder='greedy' (最稳定)

比快速版略慢，但更稳定。识别与分类逻辑见 bill_utils.py。
"""

from bill_utils import ENHANCED_SETTINGS, BillClassifier


def main():
    print("=" * 60)
    print("纸币编号识别 - 增强版 V2")
    print("=" * 60)
    print("参数设置:")
    print("  beamWidth: 10 (适度增加搜索范围)")
    print("  width_ths/height_ths: 0.6 (适度放宽组合条件)")
    print("=" * 60)
    print("比快速版略慢约10-20%，精度略有提升")
    print("=" * 60)
    print()

    classifier = BillClassifier(
        settings=ENHANCED_SETTINGS,
        init_message="初始化 EasyOCR (增强模式)...",
    )
    classifier.process_images()


if __name__ == "__main__":
    main()
