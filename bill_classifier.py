#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纸币编号识别 - 修复版 V5

根据错误案例分析修复：
1. 保持小写转大写
2. G/6不互相转换（相信OCR第一判断）
3. | 纠错成 1
4. 先尝试直接匹配，再纠错
5. 支持更多格式变体

识别与分类逻辑见 bill_utils.py，本文件只负责快速模式的参数和入口。
"""

from bill_utils import FAST_SETTINGS, BillClassifier


def main():
    print("=" * 60)
    print("纸币编号识别 - 修复版 V5")
    print("=" * 60)
    print("改进:")
    print("  1. 保持小写转大写")
    print("  2. G/6不互转（相信OCR）")
    print("  3. | -> 1")
    print("  4. 先不纠错直接匹配")
    print("  5. 支持更多格式变体")
    print("=" * 60)
    print()

    classifier = BillClassifier(settings=FAST_SETTINGS)
    classifier.process_images()


if __name__ == "__main__":
    main()
