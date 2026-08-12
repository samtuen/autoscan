#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试不同参数组合的识别效果
"""

import sys

import cv2
import numpy as np
import easyocr

from file_ops import wait_for_exit

# 初始化
print("初始化EasyOCR...")
try:
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)
except Exception as exc:
    print(f"[ERROR] EasyOCR 初始化失败: {exc}", file=sys.stderr)
    print("请检查依赖安装、模型下载（首次运行需要网络）以及 GPU/CUDA 环境。", file=sys.stderr)
    wait_for_exit()
    sys.exit(1)

# 创建测试图片
print("创建测试图片...")
test_img = np.ones((1000, 1000, 3), dtype=np.uint8) * 255
cv2.putText(test_img, "WG06988685", (100, 500),
            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 5)

# 测试不同参数
configs = [
    {
        "name": "默认参数（快速版）",
        "params": {
            "detail": 1,
            "paragraph": False,
            "width_ths": 0.5,
            "height_ths": 0.5,
            "decoder": "greedy"
        }
    },
    {
        "name": "增强版参数",
        "params": {
            "detail": 1,
            "paragraph": False,
            "width_ths": 0.6,
            "height_ths": 0.6,
            "decoder": "greedy",
            "beamWidth": 10
        }
    },
    {
        "name": "高精度版参数（修复后）",
        "params": {
            "detail": 1,
            "paragraph": False,
            "width_ths": 0.7,
            "height_ths": 0.7,
            "decoder": "greedy",
            "beamWidth": 15
        }
    },
]

print("\n开始测试不同参数...")
print("=" * 60)

failures = 0

for config in configs:
    print(f"\n测试: {config['name']}")
    print("-" * 60)
    try:
        results = reader.readtext(test_img, **config['params'])
        if results:
            for bbox, text, conf in results:
                print(f"  识别到: '{text}' (置信度: {conf:.2f})")
        else:
            print("  未识别到任何文本")
    except Exception as exc:
        failures += 1
        print(f"  错误: {exc}", file=sys.stderr)

print("\n" + "=" * 60)
print("测试完成！")
if failures:
    print(f"有 {failures} 组参数执行失败（详见上面的错误行）", file=sys.stderr)
wait_for_exit()
sys.exit(1 if failures else 0)
