#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试不同参数组合的识别效果
"""

import cv2
import numpy as np
import easyocr

# 初始化
print("初始化EasyOCR...")
reader = easyocr.Reader(['en'], gpu=True, verbose=False)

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
    except Exception as e:
        print(f"  错误: {e}")

print("\n" + "=" * 60)
print("测试完成！")
input("\n按回车键退出...")
