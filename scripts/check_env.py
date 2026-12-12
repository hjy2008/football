# -*- coding: utf-8 -*-
"""环境自检脚本 —— 答辩前跑一次，确认依赖链没坏。

用法：
    uv run python scripts/check_env.py

任何一项 FAIL 都说明环境被外部改动了（多半是手动 pip install 过什么），
执行 `uv sync --reinstall` 重建即可。
"""
import importlib
import re
import sys

# 只比对主版本号，忽略本地版本标签（Windows CPU 源是 2.8.0+cpu，macOS 是 2.8.0）
EXPECTED = {
    "mediapipe": "0.10.21",
    "numpy": "1.26.4",
    "opencv-python": "4.11.0.86",
    "opencv-contrib-python": "4.11.0.86",
    "ultralytics": "8.3.100",
    "torch": "2.8.0",
    "torchvision": "0.23.0",
}

# 运行时真正要 import 的模块名 -> 对应的发行包名
MODULES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "mediapipe": "mediapipe",
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
}

fails = []


def check(label, ok, detail=""):
    print(f"  [{'OK  ' if ok else 'FAIL'}] {label}{(' -> ' + detail) if detail else ''}")
    if not ok:
        fails.append(label)


print("=" * 62)
print("足球守门机器人 Demo · 环境自检")
print("=" * 62)

print("\n[1] Python 解释器")
check("Python 3.12.x", sys.version_info[:2] == (3, 12), sys.version.split()[0])

print("\n[2] 模块导入")
loaded = {}
for mod, dist in MODULES.items():
    try:
        m = importlib.import_module(mod)
        loaded[mod] = m
        check(f"import {mod}", True, getattr(m, "__version__", ""))
    except Exception as e:
        check(f"import {mod}", False, f"{type(e).__name__}: {e}")

print("\n[3] 版本一致性")
from importlib.metadata import PackageNotFoundError, version

for dist, want in EXPECTED.items():
    try:
        got = version(dist)
    except PackageNotFoundError:
        check(f"{dist} == {want}", False, "未安装")
        continue
    check(f"{dist} == {want}", re.sub(r"\+.*$", "", got) == want, got)

print("\n[4] 关键能力")
try:
    import numpy as np
    import torch

    t = torch.from_numpy(np.zeros(3, dtype=np.float32))
    check("numpy <-> torch 张量互转", bool(torch.equal(t, torch.zeros(3))))
    check("torch CPU 可用", torch.zeros(2).device.type == "cpu", torch.__version__)
except Exception as e:
    check("numpy <-> torch 张量互转", False, f"{type(e).__name__}: {e}")

try:
    import cv2
    import numpy as np

    check("cv2 VideoWriter(mp4v)", cv2.VideoWriter_fourcc(*"mp4v") is not None)
    small = cv2.resize(np.zeros((480, 640, 3), dtype=np.uint8), (320, 240))
    check("cv2 resize / hstack", small.shape == (240, 320, 3)
          and np.hstack([small, small]).shape == (240, 640, 3))
except Exception as e:
    check("cv2 基础能力", False, f"{type(e).__name__}: {e}")

try:
    import mediapipe as mp

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0)
    pose.close()
    check("MediaPipe Pose 可初始化", True)
except Exception as e:
    check("MediaPipe Pose 可初始化", False, f"{type(e).__name__}: {e}")

try:
    from ultralytics import YOLO

    check("ultralytics.YOLO 可导入", True)
except Exception as e:
    check("ultralytics.YOLO 可导入", False, f"{type(e).__name__}: {e}")

print("\n" + "=" * 62)
if fails:
    print(f"结果：{len(fails)} 项未通过 -> {', '.join(fails)}")
    print("建议执行： uv sync --reinstall")
    sys.exit(1)
print("结果：全部通过，环境可用")
print("=" * 62)
