# 足球守门机器人 · 答辩演示 Demo

**MediaPipe 姿态识别 + YOLOv8 足球检测 + 抛物线轨迹预判**，单文件、左右分屏、实时输出视频。

> 面向毕业答辩的演示程序。目标是「在评委面前稳定跑完 2 分钟不出错」，所以本仓库的重点不是算法精度，而是**环境可复现**。

---

## 1. 画面说明

```
┌──────────────────────────┬──────────────────────────┐
│  POSE (MediaPipe)        │  BALL TRAJECTORY + PRED. │
│                          │                          │
│  · 人体骨架实时描画       │  · 足球检测框（红色）      │
│  · 膝关节角度 → 动作评分   │  · 历史轨迹（黄色实线）    │
│    Action score: 0-100    │  · 预测轨迹（橙色虚线）    │
│                          │  · 预测终点（小圆点）      │
└──────────────────────────┴──────────────────────────┴
```

| 模块 | 技术 | 说明 |
| --- | --- | --- |
| 姿态识别 | MediaPipe Pose（model_complexity=0） | 33 点骨架；用**左膝关节角度**做简化动作评分（演示用） |
| 足球检测 | Ultralytics YOLOv8n（COCO class 32 = sports ball） | 检测框中心点连成轨迹 |
| 轨迹预判 | 二次外推（等加速模型） | 取最后 3 点算速度/加速度，向前外推 10 帧；点不足 2 个时退化为线性外推 |
| 降级方案 | OpenCV 背景差分 | YOLO 模型不可用时自动切运动检测，画面照常出演 |

---

## 2. 环境固定（uv）

本项目用 [uv](https://docs.astral.sh/uv/) 管理环境，**所有关键依赖都钉死了版本**。这不是洁癖——这个依赖树天生会炸：

```
mediapipe==0.10.21   ──硬性要求──> numpy<2
jax>=0.7             ──硬性要求──> numpy>=2      ← 互斥，必须回退到 jax 0.6.2
opencv>=4.12         ──要求──────> numpy>=2      ← 互斥，必须回退到 4.11.0.86
```

不锁版本的话，`pip install mediapipe` 会把 numpy 拖到 1.26，而 jax 想要 2.x，opencv 想要 2.x，torch/torchvision 又是按 numpy ABI 编译的 —— 最后大概率是 `ImportError: DLL load failed while importing cv2` 或者 `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`。

### 固定策略

| 层 | 文件 | 作用 |
| --- | --- | --- |
| Python 解释器 | `.python-version` → `3.12.13` | uv 托管的 CPython，不依赖机器上装的 Anaconda/Python |
| 直接依赖 | `pyproject.toml` | 9 个直接依赖全部 `==` 精确钉死 |
| 传递依赖 | `uv.lock` | 55 个包的精确版本 + hash，跨机器完全一致 |
| 虚拟环境 | `.venv/` | 由 `uv sync` 从 lock 重建，已 gitignore |

额外做的一件关键事：**torch 走 CPU 专用源**（`[tool.uv.index] pytorch-cpu`）。Windows 上 PyPI 默认的 torch 是 CUDA 包（约 2.5 GB），CPU 包只要约 220 MB，yolov8n 的推理速度完全够用，答辩现场也不需要 GPU。

### 版本矩阵（实测已装）

| 包 | 版本 | 为什么钉这个版本 |
| --- | --- | --- |
| Python | 3.12.13 | mediapipe 0.10.21 只发到 cp312，3.13 无 wheel |
| mediapipe | 0.10.21 | 更高版本删除了本脚本用的 `mp.solutions.pose` 旧接口 |
| numpy | 1.26.4 | mediapipe 硬性要求 `numpy<2` |
| opencv-python | 4.11.0.86 | 与 contrib **同版本**，两个包同时装时版本不一致必崩 DLL |
| opencv-contrib-python | 4.11.0.86 | mediapipe 硬依赖 |
| ultralytics | 8.3.100 | 声明 `numpy<=2.1.1`，与 1.26.4 兼容 |
| torch | 2.8.0+cpu | CPU 源；与 torchvision 0.23.0 官方配对（macOS/Linux 上为不带 `+cpu` 的同版本） |
| torchvision | 0.23.0+cpu | 同上 |
| jax / jaxlib | 0.6.2 | jax ≥0.7 要 `numpy>=2`，只能回退到这条线 |
| protobuf | 4.25.9 | mediapipe 要求 `protobuf>=4.25.3,<5` |

### 实际验证结果

装完后逐项实测（`scripts/check_env.py`），**全部通过**：

```
[1] Python 解释器        3.12.13
[2] 模块导入             cv2 4.11.0 / numpy 1.26.4 / mediapipe 0.10.21
                         torch 2.8.0+cpu / torchvision 0.23.0+cpu / ultralytics 8.3.100
[3] 版本一致性           7 个发行包版本与 pyproject 声明逐一相符
[4] 关键能力             numpy↔torch 张量互转 OK、torch CPU OK、
                         cv2 VideoWriter(mp4v) OK、MediaPipe Pose 可初始化 OK、
                         ultralytics.YOLO 可导入 OK
结果：全部通过，环境可用
```

主流程也做了端到端验证：合成一段 75 帧射门视频喂进 Demo，`YOLO 模型已就绪` → 75 帧全部处理完 → 输出 `demo_output.mp4`（1280×480、25 fps、75 帧、1.9 MB），读回校验帧数与尺寸均正确；同一素材上 YOLO 在 75 帧里检出 70 帧 `sports ball`（93%），说明检测链路真的跑通了，不只是 import 成功。

---

## 3. 快速开始

前置条件：装好 [uv](https://docs.astral.sh/uv/getting-started/installation/)（`uv --version` 能跑即可）。

```powershell
# 1) 同步环境（首次会下载约 500 MB：torch 220 MB + jaxlib + opencv + ...）
uv sync

# 2) 把拍摄好的射门视频改名为 shot.mp4 放到本目录
#    （或改脚本里的 VIDEO_PATH 指向你自己的文件名）

# 3) 运行
uv run "足球守门机器人_答辩演示Demo.py"
```

运行中按 `q` 退出，结果写到 `demo_output.mp4`。

### 常用命令

```powershell
# 环境自检（答辩前跑一次，逐项校验版本与导入链）
uv run python scripts/check_env.py

# 看锁定结果
uv tree

# 校验 uv.lock 与 pyproject.toml 是否仍然一致（CI 里可以挂这一步）
uv lock --check

# 升级依赖（会重写 uv.lock，需重新跑一次自检）
uv lock --upgrade

# 重建环境
uv sync --reinstall
```

---

## 4. 配置项

脚本顶部的「配置区」是唯一需要改的地方：

```python
VIDEO_PATH    = "shot.mp4"     # ← 输入视频，改成你的文件名
OUTPUT_PATH   = "demo_output.mp4"
BALL_CLASS_ID = 32             # COCO 数据集的 sports ball
TRAIL_LEN     = 15             # 轨迹点保留数量（越长外推越稳）
```

模型文件 `yolov8n.pt`（约 6 MB）：

* 首次运行 ultralytics 会自动下载（需联网）；
* **答辩现场建议提前下载好并放在脚本同目录**，离线也能跑；
* 下载失败不会崩 —— 脚本捕获异常后自动降级为 OpenCV 运动检测。

---

## 5. 目录结构

```
football/
├── pyproject.toml                   # 依赖钉版 + uv 配置
├── uv.lock                          # 55 个包的完整锁定（含 hash）
├── .python-version                  # 3.12.13
├── .gitignore
├── README.md
├── 足球守门机器人_答辩演示Demo.py    # 主程序（单文件）
├── scripts/
│   └── check_env.py                 # 环境自检脚本
├── yolov8n.pt                       # 模型权重（首次运行自动下载到工作目录，已 gitignore）
├── shot.mp4                         # 输入视频（自己准备）
└── .venv/                           # uv 虚拟环境（已 gitignore）
```

---

## 6. 答辩现场 Checklist

- [ ] 提前 `uv sync` 装好，别在答辩机房现场拉依赖
- [ ] `shot.mp4` / `yolov8n.pt` 放在脚本同目录
- [ ] 提前跑一遍，确认 `demo_output.mp4` 能正常写出
- [ ] 确认答辩机装了 **CPython 3.12 + uv**；没有 uv 的话把整个 `.venv` 打包带过去即可
- [ ] 显卡/分辨率：程序把画面统一 resize 到 640×480、输出 1280×480，投影仪不会跑版

---

## 7. 常见问题

**Q：`ImportError: DLL load failed while importing cv2`**
A：几乎一定是 `opencv-python` 和 `opencv-contrib-python` 版本不一致。mediapipe 依赖 contrib、ultralytics 依赖 python，两个必须同版本，本项目已统一钉到 `4.11.0.86`。**不要手动 `pip install opencv-*`**，用 `uv sync` 重建。

**Q：`A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`**
A：numpy 被升到了 2.x。`uv sync` 会把它拉回 1.26.4；不要单独 `pip install -U numpy`。

**Q：模型下载失败 / 断网答辩**
A：脚本会自动降级成 OpenCV 背景差分找球，画面照常演示。想用回 YOLO，就把 `yolov8n.pt` 手动放进脚本同目录。

**Q：`cv2.imshow` 弹出黑屏/窗口不显示**
A：远程桌面或虚拟机里 OpenCV 的 GUI 后端会有问题。程序本身有降级逻辑，但窗口展示建议在本机跑；只想要输出视频的话，把 `cv2.imshow` 那两行注释掉即可。

**Q：首次 `uv sync` 卡很久**
A：正常，瓶颈在 torch（约 220 MB）和 jaxlib。若已装好 `.venv`，之后 `uv sync` 是秒级。

**Q：`sounddevice` / `PortAudio` 报错**
A：mediapipe 的传递依赖，声卡缺失时只影响音频任务，本 Demo 用不到，可忽略。

---

## 8. 已知限制

* 动作评分是**简化示例**（单膝角度线性映射到 0–100），正式方案的「姿态-效果关联模型」需要标注数据训练。
* 轨迹预测是纯几何二次外推，没建模重力、空气阻力和球体半径碰撞；演示够用，不能直接当控制律。
* 预测点会被裁剪到画面内，所以外推轨迹撞到画面边缘后会**沿着边缘平移**（实测 `[(160,180),(200,100),(250,0),(310,0),(380,0)]`），这是刻意的可见性处理，不是算法 bug。
* 输出分辨率固定 640×480（合成后 1280×480），高码率视频在弱机上会掉帧，建议用 720p/30fps 以下的素材。
* 只支持单目标跟踪，多球场景会跳号。
