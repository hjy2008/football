# 足球守门机器人 · 答辩演示 Demo

**MediaPipe 姿态识别 + YOLOv8 足球检测 + 轨迹预判 + 起脚事件关联**，单文件、左右分屏、实时输出视频。

> 面向毕业答辩的演示程序。目标是「在评委面前稳定跑完 2 分钟不出错」，所以本仓库的重点是**环境可复现**；识别质量用真实素材（`test/2.mp4`，6386 帧）逐段实测，数据见 §2.8。

---

## 1. 功能与画面

```
┌──────────────────────────┬──────────────────────────┐
│  POSE (MediaPipe)        │  BALL TRAJECTORY + PRED. │
│                          │                          │
│  · 人体骨架实时描画       │  · 足球检测框（红色）      │
│  · 左右膝角度 → 动作评分  │  · 历史轨迹（黄色实线）    │
│    Action score: 0-100    │  · 预测轨迹（橙色虚线）    │
│  · SHOT! 起脚瞬间锁定      │  · 预测终点（小圆点）      │
│    腿别 + 膝角            │  · 球速 v = N px/f        │
└──────────────────────────┴──────────────────────────┘
```

| 模块 | 技术 | 说明 |
| --- | --- | --- |
| 姿态识别 | MediaPipe Pose（model_complexity=0） | 33 点骨架；左右膝都计算，取可见度高的一侧；可见度 < 0.5 显示 `low confidence`，不输出假分数 |
| 足球检测 | Ultralytics YOLOv8n（COCO class 32 = sports ball） | **在原始分辨率上推理**（`imgsz=960`），小球不再被压成十几个像素 |
| 轨迹跟踪 | 连续性门控 + 面积一致性 + 绝对面积下限 | 丢球 8 帧自动清空轨迹；边缘亮斑、球门附近的「第二颗球」不会劫持轨迹 |
| 轨迹预判 | 最近 6 点最小二乘二次拟合 | 向前外推 10 帧；越界即停，不再沿画面边缘平移 |
| 起脚事件 | 连续帧球速 ≥ 25 px/帧（30fps 归一化） | 判定瞬间锁定支撑腿与膝角，把左半屏姿态和右半屏球在时间上关联起来 |
| 降级方案 | OpenCV 背景差分 | YOLO 模型不可用时自动切运动检测，画面照常出演（此模式不触发起脚事件） |

仓库内自带 200 帧效果片段 [`demo_2_highlight.mp4`](demo_2_highlight.mp4)，可直接播放看最终效果（含 `SHOT!` 叠加）。

---

## 2. 复现流程（从 uv 安装开始）

### 2.1 安装 uv

[uv](https://docs.astral.sh/uv/) 是 Rust 写的 Python 包/环境管理器，一条命令装好，不依赖机器上已有的 Python。

**Windows（PowerShell）**，任选其一：

```powershell
winget install --id=astral-sh.uv -e
```

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux**：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

装完重开终端，确认：

```powershell
uv --version
```

### 2.2 获取代码并同步环境

```powershell
git clone https://github.com/hjy2008/football.git
cd football
uv sync
```

`uv sync` 会做三件事：

1. 读 `.python-version`，自动下载 **CPython 3.12.13**（不碰系统 Python / Anaconda）；
2. 在项目下创建 `.venv/`；
3. 严格按 `uv.lock` 安装 **68 个包**（首次约 500 MB：torch 241 MB + mediapipe + jaxlib + opencv …）。

日常维护命令：

```powershell
# 看锁定结果
uv tree

# 校验 uv.lock 与 pyproject.toml 是否一致（CI 可挂这一步）
uv lock --check

# 升级依赖（会重写 uv.lock，改完重跑一次 check_env）
uv lock --upgrade

# 环境被外部改动（比如手动 pip install 过）后重建
uv sync --reinstall
```

### 2.3 环境自检

```powershell
uv run python scripts/check_env.py
```

预期输出（实测）：

```
[1] Python 解释器        3.12.13
[2] 模块导入             cv2 4.11.0 / numpy 1.26.4 / mediapipe 0.10.21
                         torch 2.8.0+cpu / torchvision 0.23.0+cpu / ultralytics 8.3.100
[3] 版本一致性           7 个发行包版本全部相符（忽略 +cpu 本地标签）
[4] 关键能力             numpy↔torch 互转、torch CPU、cv2 VideoWriter(mp4v)、
                         MediaPipe Pose 初始化、ultralytics.YOLO 导入
结果：全部通过，环境可用
```

任何一项 `FAIL`，执行 `uv sync --reinstall` 重建。

### 2.4 准备模型权重

`yolov8n.pt`（约 6 MB）首次运行时 ultralytics 会自动下载到工作目录；**答辩现场建议提前下载好放在项目根目录**，离线也能跑。下载失败不会崩——脚本捕获异常后自动降级为 OpenCV 运动检测。

### 2.5 跑通最小演示

```powershell
uv run python main.py --video test/2.mp4
```

- 弹出预览窗口，按 `q` 退出；结果写到 `demo_output.mp4`（1280×480，帧率跟随源视频）。
- 不想弹窗（远程桌面 / 批量跑）：

```powershell
uv run python main.py --video test/2.mp4 --headless
```

- 想把某个视频设为默认输入，改 `main.py` 顶部配置区的 `VIDEO_PATH` 即可；也可以直接把视频命名为 `shot.mp4` 放根目录。

### 2.6 无人值守：统计报告

```powershell
uv run python main.py --video test/2.mp4 --headless --report stats_full.json
```

运行结束会打印并落盘：帧数、球检出率、骨架检出率、连续帧位移分位数、一步预测误差、起脚事件列表。`--no-video` 可跳过写视频，只跑统计（长视频回归时更快）。

### 2.7 长视频分段复现

`test/2.mp4` 共 6386 帧，按 800 帧一段切开跑，内存占用小、可并行、失败可单独重跑：

```powershell
uv run python main.py --video test/2.mp4 --start 0    --end 800  --headless --no-video --report stats_f0.json
uv run python main.py --video test/2.mp4 --start 800  --end 1600 --headless --no-video --report stats_f800.json
uv run python main.py --video test/2.mp4 --start 1600 --end 2400 --headless --no-video --report stats_f1600.json
uv run python main.py --video test/2.mp4 --start 2400 --end 3200 --headless --no-video --report stats_f2400.json
uv run python main.py --video test/2.mp4 --start 3200 --end 4000 --headless --no-video --report stats_f3200.json
uv run python main.py --video test/2.mp4 --start 4000 --end 6386 --headless --no-video --report stats_f4000.json
```

`--start` 为起始帧，`--end` 不含；只给 `--start` 则跑到片尾。

### 2.8 复现实测结果

同一素材、同一切分下，v1 基线与 v2 的对比（v1 数据由分析阶段用 v1 逻辑的插桩脚本实测；v2 由 `main.py --report` 直接得出）：

| 片段 | 帧数 | 真球检出 v1 → v2 | 边缘误检 v1 → v2 | 连续帧位移 max v1 → v2 | 一步预测 p90（v2） |
| --- | --- | --- | --- | --- | --- |
| 0–800 | 800 | 42.2% → **61.1%** | 49.5% → **0.0%** | 447 → **51 px** | 3.3 px |
| 800–1600 | 800 | 41.5% → 40.9% | 9.8% → **0.0%** | 537 → **66 px** | 9.0 px |
| 1600–2400 | 800 | 41.6% → **44.5%** | 36.1% → **0.0%** | 400 → **53 px** | 17.5 px |
| 2400–3200 | 800 | 45.8% → **48.0%** | 25.6% → **0.1%** | 437 → **62 px** | 17.3 px |
| 3200–4000 | 800 | 40.9% → 41.5% | 0.2% → 0.0% | 36 → 38 px | 8.7 px |
| 4000–6386 | 2386 | 65.4% → 63.2% | 0.1% → 0.1% | 429 → **80 px** | 4.9 px |
| **全片（分段汇总）** | **6386** | **51.0% → 53.2%** | **15.2% → ≈0%** | **537 → 80 px** | — |

怎么看这张表：

* **v1 的「检出率」是虚高的**：最高 49.5% 的帧其实是画面左侧一个 8–10px 的固定亮斑被当成了球。v2 的边缘误检压到 ≈0，所以原始检出率数字看起来更低，**真球检出反而更高**。
* v1 的 3 点差分外推单点噪声就会让预测线甩出几百像素（末端最大跳变 800px）；v2 换最小二乘二次拟合后，连续帧位移 p95 从最高 338px 降到 ≤22px，一步预测误差 p90 从 123–278px 降到 3.3–17.5px。
* 4000–6386 段 v2 真球检出略降（65.4% → 63.2%）：v2 的候选面积下限会主动放弃远处过小的球框，这是「宁可丢，不跟错」的取舍，换来全程零误锁。
* 起脚事件全片触发 40 次（定义为连续帧球速 ≥25px/帧@30fps，含快速回传），JSON 里记录了每次的帧号、球速、腿别、触球膝角与触球前最小膝角。

---

## 3. 环境为什么钉死（uv）

这个依赖树天生会炸：

```
mediapipe==0.10.21   ──硬性要求──> numpy<2
jax>=0.7             ──硬性要求──> numpy>=2      ← 互斥，必须回退到 jax 0.6.2
opencv>=4.12         ──要求──────> numpy>=2      ← 互斥，必须回退到 4.11.0.86
```

不锁版本的话，`pip install mediapipe` 会把 numpy 拖到 1.26，而 jax 想要 2.x，opencv 想要 2.x，torch/torchvision 又是按 numpy ABI 编译的——最后大概率是 `ImportError: DLL load failed while importing cv2` 或 `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`。

### 固定策略

| 层 | 文件 | 作用 |
| --- | --- | --- |
| Python 解释器 | `.python-version` → `3.12.13` | uv 托管的 CPython，不依赖机器上装的 Anaconda/Python |
| 直接依赖 | `pyproject.toml` | 9 个直接依赖全部 `==` 精确钉死 |
| 传递依赖 | `uv.lock` | 68 个包的精确版本 + hash，跨机器完全一致 |
| 虚拟环境 | `.venv/` | 由 `uv sync` 从 lock 重建，已 gitignore |

**torch 不换源**：Windows 上 PyPI 发布的 torch wheel 本身就是 CPU-only 构建（`torch/version.py` 里 `cuda = None`，不含任何 CUDA 运行时 DLL）。实测两个来源：

| 来源 | 下载体积 | 解压后 | 是否含 CUDA |
| --- | --- | --- | --- |
| PyPI `torch==2.8.0`（Windows） | **241 MB** | 1.28 GB | 否（`cuda=None`） |
| `download.pytorch.org/whl/cpu` `torch==2.8.0+cpu` | 619 MB | 3.0 GB | 否 |

CPU 源反而更大（把 oneDNN 静态库 `dnnl.lib` 一起打进去了）。yolov8n 纯 CPU 推理就够，答辩现场不需要 GPU。Linux 上要 GPU 的话，`pyproject.toml` 注释里写了怎么换官方 CUDA 源。

### 版本矩阵（实测已装）

| 包 | 版本 | 为什么钉这个版本 |
| --- | --- | --- |
| Python | 3.12.13 | mediapipe 0.10.21 只发到 cp312，3.13 无 wheel |
| mediapipe | 0.10.21 | 更高版本删除了本脚本用的 `mp.solutions.pose` 旧接口 |
| numpy | 1.26.4 | mediapipe 硬性要求 `numpy<2` |
| opencv-python | 4.11.0.86 | 与 contrib **同版本**，两个包同时装时版本不一致必崩 DLL |
| opencv-contrib-python | 4.11.0.86 | mediapipe 硬依赖 |
| ultralytics | 8.3.100 | 声明 `numpy<=2.1.1`，与 1.26.4 兼容 |
| torch | 2.8.0 | PyPI 的 Windows wheel 即 CPU-only；与 torchvision 0.23.0 官方配对（本机安装标签为 `2.8.0+cpu`，`check_env.py` 忽略 `+cpu` 本地标签） |
| torchvision | 0.23.0 | 同上 |
| jax / jaxlib | 0.6.2 | jax ≥0.7 要 `numpy>=2`，只能回退到这条线 |
| protobuf | 4.25.9 | mediapipe 要求 `protobuf>=4.25.3,<5` |

主流程端到端验证：`test/2.mp4` 全片 6386 帧跑通，输出 `demo_output.mp4`（1280×480 / 30fps），读回校验帧数与尺寸正确。

---

## 4. 命令行参数与配置项

### 命令行参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | `shot.mp4` | 输入视频 |
| `--output` | `demo_output.mp4` | 输出视频 |
| `--start` / `--end` | `0` / `-1` | 分段处理；`--end` 不含，`-1` 表示到片尾 |
| `--headless` | 关 | 不弹预览窗口（远程桌面 / 批处理） |
| `--no-video` | 关 | 不写输出视频，只跑统计 |
| `--report` | 空 | 把逐帧统计与起脚事件写成 JSON |
| `--imgsz` | `960` | YOLO 推理分辨率（960 与 1280 检出率相当，速度更快） |
| `--conf` | `0.25` | YOLO 置信度阈值 |
| `--model` | `yolov8n.pt` | YOLO 权重路径 |

### 配置区（`main.py` 顶部）

```python
VIDEO_PATH          = "shot.mp4"      # 输入视频（改成你的文件名，或 test/2.mp4）
OUTPUT_PATH         = "demo_output.mp4"
DETECT_IMGSZ        = 960             # YOLO 推理分辨率
DETECT_CONF         = 0.25            # YOLO 置信度阈值
MAX_BALL_JUMP       = 120             # 显示坐标下单帧最大位移，超出视为跳号/误检
TRACK_LOST_FRAMES   = 8               # 连续丢球 N 帧后清空轨迹、停止预测
PRED_STEPS          = 10              # 向前预测帧数
FIT_POINTS          = 6               # 二次拟合用的点数
MIN_CAND_AREA_RATIO = 0.0005          # 候选框最小面积（占画面比例，挡住边缘小亮斑）
SHOT_SPEED_PX       = 25.0            # 起脚判定球速（30fps 归一化 px/帧）
SHOT_COOLDOWN       = 20              # 两次起脚事件最小间隔（帧）
```

---

## 5. 目录结构

```
football/
├── pyproject.toml                   # 依赖钉版 + uv 配置
├── uv.lock                          # 68 个包的完整锁定（含 hash）
├── .python-version                  # 3.12.13
├── .gitignore
├── README.md
├── main.py                          # 主程序（单文件，v2）
├── demo_2_highlight.mp4             # 2.mp4 射门高亮演示（200 帧，含 SHOT! 叠加）
├── CLAUDE.md                        # 项目背景说明
├── scripts/
│   └── check_env.py                 # 环境自检脚本
├── test/
│   ├── 0.mp4                        # 转播素材（1594×720 / 35.9 fps / 408 帧，域外）
│   ├── 1.mp4                        # 转播素材（1594×720 / 33.2 fps / 554 帧，域外）
│   └── 2.mp4                        # 固定机位射门训练（1280×720 / 30 fps / 6386 帧，主场景）
├── yolov8n.pt                       # 模型权重（首次运行自动下载，已 gitignore）
└── .venv/                           # uv 虚拟环境（已 gitignore）
```

---

## 6. 答辩现场 Checklist

- [ ] 提前 `uv sync` 装好，别在答辩机房现场拉依赖
- [ ] 输入视频（`test/2.mp4`）和 `yolov8n.pt` 放在项目根目录，离线可跑
- [ ] 提前跑一遍，确认 `demo_output.mp4` 能正常写出
- [ ] 答辩机没装 uv 的话，把整个 `.venv/` 打包带过去，用 `.venv/Scripts/python.exe main.py` 直接跑
- [ ] 投影仪 / 远程桌面下先用 `--headless` 验证输出视频，避免 `cv2.imshow` 窗口问题
- [ ] 分辨率：每半屏 resize 到 640×480，合成输出 1280×480，投影仪不会跑版

---

## 7. 常见问题

**Q：`ImportError: DLL load failed while importing cv2`**
A：几乎一定是 `opencv-python` 和 `opencv-contrib-python` 版本不一致。mediapipe 依赖 contrib、ultralytics 依赖 python，两个必须同版本，本项目已统一钉到 `4.11.0.86`。**不要手动 `pip install opencv-*`**，用 `uv sync` 重建。

**Q：`A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`**
A：numpy 被升到了 2.x。`uv sync` 会把它拉回 1.26.4；不要单独 `pip install -U numpy`。

**Q：模型下载失败 / 断网答辩**
A：脚本会自动降级成 OpenCV 背景差分找球，画面照常演示。想用回 YOLO，就把 `yolov8n.pt` 提前放进项目根目录，或用 `--model` 指定路径。

**Q：`cv2.imshow` 弹出黑屏 / 窗口不显示**
A：远程桌面或虚拟机里 OpenCV 的 GUI 后端会有问题。加 `--headless` 只写输出视频，不弹窗。

**Q：球经常「丢」几帧才重新出现**
A：这是刻意的：跟踪器宁可丢，也不跟到误检上（边缘亮斑、远处的第二颗球）。远处过小的球框会被面积下限过滤；连续丢 8 帧后轨迹自动清空。

**Q：首次 `uv sync` 卡很久**
A：正常，瓶颈在 torch（241 MB）和 jaxlib。若已装好 `.venv`，之后 `uv sync` 是秒级。

**Q：跑得太慢**
A：纯 CPU 推理。可加 `--no-video` 只跑统计，或把 `--imgsz` 降到 640（速度快约 40%，小球检出略降）。`test/2.mp4` 全片 6386 帧建议分段跑。

**Q：`sounddevice` / `PortAudio` 报错**
A：mediapipe 的传递依赖，声卡缺失时只影响音频任务，本 Demo 用不到，可忽略。

---

## 8. 已知限制

* 动作评分是**简化示例**（膝角线性映射到 0–100），正式方案的「姿态-效果关联模型」需要标注数据训练。
* 轨迹预测是纯几何二次拟合，没建模重力、空气阻力和球体碰撞；演示够用，不能直接当控制律。
* 预测越界即停，不再沿画面边缘平移（v1 的行为），避免在画面边缘画出误导性的长线。
* 只支持单目标跟踪：尺寸门控会主动放弃与当前球框面积差一个数量级的候选（包括远处另一颗球）。
* 起脚事件是**速度启发式**，快速回传/大力传球也会触发；JSON 里保留了帧号与姿态，可按需二次筛选。
* 跟踪参数针对 `test/2.mp4` 这类**固定机位近景**调优；转播素材（`test/0.mp4`、`test/1.mp4`）球体只有十几个像素且镜头在动，属于域外数据，检出率低是预期行为。
* 输出分辨率固定每半屏 640×480、合成 1280×480，高码率视频在弱机上会掉帧，建议用 720p/30fps 以下的素材。
