# -*- coding: utf-8 -*-
"""
============================================================
足球守门机器人 · 答辩演示 Demo（姿态识别 + 轨迹预判）v2
============================================================
功能：
  左半屏：MediaPipe 姿态识别 —— 画人体骨架 + 动作评分（左右腿自动择优）
  右半屏：YOLOv8 足球检测 —— 检测框 + 历史轨迹 + 预测轨迹（最小二乘二次外推）

v1 → v2 的改动（全部来自 test/ 实测问题）：
  1. YOLO 改为在**原始分辨率**上推理（v1 先缩到 640×480 再检测，球只剩 ~10px，
     转播素材里 408 帧只检出 32 帧）。小球召回率因此大幅提升。
  2. v1 检测到多个球框时 `break` 取第一个，实测常常取到画面左边缘的 5px 误检。
     v2 改为「轨迹连续性门控 + 置信度/尺寸综合评分 + 球框面积一致性和绝对面积下限」，
     边缘误检和球门附近的"第二颗球"都不会劫持轨迹。
  3. v1 丢球后轨迹不清空，预测线会一直挂在画面上。v2 连续丢球 N 帧自动清空。
  4. v1 用最后 3 点有限差分外推，单点噪声会让预测末端跳 800px。v2 改为最近 N 点
     最小二乘二次拟合，并裁掉越界部分（不再沿画面边缘平移）。
  5. v1 只算左膝角度，球员用右腿时评分毫无意义。v2 左右腿都算，取可见度高的一侧；
     可见度不足时直接显示 low confidence，不输出假分数。
  6. 新增"起脚事件"：球突然加速时判定为射门，锁定该时刻的支撑腿/膝角并叠加显示，
     把左半屏的"姿态"和右半屏的"球"在时间上真正关联起来（原来两半屏互不相干）。
  7. 新增命令行参数：--video/--output/--start/--end/--headless/--no-video/--report/--imgsz/--conf，
     支持分段跑（长视频按段回归）和无人值守出报告。

使用方法：
  python main.py                          # 处理 shot.mp4，输出 demo_output.mp4
  python main.py --video test/2.mp4 --headless --report stats.json
  python main.py --video test/2.mp4 --start 0 --end 800 --headless
============================================================
"""
import argparse
import json
import math

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# ============ 配置区（只需改这里）============
VIDEO_PATH = "shot.mp4"       # ← 改成你的视频文件名
OUTPUT_PATH = "demo_output.mp4"
BALL_CLASS_ID = 32            # COCO 数据集中"sports ball"的类别编号
TRAIL_LEN = 15                # 轨迹点保留数量
DETECT_IMGSZ = 960            # YOLO 推理分辨率（实测 960 与 1280 检出率相当，速度更快）
DETECT_CONF = 0.25            # YOLO 置信度阈值
DISPLAY_W, DISPLAY_H = 640, 480
MAX_BALL_JUMP = 120           # 显示坐标下单帧允许的最大位移（超出=跳号/误检）
TRACK_LOST_FRAMES = 8         # 连续丢多少帧后清空轨迹、停止画预测
PRED_STEPS = 10               # 向前预测多少帧
FIT_POINTS = 6                # 二次拟合用的点数
AREA_WEIGHT = 0.015           # 候选框评分里"尺寸"的权重（压掉边缘小误检）
REACQ_MIN_CONF = 0.30         # 丢球后重新捕获的最低置信度
REACQ_AREA_RATIO = 0.35       # 重新捕获时面积不得小于上次的这个比例
SIZE_MIN_RATIO = 0.25         # 跟球时与上一帧面积比的下限（挡住远处的第二颗球）
SIZE_MAX_RATIO = 4.0          # 跟球时与上一帧面积比的上限
MIN_CAND_AREA_RATIO = 0.0005  # 候选球框最小面积（占画面比例；挡住边缘小亮斑）
SHOT_SPEED_PX = 25.0          # 球单帧位移(30fps 归一化)超过这个值判定为"起脚"
SHOT_COOLDOWN = 20            # 两次起脚事件的最小间隔（帧）
SHOT_SHOW_FRAMES = 45         # 起脚信息在画面上停留多少帧
# ============================================


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="足球守门机器人 · 答辩演示 Demo v2")
    p.add_argument("--video", default=VIDEO_PATH, help="输入视频")
    p.add_argument("--output", default=OUTPUT_PATH, help="输出视频")
    p.add_argument("--start", type=int, default=0, help="起始帧（分段跑用）")
    p.add_argument("--end", type=int, default=-1, help="结束帧，不含；-1 表示到片尾")
    p.add_argument("--headless", action="store_true", help="不弹出预览窗口")
    p.add_argument("--no-video", action="store_true", help="不写输出视频（只跑统计）")
    p.add_argument("--report", default="", help="把逐帧统计写成 JSON")
    p.add_argument("--imgsz", type=int, default=DETECT_IMGSZ, help="YOLO 推理分辨率")
    p.add_argument("--conf", type=float, default=DETECT_CONF, help="YOLO 置信度阈值")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO 权重路径")
    return p.parse_args(argv)


def calc_knee_angle(landmarks, mp_pose, side="left"):
    """计算膝盖角度（演示用简化评分）"""
    hip = landmarks[getattr(mp_pose.PoseLandmark, f"{side.upper()}_HIP")]
    knee = landmarks[getattr(mp_pose.PoseLandmark, f"{side.upper()}_KNEE")]
    ankle = landmarks[getattr(mp_pose.PoseLandmark, f"{side.upper()}_ANKLE")]
    a = np.array([hip.x, hip.y])
    b = np.array([knee.x, knee.y])
    c = np.array([ankle.x, ankle.y])
    ba, bc = a - b, c - b
    cos_ang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_ang, -1, 1))))


def pick_knee(res, mp_pose):
    """左右腿都算一遍，取可见度更高的一侧。返回 (角度, 'left'/'right', 可见度)"""
    lm = res.pose_landmarks.landmark
    best = None
    for side in ("left", "right"):
        hip = lm[getattr(mp_pose.PoseLandmark, f"{side.upper()}_HIP")]
        knee = lm[getattr(mp_pose.PoseLandmark, f"{side.upper()}_KNEE")]
        ankle = lm[getattr(mp_pose.PoseLandmark, f"{side.upper()}_ANKLE")]
        vis = min(hip.visibility, knee.visibility, ankle.visibility)
        ang = calc_knee_angle(lm, mp_pose, side)
        if best is None or vis > best[2]:
            best = (ang, side, vis)
    return best


def dashed_line(img, pt1, pt2, color, thickness=1, dash=6, gap=4):
    """画虚线段（OpenCV 没有内置虚线）"""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = np.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    for s in np.arange(0, dist, dash + gap):
        e = min(s + dash, dist)
        a = (int(x1 + (x2 - x1) * s / dist), int(y1 + (y2 - y1) * s / dist))
        b = (int(x1 + (x2 - x1) * e / dist), int(y1 + (y2 - y1) * e / dist))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def fit_predict(points, times, steps=PRED_STEPS):
    """最近 FIT_POINTS 个点做最小二乘二次拟合，向前外推 steps 帧。
    返回 (未裁剪预测点, 裁剪到画面内的预测点)。点数不足时退化为线性外推。"""
    if len(points) < 2:
        return [], []
    pts = points[-FIT_POINTS:]
    ts = times[-FIT_POINTS:]
    if len(pts) < 3:
        dx = pts[-1][0] - pts[-2][0]
        dy = pts[-1][1] - pts[-2][1]
        raw = [(pts[-1][0] + dx * m, pts[-1][1] + dy * m) for m in range(1, steps + 1)]
    else:
        t0 = ts[-1]
        u = np.array([t - t0 for t in ts], dtype=float)
        A = np.vstack([np.ones_like(u), u, u * u]).T
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        try:
            cx, *_ = np.linalg.lstsq(A, xs, rcond=None)
            cy, *_ = np.linalg.lstsq(A, ys, rcond=None)
        except np.linalg.LinAlgError:
            return [], []
        raw = []
        for m in range(1, steps + 1):
            q = (cx[0] + cx[1] * m + cx[2] * m * m,
                 cy[0] + cy[1] * m + cy[2] * m * m)
            raw.append((float(q[0]), float(q[1])))
    clipped = [(int(np.clip(x, 0, DISPLAY_W - 1)), int(np.clip(y, 0, DISPLAY_H - 1)))
               for x, y in raw]
    return raw, clipped


def select_ball(cands, last_pos, last_area, gap, min_area=0):
    """从候选球框里挑一个可信的。

    cands: [{"cx","cy","conf","area","box"}]
    last_pos: 上一帧球心（显示坐标）；last_area: 上一帧球框面积（原图像素）
    gap: 距离上一次检出的帧数（1 = 上一帧刚检出）
    min_area: 候选框最小面积（原图像素），低于它的直接忽略
    返回选中的候选；None 表示本帧没跟到球（宁可丢，也不要跟到误检）。
    """
    if min_area:
        cands = [c for c in cands if c["area"] >= min_area]
    if not cands:
        return None

    def rank(c):
        return c["conf"] + AREA_WEIGHT * math.sqrt(max(c["area"], 1))

    # 没有可用轨迹：重新捕获。此时用置信度 + 尺寸排序，并要求尺寸和上一次接近，
    # 避免把画面边缘的小亮点当成球。
    if last_pos is None or gap > TRACK_LOST_FRAMES:
        if not last_area:
            return max(cands, key=rank)
        pool = [c for c in cands
                if c["conf"] >= REACQ_MIN_CONF and c["area"] >= REACQ_AREA_RATIO * last_area]
        if not pool:
            return None   # 尺寸和上一次对不上，宁可继续等，也不锁到"第二颗球"上
        return max(pool, key=rank)

    # 有轨迹：连续性门控 + 尺寸一致性。
    # 连续性干掉画面边缘的固定误检；尺寸一致性干掉球门附近那颗"远处的第二颗球"
    # （它和近处球在同一 x 上时距离可能只有 ~100px，但面积差一个数量级）。
    gate = min(MAX_BALL_JUMP * max(1, gap), 260)
    near = [c for c in cands
            if math.hypot(c["cx"] - last_pos[0], c["cy"] - last_pos[1]) <= gate]
    if last_area:
        same_size = [c for c in near
                     if SIZE_MIN_RATIO <= c["area"] / last_area <= SIZE_MAX_RATIO]
        if same_size:
            near = same_size
        else:
            return None
    if not near:
        return None
    return max(near, key=rank)


def main(argv=None):
    args = parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"错误：打不开视频 {args.video}，请检查文件名和路径")
        return
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sw, sh = DISPLAY_W, DISPLAY_H
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (sw * 2, sh))

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=0,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    # 尝试加载 YOLO 模型；网络不通时自动降级为 OpenCV 运动检测
    model = None
    try:
        model = YOLO(args.model)
        print("足球检测：YOLO 模型已就绪")
    except Exception as e:
        print(f"YOLO 模型不可用（{str(e)[:60]}...），已降级为运动检测模式")

    trail = []          # 球心序列 [(x, y)]（显示坐标）
    trail_ts = []       # 对应的帧号
    last_pos = None     # 上一次球心
    last_area = None    # 上一次球框面积
    misses = 0          # 连续丢球帧数
    bg_frame = None     # 运动检测降级模式用
    frame_no = args.start
    records = []
    pose_hist = []      # 最近若干帧的姿态 (帧号, 膝角, 腿别, 可见度)
    shots = []          # 起脚事件
    last_shot_frame = -10 ** 9
    speed = 0.0         # 球速（显示坐标 px/帧）

    print(f"开始处理 {args.video} [{args.start}:{args.end if args.end >= 0 else 'EOF'}]，按 q 键退出...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.end >= 0 and frame_no >= args.end:
            break
        cur = frame_no
        frame_no += 1

        display = cv2.resize(frame, (sw, sh))
        left, right = display.copy(), display.copy()
        rec = {"f": cur, "pose": False, "ball": False, "n_cand": 0}

        # ---- 左半屏：姿态识别 ----
        rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if res.pose_landmarks:
            rec["pose"] = True
            mp_draw.draw_landmarks(left, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            ang, side, vis = pick_knee(res, mp_pose)
            rec["knee_deg"] = round(ang, 1)
            rec["vis"] = round(vis, 3)
            pose_hist.append((cur, ang, side, vis))
            pose_hist = pose_hist[-15:]
            if vis >= 0.5:
                score = max(0, min(100, int((ang - 90) / 90 * 100)))
                rec["score"] = score
                cv2.putText(left, f"Action score: {score} ({side[0].upper()} leg)", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            else:
                rec["score"] = None
                cv2.putText(left, "Pose: low confidence", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
        cv2.putText(left, "POSE (MediaPipe)", (20, sh - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # ---- 右半屏：足球检测 + 轨迹 ----
        cands = []
        if model is not None:
            # 在原始分辨率上检测，小球不再被压成十几个像素
            results = model(frame, verbose=False, conf=args.conf, imgsz=args.imgsz)[0]
            sx, sy = sw / frame.shape[1], sh / frame.shape[0]
            for box in results.boxes:
                if int(box.cls[0]) != BALL_CLASS_ID:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if x2 <= x1 or y2 <= y1:
                    continue
                cands.append({
                    "cx": int(((x1 + x2) / 2) * sx),
                    "cy": int(((y1 + y2) / 2) * sy),
                    "conf": float(box.conf[0]),
                    "area": (x2 - x1) * (y2 - y1),
                    "box": (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)),
                })
        else:
            # 降级：背景差分找运动小球
            gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            if bg_frame is None:
                bg_frame = gray.copy()
            diff = cv2.absdiff(bg_frame, gray)
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            balls = [c for c in contours if 60 < cv2.contourArea(c) < 3000]
            if balls:
                c = max(balls, key=cv2.contourArea)
                (bx, by), r = cv2.minEnclosingCircle(c)
                cands.append({"cx": int(bx), "cy": int(by), "conf": 0.5,
                              "area": int(3.14 * r * r), "box": (int(bx - r), int(by - r),
                                                                 int(bx + r), int(by + r))})
            bg_frame = cv2.addWeighted(bg_frame, 0.95, gray, 0.05, 0)

        rec["n_cand"] = len(cands)
        gap = (cur - trail_ts[-1]) if trail_ts else (TRACK_LOST_FRAMES + 1)
        min_cand_area = MIN_CAND_AREA_RATIO * frame.shape[0] * frame.shape[1]
        chosen = select_ball(cands, last_pos, last_area, gap, min_cand_area)
        if chosen:
            misses = 0
            prev_pos, prev_ts = last_pos, (trail_ts[-1] if trail_ts else cur - 1)
            last_pos = (chosen["cx"], chosen["cy"])
            last_area = chosen["area"]
            speed = (float(np.hypot(last_pos[0] - prev_pos[0], last_pos[1] - prev_pos[1]))
                     / max(1, cur - prev_ts)) if prev_pos is not None else 0.0
            trail.append(last_pos)
            trail_ts.append(cur)
            trail = trail[-TRAIL_LEN:]
            trail_ts = trail_ts[-TRAIL_LEN:]
            rec.update(ball=True, cx=chosen["cx"], cy=chosen["cy"],
                       conf=round(chosen["conf"], 3), bw=chosen["box"][2] - chosen["box"][0],
                       speed=round(speed, 1))
            cv2.rectangle(right, chosen["box"][:2], chosen["box"][2:], (0, 0, 255), 2)
            cv2.putText(right, f"ball {chosen['conf']:.2f}", (chosen["box"][0], max(12, chosen["box"][1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # 起脚事件：球突然加速 = 脚踢球了。锁定这一刻的姿态，
            # 让左半屏的"姿态"和右半屏的"球"真正建立联系（项目的核心命题）。
            speed_ref = speed * fps / 30.0   # 归一化到 30fps，帧率不同的素材阈值一致
            # 只认"连续帧"的加速：跨越丢球间隙的位移是跟踪跳变，不是踢球
            if (model is not None and gap == 1 and speed_ref >= SHOT_SPEED_PX
                    and (cur - last_shot_frame) > SHOT_COOLDOWN):
                last_shot_frame = cur
                past = [e for e in pose_hist if e[0] <= cur]
                good = [e for e in past if e[3] >= 0.5]
                hit = (good or past)[-1] if (good or past) else None  # 优先可见度达标的姿态
                flex = min((e[1] for e in past), default=None)
                shot = {"frame": cur, "speed": round(speed, 1),
                        "side": hit[2] if hit else None,
                        "pose_vis": round(hit[3], 3) if hit else None,
                        "knee_at_hit": round(hit[1], 1) if hit else None,
                        "knee_min_before": round(flex, 1) if flex is not None else None}
                shots.append(shot)
                rec["shot"] = shot
        else:
            misses += 1
            speed = 0.0
            # 丢球太久就清空轨迹，预测线不再挂在画面上
            if misses >= TRACK_LOST_FRAMES:
                trail.clear()
                trail_ts.clear()
                last_pos = None

        # 历史轨迹
        for i in range(1, len(trail)):
            cv2.line(right, trail[i - 1], trail[i], (0, 255, 255), 2)

        # 预测轨迹
        if len(trail) >= 2:
            raw, _ = fit_predict(trail, trail_ts)
            if raw:
                prev = trail[-1]
                drawn = 0
                for p in raw:
                    if not (0 <= p[0] < sw and 0 <= p[1] < sh):
                        break  # 越界就停，不再沿画面边缘平移
                    dashed_line(right, prev, (int(p[0]), int(p[1])), (0, 165, 255), 1)
                    prev = (int(p[0]), int(p[1]))
                    drawn += 1
                if drawn:
                    cv2.circle(right, prev, 5, (0, 165, 255), -1)
                rec["pred1"] = [round(raw[0][0], 1), round(raw[0][1], 1)]

        cv2.putText(right, "BALL TRAJECTORY + PREDICTION", (20, sh - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(right, "ball: FOUND" if chosen else "ball: lost", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if chosen else (0, 165, 255), 2)
        if chosen:
            cv2.putText(right, f"v = {speed:.0f} px/f", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 起脚事件提示：把"姿态"和"球"在时间上钉在一起
        if shots and (cur - shots[-1]["frame"]) <= SHOT_SHOW_FRAMES:
            s = shots[-1]
            txt = f"SHOT! v={s['speed']:.0f}px/f"
            if s["side"]:
                txt += f"  {s['side'][0].upper()} leg"
                if s["knee_at_hit"] is not None and (s.get("pose_vis") or 0) >= 0.5:
                    txt += f" knee {s['knee_at_hit']:.0f}deg"
                elif s["knee_at_hit"] is not None:
                    txt += "  pose low conf"
            cv2.putText(left, txt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        records.append(rec)
        combined = np.hstack([left, right])
        if writer is not None:
            writer.write(combined)
        if not args.headless:
            cv2.imshow("Demo", combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()

    # ---- 质量统计 ----
    n = len(records)
    if n == 0:
        print("没有处理任何帧，请检查 --start/--end 与视频长度")
        return
    balls = [r for r in records if r["ball"]]
    poses = [r for r in records if r["pose"]]
    if writer is not None:
        print(f"完成，结果已保存：{args.output}")
    print(f"[统计] 帧数 {n} | 球检出 {len(balls)} ({len(balls)/n*100:.1f}%) | "
          f"骨架检出 {len(poses)} ({len(poses)/n*100:.1f}%)")
    jumps = [float(np.hypot(b["cx"] - a["cx"], b["cy"] - a["cy"]))
             for a, b in zip(balls, balls[1:]) if b["f"] == a["f"] + 1]
    if jumps:
        print(f"[统计] 连续帧位移 median={np.median(jumps):.1f}px p95={np.percentile(jumps,95):.1f}px max={max(jumps):.0f}px")
    by_frame = {r["f"]: r for r in balls}
    errs = []
    for r in records:
        if "pred1" in r and (r["f"] + 1) in by_frame:
            nxt = by_frame[r["f"] + 1]
            errs.append(float(np.hypot(r["pred1"][0] - nxt["cx"], r["pred1"][1] - nxt["cy"])))
    if errs:
        print(f"[统计] 一步预测误差 median={np.median(errs):.1f}px mean={np.mean(errs):.1f}px "
              f"p90={np.percentile(errs,90):.1f}px")
    print(f"[统计] 起脚事件 {len(shots)} 次"
          + (f": {[(s['frame'], s['side'], s['knee_at_hit']) for s in shots]}" if shots else ""))

    if args.report:
        summary = {
            "video": args.video, "frames": n,
            "ball_detect_rate": len(balls) / n if n else 0,
            "pose_detect_rate": len(poses) / n if n else 0,
            "consecutive_jump_px": jumps, "pred1_err_px": errs,
            "shots": shots,
            "records": records,
        }
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False)
        print(f"逐帧统计 -> {args.report}")


if __name__ == "__main__":
    main()
