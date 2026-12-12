# -*- coding: utf-8 -*-
"""
============================================================
足球守门机器人 · 答辩演示 Demo（姿态识别 + 轨迹预判）
============================================================
功能：
  左半屏：MediaPipe 姿态识别 —— 画人体骨架 + 简化动作评分
  右半屏：YOLOv8 足球检测 —— 检测框 + 历史轨迹 + 预测轨迹（二次外推，橙色虚线+末端圆点）

使用前准备（命令行执行一条命令）：
  pip install mediapipe==0.10.21 opencv-python ultralytics
注意：必须用 0.10.21 这个版本，更新的版本删除了本脚本用的旧接口

关于足球检测（重要）：
  首次运行会自动下载 yolov8n.pt 模型（约6MB，需联网）。
  如果网络不通下载失败，脚本会自动降级用 OpenCV 运动检测找球，
  照样能出演示画面，不影响答辩。
  想用更准的 YOLO：提前把 yolov8n.pt 放到本脚本同一个文件夹即可。

使用方法：
  1. 把手机拍的射门视频放到本脚本同一个文件夹
  2. 修改下面 VIDEO_PATH 为你的视频文件名
  3. 命令行运行：python 足球守门机器人_答辩演示Demo.py
  4. 按 q 键退出，结果保存为 demo_output.mp4

说明：
  - 首次运行 YOLO 会自动下载 yolov8n.pt 模型（约 6MB，需联网）
  - 本脚本是答辩演示用，评分是简化示例；
    正式方案的"姿态-效果关联模型"需要标注数据训练
============================================================
"""
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# ============ 配置区（只需改这里）============
VIDEO_PATH = "shot.mp4"       # ← 改成你的视频文件名
OUTPUT_PATH = "demo_output.mp4"
BALL_CLASS_ID = 32            # COCO 数据集中"sports ball"的类别编号
TRAIL_LEN = 15                # 轨迹点保留数量
# ============================================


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


def predict_parabolic(points, steps=10):
    """用最后三个点做二次外推（考虑加速度），返回未来 steps 个预测点。
    只有两点时退化为线性外推。"""
    if len(points) < 2:
        return []
    if len(points) == 2:
        dx = points[-1][0] - points[-2][0]
        dy = points[-1][1] - points[-2][1]
        raw = [(points[-1][0] + dx * m, points[-1][1] + dy * m)
               for m in range(1, steps + 1)]
    else:
        p0 = np.array(points[-3], dtype=float)
        p1 = np.array(points[-2], dtype=float)
        p2 = np.array(points[-1], dtype=float)
        d1 = p2 - p1                  # 一阶差分（速度）
        d2 = p2 - 2 * p1 + p0         # 二阶差分（加速度）
        raw = []
        for m in range(1, steps + 1):
            q = p2 + m * d1 + (m * (m + 1) / 2.0) * d2
            raw.append((q[0], q[1]))
    # 裁剪到画面内，保证预测点可见
    return [(int(np.clip(x, 0, 639)), int(np.clip(y, 0, 479))) for x, y in raw]


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"错误：打不开视频 {VIDEO_PATH}，请检查文件名和路径")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sw, sh = 640, 480
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (sw * 2, sh))

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=0,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    # 尝试加载 YOLO 模型；网络不通时自动降级为 OpenCV 运动检测
    model = None
    try:
        model = YOLO("yolov8n.pt")
        print("足球检测：YOLO 模型已就绪")
    except Exception as e:
        print(f"YOLO 模型不可用（{str(e)[:60]}...），已降级为运动检测模式")
    trail = []
    bg_frame = None  # 运动检测用的背景帧

    print("开始处理，按 q 键退出...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (sw, sh))
        left, right = frame.copy(), frame.copy()

        # ---- 左半屏：姿态识别 ----
        rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if res.pose_landmarks:
            mp_draw.draw_landmarks(left, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            angle = calc_knee_angle(res.pose_landmarks.landmark, mp_pose, "left")
            score = max(0, min(100, int((angle - 90) / 90 * 100)))
            cv2.putText(left, f"Action score: {score}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
        cv2.putText(left, "POSE (MediaPipe)", (20, sh - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # ---- 右半屏：足球检测 + 轨迹 ----
        ball_found = False
        if model is not None:
            # 模式一：YOLO 检测足球
            results = model(right, verbose=False)[0]
            for box in results.boxes:
                if int(box.cls[0]) == BALL_CLASS_ID:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(right, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trail.append((cx, cy))
                    trail = trail[-TRAIL_LEN:]
                    ball_found = True
                    break
        else:
            # 模式二（降级）：背景差分找运动小球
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
                cx, cy = int(bx), int(by)
                cv2.circle(right, (cx, cy), int(r), (0, 0, 255), 2)
                trail.append((cx, cy))
                trail = trail[-TRAIL_LEN:]
                ball_found = True
            bg_frame = cv2.addWeighted(bg_frame, 0.95, gray, 0.05, 0)
        for i in range(1, len(trail)):
            cv2.line(right, trail[i - 1], trail[i], (0, 255, 255), 2)
        if len(trail) >= 2:
            pred = predict_parabolic(trail, steps=10)
            prev = trail[-1]
            for p in pred:
                dashed_line(right, prev, p, (0, 165, 255), 1)  # 橙色虚线预测轨迹
                prev = p
            if pred:
                cv2.circle(right, pred[-1], 5, (0, 165, 255), -1)  # 末端小圆点
        cv2.putText(right, "BALL TRAJECTORY + PREDICTION", (20, sh - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        combined = np.hstack([left, right])
        writer.write(combined)
        cv2.imshow("Demo", combined)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"完成，结果已保存：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
