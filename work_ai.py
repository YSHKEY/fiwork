import cv2
import mediapipe as mp
import math
import time
import winsound
import joblib           # 用于加载模型
import pandas as pd     # 用于构建预测数据
import numpy as np

# 1. 加载训练好的模型
print("正在加载 AI 模型...")
try:
    model = joblib.load('posture_model.pkl')
    print("模型加载成功！")
except Exception as e:
    print(f"模型加载失败: {e}")
    print("请确保 'posture_model.pkl' 与此脚本在同一目录下。")
    exit()

# MediaPipe 初始化
mp_pose = mp.solutions.pose  # type: ignore
mp_drawing = mp.solutions.drawing_utils  # type: ignore
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
pTime = 0

# 状态平滑处理 (防止预测结果在 0 和 1 之间疯狂跳变)
prediction_buffer = [] 
BUFFER_SIZE = 5 

while cap.isOpened():
    success, image = cap.read()
    if not success: continue

    image = cv2.flip(image, 1) # 镜像
    
    # 图像预处理
    image.flags.writeable = False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    h, w, c = image.shape

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        landmarks = results.pose_landmarks.landmark
        
        # === 特征计算 (与训练时保持完全一致) ===
        def get_pos(lm): return int(lm.x * w), int(lm.y * h)
        
        l_shoulder = get_pos(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER])
        r_shoulder = get_pos(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER])
        l_ear = get_pos(landmarks[mp_pose.PoseLandmark.LEFT_EAR])
        r_ear = get_pos(landmarks[mp_pose.PoseLandmark.RIGHT_EAR])

        def calc_angle_diff(p1, p2):
            dx, dy = p1[0] - p2[0], p1[1] - p2[1]
            if dx == 0: return 90
            angle = math.degrees(math.atan2(dy, dx))
            offset = abs(angle)
            if offset > 90: offset = abs(180 - offset)
            return offset

        head_tilt = calc_angle_diff(l_ear, r_ear)
        shoulder_tilt = calc_angle_diff(l_shoulder, r_shoulder)

        shoulder_width = math.dist(l_shoulder, r_shoulder)
        if shoulder_width == 0: shoulder_width = 1
        neck_height = ((l_shoulder[1] + r_shoulder[1]) / 2) - ((l_ear[1] + r_ear[1]) / 2)
        neck_ratio = neck_height / shoulder_width

        # === AI 推理核心 ===
        # 构造输入数据 (Feature Vector)
        # 必须给列名，否则 sklearn 可能会报警告
        input_data = pd.DataFrame([[head_tilt, shoulder_tilt, neck_ratio]], 
                                  columns=['HeadTilt', 'ShoulderTilt', 'NeckRatio'])
        
        # 1. 获取分类结果 (0=Good, 1=Bad)
        pred_label = model.predict(input_data)[0]
        
        # 2. 获取概率 (置信度)，例如 [0.1, 0.9] 代表 90% 可能是坏坐姿
        pred_proba = model.predict_proba(input_data)[0] 
        bad_prob = pred_proba[1] # 取出属于 "Bad" (Label 1) 的概率

        # === 结果平滑 (可选，为了稳定显示) ===
        prediction_buffer.append(bad_prob)
        if len(prediction_buffer) > BUFFER_SIZE:
            prediction_buffer.pop(0)
        avg_bad_prob = sum(prediction_buffer) / len(prediction_buffer)

        # === 界面绘制 ===
        # 绘制背景板
        cv2.rectangle(image, (5, 5), (300, 180), (40, 40, 40), -1)

        # 显示特征值
        cv2.putText(image, f"Head Tilt: {head_tilt:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(image, f"Shld Tilt: {shoulder_tilt:.1f}", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(image, f"Neck Ratio: {neck_ratio:.2f}", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # 显示 AI 结果
        # 动态颜色条：绿色 -> 红色
        bar_width = 200
        bar_fill = int(avg_bad_prob * bar_width)
        color = (0, 255 * (1 - avg_bad_prob), 255 * avg_bad_prob) # 简易渐变
        
        cv2.rectangle(image, (15, 110), (15 + bar_width, 130), (100, 100, 100), 1)
        cv2.rectangle(image, (15, 110), (15 + bar_fill, 130), color, -1)
        cv2.putText(image, f"AI Risk Level: {avg_bad_prob*100:.1f}%", (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 判定是否报警 (设定个阈值，比如 AI 认为坏姿态概率 > 60%)
        if avg_bad_prob > 0.6:
            cv2.putText(image, "BAD POSTURE!", (int(w/2)-150, int(h/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            # 播放声音 (降低频率以免太吵)
            if int(time.time()) % 2 == 0: # 每2秒响一次
                try: winsound.Beep(1000, 50)
                except: pass

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(image, f'FPS: {int(fps)}', (image.shape[1] - 100, 40), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    cv2.imshow('AI Posture Assistant (Inference Mode)', image)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()