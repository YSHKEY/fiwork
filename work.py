import cv2
import mediapipe as mp
import math
import time
import winsound
import csv  # 新增：用于保存数据
import os   # 新增：用于文件路径处理

# 1. 初始化 MediaPipe 的姿态检测模块
mp_pose = mp.solutions.pose  # type: ignore
mp_drawing = mp.solutions.drawing_utils  # type: ignore

# 配置姿态检测器
# min_detection_confidence: 检测自信度阈值，越低越容易检测但也容易误检
# min_tracking_confidence: 追踪自信度阈值
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# 2. 打开摄像头 (0 通常是默认摄像头)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头，请检查连接。")
    exit()

print("摄像头已启动，按 'Esc' 键退出程序。")

# 初始化 CSV 文件记录
file_name = f"pose_data_{int(time.time())}.csv"
csv_file = open(file_name, mode='w', newline='')
writer = csv.writer(csv_file)
# 写入表头：时间戳, 头部倾斜角, 肩膀倾斜角, 颈部比例, 左肩X, 左肩Y, 右肩X, 右肩Y... 你可以根据选题加更多
writer.writerow(['Timestamp', 'HeadTilt', 'ShoulderTilt', 'NeckRatio', 'Label']) 

print(f"数据将记录到: {file_name}")
print("按 '0' 标记为正常姿态, 按 '1' 标记为异常姿态 (用于后续训练)")

current_label = 0 # 默认为0(正常)

# 用于 FPS 计算
pTime = 0

while cap.isOpened():
    # 读取一帧画面
    success, image = cap.read()
    if not success:
        print("忽略空帧")
        continue

    # 水平翻转图像，产生镜像效果
    # 1 代表水平翻转，0 代表垂直翻转，-1 代表水平垂直翻转
    image = cv2.flip(image, 1)

    # 3. 图像预处理
    # MediaPipe 需要 RGB 图像，而 OpenCV 读取的是 BGR，所以要转换
    image.flags.writeable = False # 提高性能
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 4. 执行 AI 检测
    results = pose.process(image)

    # 5. 绘制结果
    # 转换回 BGR 以便 OpenCV 显示
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # 计算 FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    
    cv2.putText(image, f'FPS: {int(fps)}', (image.shape[1] - 140, 40), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    # 如果检测到了人体姿态点
    if results.pose_landmarks:
        # 在图像上绘制骨骼连线
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS)
        
        # --- 增强型姿态分析逻辑 ---
        landmarks = results.pose_landmarks.landmark
        h, w, c = image.shape
        
        # 辅助函数: 获取像素坐标
        def get_pos(lm):
            return int(lm.x * w), int(lm.y * h)
        
        # 获取关键点
        l_shoulder = get_pos(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER])
        r_shoulder = get_pos(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER])
        l_ear = get_pos(landmarks[mp_pose.PoseLandmark.LEFT_EAR])
        r_ear = get_pos(landmarks[mp_pose.PoseLandmark.RIGHT_EAR])

        # 1. 计算角度偏差 (水平线为基准)
        def calc_angle_diff(p1, p2):
            dx, dy = p1[0] - p2[0], p1[1] - p2[1]
            if dx == 0: return 90
            angle = math.degrees(math.atan2(dy, dx)) # -180 ~ 180
            # 归一化: 无论是正向还是反向，看离水平线(0或180)差多少
            offset = abs(angle)
            if offset > 90:
                offset = abs(180 - offset)
            return offset

        head_tilt = calc_angle_diff(l_ear, r_ear)
        shoulder_tilt = calc_angle_diff(l_shoulder, r_shoulder)

        # 2. 颈部/驼背比例
        shoulder_width = math.dist(l_shoulder, r_shoulder)
        if shoulder_width == 0: shoulder_width = 1
        
        neck_height = ((l_shoulder[1] + r_shoulder[1]) / 2) - ((l_ear[1] + r_ear[1]) / 2)
        neck_ratio = neck_height / shoulder_width

        # 3. 判定状态
        warnings = []
        if head_tilt > 15: warnings.append(u"Head Tilt") # 歪头 > 15度
        if shoulder_tilt > 10: warnings.append(u"High Shoulder") # 高低肩 > 10度
        if neck_ratio < 0.30: warnings.append(u"Slouching") # 驼背

        # 4. 绘制数据面板
        # 灰色背景
        cv2.rectangle(image, (5, 5), (250, 160), (50, 50, 50), -1)
        
        # 绘制数值
        def draw_status(text, val, thresh, y, is_greater_good=False):
            color = (0, 0, 255) # Bad Red
            good = (val < thresh) if not is_greater_good else (val > thresh)
            if good: color = (0, 255, 0) # Good Green
            cv2.putText(image, f"{text}: {val:.1f}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        draw_status("Head Tilt", head_tilt, 15, 40)
        draw_status("Shld Tilt", shoulder_tilt, 10, 80)
        draw_status("Neck Ratio", neck_ratio, 0.30, 120, is_greater_good=True)

        # === 数据采集 ===
        # 将特征写入 CSV
        writer.writerow([time.time(), head_tilt, shoulder_tilt, neck_ratio, current_label])
        
        # 屏幕下方显示当前的录制标签状态
        rec_text = "REC: GOOD (Press 1 to switch)" if current_label == 0 else "REC: BAD (Press 0 to switch)"
        rec_color = (0, 255, 0) if current_label == 0 else (0, 0, 255)
        cv2.putText(image, rec_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rec_color, 2)

        # 5. 报警反馈
        if warnings:
            # 屏幕中心提示
            cv2.putText(image, "BAD POSTURE", (int(w/2)-150, int(h/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            for i, warn in enumerate(warnings):
                cv2.putText(image, warn, (int(w/2)-100, int(h/2)+50+i*40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 简单音效
            try:
                winsound.Beep(1000, 20)
            except:
                pass

    # 6. 显示窗口
    cv2.imshow('AI Posture Assistant', image)

    # 键盘控制
    key = cv2.waitKey(5) & 0xFF
    if key == 27: # Esc
        break
    elif key == ord('0'): # 按 0 键，标记接下来的数据为“好姿态”
        current_label = 0
    elif key == ord('1'): # 按 1 键，标记接下来的数据为“坏姿态”
        current_label = 1

# 释放资源
csv_file.close() # 别忘了关闭文件
cap.release()
cv2.destroyAllWindows()