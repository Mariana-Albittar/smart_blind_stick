# import cv2
# import time
# import numpy as np
# from ultralytics import YOLO
# from openni import openni2

# # مكتبات تنسيق اللغة العربية للترمينال
# import arabic_reshaper
# from bidi.algorithm import get_display

# def fix_arabic(text):
#     """تعديل اتجاه وربط الحروف العربية"""
#     reshaped_text = arabic_reshaper.reshape(text)
#     return get_display(reshaped_text)

# # 1. تهيئة مكتبة OpenNI2 لكاميرا Astra Pro (العمق)
# openni2.initialize()
# dev = openni2.Device.open_any()

# # تشغيل باقة العمق (Depth Stream)
# depth_stream = dev.create_depth_stream()
# depth_stream.start()

# # 2. فتح كاميرا الـ RGB العادية من Astra Pro عبر OpenCV
# cap = cv2.VideoCapture(1) # اختر 0 أو 1 بحسب منفذ الكاميرا

# # 3. تحميل نموذج YOLO على كرت الشاشة (GPU)
# model = YOLO('yolov8n.pt').to('cuda')

# last_detected_object = None
# last_detection_time = 0
# cooldown_seconds = 3.0

# try:
#     while True:
#         # قراءة إطار الفيديو العادي
#         ret, frame = cap.read()
        
#         # قراءة إطار العمق من Astra Pro
#         depth_frame = depth_stream.read_frame()
#         depth_data = depth_frame.get_buffer_as_uint16()
#         depth_array = np.ndarray((depth_frame.height, depth_frame.width), dtype=np.uint16, buffer=depth_data)

#         if not ret:
#             break

#         height, width, _ = frame.shape

#         # تحديد نطاق المنتصف (من 35% إلى 65% من عرض الصورة)
#         roi_start_x = int(width * 0.35)
#         roi_end_x = int(width * 0.65)

#         # تشغيل YOLO باستخدام الـ GPU
#         results = model(frame, device=0, verbose=False)
#         center_candidates = []

#         for r in results:
#             boxes = r.boxes
#             for box in boxes:
#                 x1, y1, x2, y2 = box.xyxy[0].tolist()
#                 cls_id = int(box.cls[0])
#                 label = model.names[cls_id]
#                 conf = float(box.conf[0])

#                 if conf < 0.5:
#                     continue

#                 # حساب نقطة منتصف الصندوق أفقياً ورأسياً
#                 center_x = int((x1 + x2) / 2)
#                 center_y = int((y1 + y2) / 2)

#                 # التأكد من عدم خروج الإحداثيات عن حدود مصفوفة العمق
#                 center_x_clamped = min(max(center_x, 0), depth_frame.width - 1)
#                 center_y_clamped = min(max(center_y, 0), depth_frame.height - 1)

#                 # قراءة المسافة الحقيقية بالمليمتر ثم تحويلها إلى أمتار
#                 distance_mm = depth_array[center_y_clamped, center_x_clamped]
#                 distance_meters = distance_mm / 1000.0

#                 # فحص الأجسام الموجودة في المنتصف فقط
#                 if roi_start_x <= center_x <= roi_end_x and distance_meters > 0:
#                     center_candidates.append({
#                         'label': label,
#                         'distance': distance_meters
#                     })

#         current_time = time.time()

#         # إعطاء الأولوية القصوى للأجسام في المنتصف وترتيبها حسب الأقرب
#         if center_candidates:
#             center_candidates.sort(key=lambda x: x['distance'])
#             target_obj = center_candidates[0]

#             obj_label = target_obj['label']
#             obj_dist = target_obj['distance']

#             if (obj_label != last_detected_object) or (current_time - last_detection_time > cooldown_seconds):
#                 msg = f"تنبيه: {obj_label} في المنتصف على بعد {obj_dist:.2f} متر"
#                 print(fix_arabic(msg))

#                 last_detected_object = obj_label
#                 last_detection_time = current_time

#         # رسم خطوط المنطقة الوسطى
#         cv2.line(frame, (roi_start_x, 0), (roi_start_x, height), (0, 255, 255), 2)
#         cv2.line(frame, (roi_end_x, 0), (roi_end_x, height), (0, 255, 255), 2)

#         annotated_frame = results[0].plot()
#         cv2.imshow("Smart Stick - Astra Pro Depth & Priority", annotated_frame)

#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break

# finally:
#     # إغلاق الحساسات بشكل آمن عند الانتهاء
#     depth_stream.stop()
#     openni2.unload()
#     cap.release()
#     cv2.destroyAllWindows()
import cv2
from ultralytics import YOLO

# 1. تحميل النموذج وتعيين كاميرا اللابتوب
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(1)

FOCAL_LENGTH = 650.0

REAL_WIDTHS = {
    'person': 0.45,
    'chair': 0.50,
    'cell phone': 0.08,
    'bottle': 0.08,
    'laptop': 0.35,
    'car': 1.80
}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    
    # حدود منطقة المنتصف (Center ROI)
    center_start = int(width * 0.35)
    center_end = int(width * 0.65)
    
    # رسم خطوط وهمية لتحديد منطقة المركز
    cv2.line(frame, (center_start, 0), (center_start, height), (255, 255, 255), 1)
    cv2.line(frame, (center_end, 0), (center_end, height), (255, 255, 255), 1)

    results = model(frame, stream=True, verbose=False)

    center_objects = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            box_center_x = (x1 + x2) // 2
            box_width = x2 - x1

            # حساب المسافة التقديرية
            real_w = REAL_WIDTHS.get(cls_name, 0.40)
            approx_distance = (real_w * FOCAL_LENGTH) / max(box_width, 1)

            # التحقق إن كان الجسيم في منطقة المركز
            if center_start <= box_center_x <= center_end:
                center_objects.append({
                    'name': cls_name,
                    'dist': approx_distance,
                    'box': (x1, y1, x2, y2)
                })
            else:
                # تجسيد باقي العناصر الجانبية بلون رمادي خفيف جداً للتوضيح فقط
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

    # اختيار العنصر الأقرب فقط ضمن المركز
    if center_objects:
        # ترتيب العناصر حسب المسافة تصاعدياً واختيار الأقرب
        closest_obj = min(center_objects, key=lambda x: x['dist'])
        
        x1, y1, x2, y2 = closest_obj['box']
        
        # رسم مربع أحمر عريض على العنصر المُرَكَّز عليه فقط
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        label = f"TARGET: {closest_obj['name']} | {closest_obj['dist']:.2f}m"
        cv2.putText(frame, label, (x1, max(y1 - 10, 25)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Focus Center & Closest Object Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
