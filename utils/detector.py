import os
import time
import threading

import cv2
import numpy as np
import pygame
from gtts import gTTS
from ultralytics import YOLO

# استيراد اختياري: إذا مكتبة Orbbec مو منصبة، البرنامج ما بيوقع
try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType
    ORBBEC_AVAILABLE = True
except ImportError:
    ORBBEC_AVAILABLE = False


# الارتفاع الحقيقي التقريبي للأجسام بالمتر (لتقدير المسافة بدون كاميرا عمق)
KNOWN_HEIGHTS_M = {
    'person': 1.7, 'chair': 0.9, 'bottle': 0.25, 'cup': 0.10,
    'cell phone': 0.15, 'laptop': 0.25, 'tv': 0.5, 'couch': 0.85,
    'potted plant': 0.4, 'backpack': 0.5, 'book': 0.25, 'bicycle': 1.0,
    'car': 1.5, 'dog': 0.5, 'cat': 0.25, 'suitcase': 0.6, 'umbrella': 0.9,
    'dining table': 0.75, 'bed': 0.6, 'bench': 0.8, 'refrigerator': 1.7,
}
PERSON_WIDTH_M = 0.5  # عرض الأكتاف التقريبي، يُستخدم إذا الشخص مقصوص من الصورة


class ObjectDetector:
    def __init__(self, model_path='yolov8n.pt', color_cam_index=0, use_depth=True,
                 hfov_deg=70.0, focal_px=None):
        """
        color_cam_index: رقم كاميرا الألوان (0 غالباً اللابتوب، جرب 1 أو 2 لـ Astra)
        use_depth: False = وضع التجريب (كاميرا اللابتوب فقط، مسافة وهمية 1.5م)
        """
        print("جاري تهيئة الكاشف...")

        # إعدادات تقدير المسافة بدون عمق:
        # hfov_deg = زاوية رؤية الكاميرا الأفقية (كاميرات اللابتوب غالباً 60-80)
        # focal_px = البعد البؤري بالبكسل (إذا عملتي معايرة، يتجاوز hfov_deg)
        self.hfov_deg = hfov_deg
        self.focal_px = focal_px

        # --- كاميرا الألوان (كاميرا ويب عادية UVC) ---
        # نجرب الباكند الافتراضي أولاً (هو اللي اشتغل معك)، وإذا فشل أو أعطى صورة سودا نجرب DirectShow
        self.cap = None
        for backend_name, backend in (("DEFAULT", cv2.CAP_ANY), ("DSHOW", cv2.CAP_DSHOW)):
            cap = cv2.VideoCapture(color_cam_index, backend)
            if cap.isOpened():
                # نقرا كم إطار تجريبي: لازم يكون في صورة فعلية (مو سودا)
                good = False
                for _ in range(30):
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None and test_frame.mean() > 5:
                        good = True
                        break
                    time.sleep(0.05)
                if good:
                    print(f"تم فتح الكاميرا رقم {color_cam_index} عبر {backend_name}")
                    self.cap = cap
                    break
                print(f"الباكند {backend_name} ما أعطى صورة صالحة، بجرب غيره...")
            cap.release()

        if self.cap is None:
            raise RuntimeError(
                f"ما قدرت أقرأ صورة من الكاميرا رقم {color_cam_index}. "
                "تأكدي إنها مو مستخدمة ببرنامج تاني (Zoom/Teams/Camera) "
                "وإن إذن الكاميرا مفعّل بإعدادات ويندوز."
            )

        # --- كاميرا العمق (اختيارية) ---
        self.pipeline = None
        if use_depth and ORBBEC_AVAILABLE:
            try:
                self.pipeline = Pipeline()
                config = Config()
                profiles = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                depth_profile = profiles.get_default_video_stream_profile()
                config.enable_stream(depth_profile)
                self.pipeline.start(config)
                print("تم تشغيل كاميرا العمق Orbbec")
            except Exception as e:
                print(f"تحذير: العمق ما اشتغل ({e}). سيتم استخدام مسافة وهمية.")
                self.pipeline = None
        elif use_depth and not ORBBEC_AVAILABLE:
            print("مكتبة pyorbbecsdk غير منصبة. سيتم استخدام مسافة وهمية.")
        else:
            print("وضع التجريب: بدون كاميرا عمق (مسافة وهمية 1.5م)")

        # --- نموذج YOLO ---
        print("جاري تحميل نموذج YOLO...")
        import torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)
        self.model.to(self.device)
        print(f"YOLO يعمل على: {self.device}")

        # --- الصوت ---
        pygame.mixer.init()
        self.last_spoken_time = 0
        self.is_speaking = False

    # ------------------------------------------------------------------
    def _get_depth(self):
        """ترجع مصفوفة العمق بالمليمتر أو None"""
        if self.pipeline is None:
            return None
        try:
            frames = self.pipeline.wait_for_frames(100)
            if frames is None:
                return None
            depth_frame = frames.get_depth_frame()
            if depth_frame is None:
                return None
            h, w = depth_frame.get_height(), depth_frame.get_width()
            data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(h, w)
            scale = depth_frame.get_depth_scale()
            return (data * scale).astype(np.uint16)  # مليمتر
        except Exception as e:
            print(f"خطأ بقراءة العمق: {e}")
            return None

    def get_frame(self):
        """ترجع (نجاح، صورة ملونة BGR، مصفوفة عمق بالمليمتر)"""
        ret, frame = self.cap.read()
        if not ret:
            return False, None, None

        h, w, _ = frame.shape
        depth_array = self._get_depth()

        if depth_array is None:
            # مسافة وهمية 1500 مم لكل البكسلات
            depth_array = np.full((h, w), 1500, dtype=np.uint16)
        else:
            # مطابقة حجم العمق مع حجم الصورة الملونة
            depth_array = cv2.resize(depth_array, (w, h), interpolation=cv2.INTER_NEAREST)

        return True, frame, depth_array

    # ------------------------------------------------------------------
    def speak_text(self, text, lang="en"):
        """تشغيل الصوت بخيط منفصل (بدون تداخل أصوات)"""
        if self.is_speaking:
            return
        self.is_speaking = True

        def _play():
            filename = "temp_speech.mp3"
            try:
                tts = gTTS(text=text, lang=lang)
                tts.save(filename)

                pygame.mixer.music.load(filename)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
                pygame.mixer.music.unload()
            except Exception as e:
                print(f"خطأ في الصوت: {e}")
            finally:
                if os.path.exists(filename):
                    try:
                        os.remove(filename)
                    except OSError:
                        pass
                self.is_speaking = False

        threading.Thread(target=_play, daemon=True).start()

    # ------------------------------------------------------------------
    def _distance_at(self, depth_array, cx, cy, default=1.5):
        """وسيط المسافة (متر) لمنطقة صغيرة حول النقطة، مع تجاهل الأصفار"""
        if depth_array is None or depth_array.size == 0:
            return default
        h, w = depth_array.shape
        if not (0 <= cx < w and 0 <= cy < h):
            return default
        region = depth_array[max(cy - 10, 0):cy + 10, max(cx - 10, 0):cx + 10]
        valid = region[region > 0]
        if valid.size == 0:
            return default
        return float(np.median(valid)) / 1000.0

    def _focal_length(self, frame_width):
        """البعد البؤري بالبكسل: من المعايرة إذا موجودة، وإلا من زاوية الرؤية"""
        if self.focal_px:
            return self.focal_px
        return (frame_width / 2) / np.tan(np.radians(self.hfov_deg) / 2)

    def _estimate_distance(self, cls_name, box, frame_shape, default=1.5):
        """تقدير المسافة (متر) من حجم الصندوق: المسافة = (الحجم الحقيقي × البعد البؤري) / حجم الصندوق بالبكسل"""
        x1, y1, x2, y2 = box
        h_img, w_img = frame_shape[:2]
        f = self._focal_length(w_img)

        box_h = y2 - y1
        box_w = x2 - x1

        # الشخص القريب غالباً مقصوص (نص جسم)، فنستخدم العرض بدل الطول
        if cls_name == 'person' and (y1 <= 3 or y2 >= h_img - 3):
            if box_w > 0:
                return (PERSON_WIDTH_M * f) / box_w
            return default

        real_h = KNOWN_HEIGHTS_M.get(cls_name)
        if real_h is None or box_h <= 0:
            return default
        return (real_h * f) / box_h

    def process_frame(self, frame, depth_array):
        height, width, _ = frame.shape

        center_start = int(width * 0.35)
        center_end = int(width * 0.65)

        cv2.line(frame, (center_start, 0), (center_start, height), (255, 255, 255), 1)
        cv2.line(frame, (center_end, 0), (center_end, height), (255, 255, 255), 1)

        results = self.model(frame, device=self.device, verbose=False)
        center_objects = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])

                if conf < 0.5:
                    continue

                box_center_x = (x1 + x2) // 2
                box_center_y = (y1 + y2) // 2

                if self.pipeline is not None:
                    # عمق حقيقي من كاميرا Orbbec
                    distance_meters = self._distance_at(depth_array, box_center_x, box_center_y)
                else:
                    # تقدير من حجم الصندوق (كاميرا عادية)
                    distance_meters = self._estimate_distance(
                        cls_name, (x1, y1, x2, y2), frame.shape)

                if center_start <= box_center_x <= center_end:
                    center_objects.append({
                        'name': cls_name,
                        'dist': distance_meters,
                        'box': (x1, y1, x2, y2),
                    })
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

        closest_obj = None
        if center_objects:
            closest_obj = min(center_objects, key=lambda o: o['dist'])

            x1, y1, x2, y2 = closest_obj['box']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"TARGET: {closest_obj['name']} | {closest_obj['dist']:.2f}m"
            cv2.putText(frame, label, (x1, max(y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            now = time.time()
            if now - self.last_spoken_time > 3:
                announcement = f"Warning, {closest_obj['name']} at {closest_obj['dist']:.1f} meters"
                print(announcement)
                self.speak_text(announcement)
                self.last_spoken_time = now

        return frame, closest_obj

    # ------------------------------------------------------------------
    def release(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.cap.release()
        pygame.mixer.quit()
        cv2.destroyAllWindows()