# main.py  (اختيار الوضع: كشف الأجسام أو قراءة النصوص)
import os
# لازم قبل استيراد cv2: بيحل مشاكل فتح الكاميرا (MSMF) على ويندوز
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import traceback
import cv2
from utils.detector import ObjectDetector
from utils.reader_mode import ReaderMode

# ===== الإعدادات =====
COLOR_CAM_INDEX = 0
USE_DEPTH = False

START_MODE = 'detector'     # 'detector' أو 'reader'
DETECTOR_KEY = '1'          # التحويل لوضع كشف الأجسام
READER_KEY = '2'            # التحويل لوضع قراءة النصوص
CAPTURE_KEY = 'r'           # بوضع القراءة: التقاط وقراءة فوراً
READ_INTERVAL_SEC = 30      # بوضع القراءة: كل كم ثانية يلتقط تلقائياً


def main():
    print("جاري تشغيل البرنامج...")
    detector = ObjectDetector(color_cam_index=COLOR_CAM_INDEX, use_depth=USE_DEPTH)
    reader = ReaderMode(detector, interval_sec=READ_INTERVAL_SEC)

    if START_MODE == 'reader':
        reader.start()

    print(f"'{DETECTOR_KEY}' = وضع الكشف | '{READER_KEY}' = وضع قراءة النصوص | "
          f"'{CAPTURE_KEY}' = قراءة فورية | 'q' = خروج")

    try:
        while True:
            ret, frame, depth_array = detector.get_frame()
            if not ret or frame is None:
                print("تحذير: لم يتم استلام إطار من الكاميرا!")
                break

            if reader.active:
                shown = reader.update(frame, depth_array)
            else:
                shown, _ = detector.process_frame(frame, depth_array)
                cv2.putText(shown, f"DETECTOR MODE | '{READER_KEY}' = reader mode", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Smart Stick", shown)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(READER_KEY) and not reader.active:
                reader.start()
            elif key == ord(DETECTOR_KEY) and reader.active:
                reader.stop()
            elif key == ord(CAPTURE_KEY):
                reader.capture_now()

    except Exception:
        print("\nحدث خطأ أثناء التشغيل:")
        traceback.print_exc()

    finally:
        detector.release()
        print("تم إغلاق البرنامج والكاميرا بأمان.")


if __name__ == "__main__":
    main()