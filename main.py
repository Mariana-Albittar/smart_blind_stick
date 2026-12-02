# import os
# import platform
# import time
# import traceback

# import cv2
# import serial
# from serial.tools import list_ports

# from utils.detector import ObjectDetector
# from utils.reader_mode import ReaderMode

# IS_WINDOWS = platform.system() == "Windows"
# IS_LINUX = platform.system() == "Linux"

# if IS_WINDOWS:
#     os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

# # ===== الإعدادات =====
# # اترك SERIAL_PORT = None للاكتشاف التلقائي، أو حدده يدوياً مثل '/dev/ttyUSB0' أو 'COM9'
# SERIAL_PORT = None
# BAUD_RATE = 9600

# COLOR_CAM_INDEX = 1 if IS_LINUX else 1
# USE_DEPTH = False

# # إعدادات الأداء على CPU
# YOLO_IMGSZ = 416 if IS_LINUX else 640
# OCR_MAX_WIDTH = 480 if IS_LINUX else 800

# # إعدادات لغات القراءة: عدّل القائمة هنا بسهولة مثل ('en',) أو ('ar',) أو ('ar', 'en')
# OCR_LANGUAGES = ('en',) if IS_LINUX else ('ar', 'en')

# # اجعلها True إذا كنت تشغل الباي عبر SSH بدون واجهة رسومية أو شاشة متصلة
# HEADLESS_MODE = False

# START_MODE = 'detector'
# DETECTOR_KEY = '1'
# READER_KEY = '2'
# CAPTURE_KEY = 'r'
# LANG_TOGGLE_KEY = 'l'  # زر للتبديل السريع بين ('en',) و ('ar', 'en') أثناء الاختبار
# READ_INTERVAL_SEC = 30


# def detect_serial_port(preferred_port=None):
#     if preferred_port:
#         return preferred_port

#     ports = list(list_ports.comports())
#     if IS_LINUX:
#         for p in ports:
#             if "ttyUSB" in p.device or "ttyACM" in p.device:
#                 return p.device
#         for candidate in ("/dev/ttyUSB0", "/dev/ttyACM0"):
#             if os.path.exists(candidate):
#                 return candidate
#         return "/dev/ttyUSB0"

#     return "COM9"


# def connect_arduino(port, baud):
#     try:
#         ser = serial.Serial(port, baud, timeout=0.05)
#         time.sleep(2)
#         print(f"[✓] تم الربط بنجاح مع الأردوينو على المنفذ {port}")
#         return ser
#     except serial.SerialException as e:
#         print(f"[!] تحذير: تعذر الاتصال بالأردوينو على {port} ({e}).")
#         return None


# def main():
#     print("جاري تشغيل البرنامج (وضع CPU)...")
#     resolved_port = detect_serial_port(SERIAL_PORT)
#     ser = connect_arduino(resolved_port, BAUD_RATE)

#     detector = ObjectDetector(
#         color_cam_index=COLOR_CAM_INDEX,
#         use_depth=USE_DEPTH,
#         imgsz=YOLO_IMGSZ,
#     )
#     reader = ReaderMode(
#         detector,
#         languages=OCR_LANGUAGES,
#         interval_sec=READ_INTERVAL_SEC,
#         ocr_max_width=OCR_MAX_WIDTH,
#         use_gpu=False,
#     )

#     if START_MODE == 'reader':
#         reader.start()

#     try:
#         while True:
#             # --- 1. استقبال أوامر التبديل من زر الأردوينو فقط ---
#             if ser is not None and ser.in_waiting > 0:
#                 arduino_msg = ser.readline().decode('utf-8', errors='ignore').strip()

#                 if arduino_msg:
#                     print(f"[Arduino]: {arduino_msg}")

#                     if arduino_msg == "CAPTURE":
#                         if not reader.active:
#                             reader.start()
#                         reader.capture_now()

#                     elif arduino_msg == "MODE:HAZARD_DETECTION":
#                         if reader.active:
#                             reader.stop()

#             # --- 2. تشغيل الكاميرا ومعالجة الإطارات ---
#             ret, frame, depth_array = detector.get_frame()
#             if not ret or frame is None:
#                 print("تحذير: لم يتم استلام إطار من الكاميرا!")
#                 time.sleep(0.1)
#                 continue

#             if reader.active:
#                 shown = reader.update(frame, depth_array)
#             else:
#                 shown, _ = detector.process_frame(frame, depth_array)
#                 cv2.putText(
#                     shown,
#                     f"DETECTOR MODE | '{READER_KEY}' = reader mode",
#                     (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6,
#                     (255, 255, 255),
#                     2,
#                 )

#             if not HEADLESS_MODE:
#                 try:
#                     cv2.imshow("Smart Stick", shown)
#                     key = cv2.waitKey(1) & 0xFF
#                 except cv2.error:
#                     print("[!] تعذر فتح نافذة العرض، التحويل التلقائي لوضع Headless.")
#                     key = 255

#                 if key == ord('q'):
#                     break
#                 elif key == ord(READER_KEY) and not reader.active:
#                     reader.start()
#                 elif key == ord(DETECTOR_KEY) and reader.active:
#                     reader.stop()
#                 elif key == ord(CAPTURE_KEY):
#                     reader.capture_now()
#                 elif key == ord(LANG_TOGGLE_KEY):
#                     new_langs = ('ar', 'en') if reader.languages == ['en'] else ('en',)
#                     reader.set_languages(new_langs)
#             else:
#                 time.sleep(0.01)

#     except KeyboardInterrupt:
#         print("\nتم إيقاف البرنامج بواسطة المستخدم.")
#     except Exception:
#         print("\nحدث خطأ أثناء التشغيل:")
#         traceback.print_exc()

#     finally:
#         if ser is not None and ser.is_open:
#             ser.close()
#         detector.release()
#         if not HEADLESS_MODE:
#             try:
#                 cv2.destroyAllWindows()
#             except cv2.error:
#                 pass
#         print("تم إغلاق البرنامج والكاميرا بأمان.")


# if __name__ == "__main__":
#     main()
import os
import platform
import time
import traceback

import cv2
import serial
from serial.tools import list_ports

from utils.detector import ObjectDetector
from utils.reader_mode import ReaderMode

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

if IS_WINDOWS:
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

# ===== الإعدادات =====
# اترك SERIAL_PORT = None للاكتشاف التلقائي، أو حدده يدوياً مثل '/dev/ttyUSB0' أو 'COM9'
SERIAL_PORT = None
BAUD_RATE = 9600

# None يبحث تلقائياً في الفهارس [0, 1, 2]، أو ضع رقماً محدداً مثل 1 إذا أردت فرضه
COLOR_CAM_INDEX = None
USE_DEPTH = False

# إعدادات الأداء على CPU
YOLO_IMGSZ = 416 if IS_LINUX else 640
OCR_MAX_WIDTH = 480 if IS_LINUX else 800

# إعدادات لغات القراءة: عدّل القائمة هنا بسهولة مثل ('en',) أو ('ar',) أو ('ar', 'en')
OCR_LANGUAGES = ('en',) if IS_LINUX else ('ar', 'en')

# اجعلها True إذا كنت تشغل الباي عبر SSH بدون واجهة رسومية أو شاشة متصلة
HEADLESS_MODE = False

START_MODE = 'detector'
DETECTOR_KEY = '1'
READER_KEY = '2'
CAPTURE_KEY = 'r'
LANG_TOGGLE_KEY = 'l'  # زر للتبديل السريع بين ('en',) و ('ar', 'en') أثناء الاختبار
READ_INTERVAL_SEC = 30


def detect_serial_port(preferred_port=None):
    if preferred_port:
        return preferred_port

    ports = list(list_ports.comports())
    if IS_LINUX:
        for p in ports:
            if "ttyUSB" in p.device or "ttyACM" in p.device:
                return p.device
        for candidate in ("/dev/ttyUSB0", "/dev/ttyACM0"):
            if os.path.exists(candidate):
                return candidate
        return "/dev/ttyUSB0"

    return "COM9"


def connect_arduino(port, baud):
    try:
        ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(2)
        print(f"[✓] تم الربط بنجاح مع الأردوينو على المنفذ {port}")
        return ser
    except serial.SerialException as e:
        print(f"[!] تحذير: تعذر الاتصال بالأردوينو على {port} ({e}).")
        return None


def main():
    print("جاري تشغيل البرنامج (وضع CPU)...")
    resolved_port = detect_serial_port(SERIAL_PORT)
    ser = connect_arduino(resolved_port, BAUD_RATE)

    detector = ObjectDetector(
        color_cam_index=COLOR_CAM_INDEX,
        use_depth=USE_DEPTH,
        imgsz=YOLO_IMGSZ,
        use_gpu=False,
    )
    reader = ReaderMode(
        detector,
        languages=OCR_LANGUAGES,
        interval_sec=READ_INTERVAL_SEC,
        ocr_max_width=OCR_MAX_WIDTH,
        use_gpu=False,
    )

    if START_MODE == 'reader':
        reader.start()

    try:
        while True:
            # --- 1. استقبال أوامر التبديل من زر الأردوينو فقط ---
            if ser is not None and ser.in_waiting > 0:
                arduino_msg = ser.readline().decode('utf-8', errors='ignore').strip()

                if arduino_msg:
                    print(f"[Arduino]: {arduino_msg}")

                    if arduino_msg == "CAPTURE":
                        if not reader.active:
                            reader.start()
                        reader.capture_now()

                    elif arduino_msg == "MODE:HAZARD_DETECTION":
                        if reader.active:
                            reader.stop()

            # --- 2. تشغيل الكاميرا ومعالجة الإطارات ---
            ret, frame, depth_array = detector.get_frame()
            if not ret or frame is None:
                print("تحذير: لم يتم استلام إطار من الكاميرا!")
                time.sleep(0.1)
                continue

            if reader.active:
                shown = reader.update(frame, depth_array)
            else:
                shown, _ = detector.process_frame(frame, depth_array)
                cv2.putText(
                    shown,
                    f"DETECTOR MODE | '{READER_KEY}' = reader mode",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            if not HEADLESS_MODE:
                try:
                    cv2.imshow("Smart Stick", shown)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("[!] تعذر فتح نافذة العرض، التحويل التلقائي لوضع Headless.")
                    key = 255

                if key == ord('q'):
                    break
                elif key == ord(READER_KEY) and not reader.active:
                    reader.start()
                elif key == ord(DETECTOR_KEY) and reader.active:
                    reader.stop()
                elif key == ord(CAPTURE_KEY):
                    reader.capture_now()
                elif key == ord(LANG_TOGGLE_KEY):
                    new_langs = ('ar', 'en') if reader.languages == ['en'] else ('en',)
                    reader.set_languages(new_langs)
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nتم إيقاف البرنامج بواسطة المستخدم.")
    except Exception:
        print("\nحدث خطأ أثناء التشغيل:")
        traceback.print_exc()

    finally:
        if ser is not None and ser.is_open:
            ser.close()
        detector.release()
        if not HEADLESS_MODE:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        print("تم إغلاق البرنامج والكاميرا بأمان.")


if __name__ == "__main__":
    main()