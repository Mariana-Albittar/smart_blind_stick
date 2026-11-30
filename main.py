# main.py 
import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import time
import serial
import traceback
import cv2
from utils.detector import ObjectDetector
from utils.reader_mode import ReaderMode

# ===== الإعدادات =====
SERIAL_PORT = 'COM9'
BAUD_RATE = 9600

COLOR_CAM_INDEX = 1
USE_DEPTH = False

START_MODE = 'detector'
DETECTOR_KEY = '1'
READER_KEY = '2'
CAPTURE_KEY = 'r'
READ_INTERVAL_SEC = 30


def connect_arduino(port, baud):
    try:
        ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(2)
        print(f"[✓] تم الربط بنجاح مع الأردوينو على المنفذ {port}")
        return ser
    except serial.SerialException as e:
        print(f"[!] تحذير: تعذر الاتصال بالأردوينو ({e}).")
        return None


def main():
    print("جاري تشغيل البرنامج...")
    ser = connect_arduino(SERIAL_PORT, BAUD_RATE)
    
    detector = ObjectDetector(color_cam_index=COLOR_CAM_INDEX, use_depth=USE_DEPTH)
    reader = ReaderMode(detector, interval_sec=READ_INTERVAL_SEC)

    if START_MODE == 'reader':
        reader.start()

    try:
        while True:
            # --- 1. استقبال أوامر التبديل من زر الأردوينو فقط ---
            if ser is not None and ser.in_waiting > 0:
                arduino_msg = ser.readline().decode('utf-8', errors='ignore').strip()
                
                if arduino_msg:
                    print(f"[Arduino]: {arduino_msg}")

                    # التحويل لوضع قراءة النصوص
                    if arduino_msg == "CAPTURE":
                        if not reader.active:
                            reader.start()
                        reader.capture_now()

                    # العودة لوضع كشف الأجسام
                    elif arduino_msg == "MODE:HAZARD_DETECTION":
                        if reader.active:
                            reader.stop()

            # --- 2. تشغيل الكاميرا ومعالجة الإطارات ---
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

            # --- 3. التحكم بالكيبورد للاختبار ---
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
        if ser is not None and ser.is_open:
            ser.close()
        detector.release()
        cv2.destroyAllWindows()
        print("تم إغلاق البرنامج والكاميرا بأمان.")


if __name__ == "__main__":
    main()