# main.py
import os
import time
import traceback
import serial
from serial.tools import list_ports
from utils.detector import ObjectDetector
from utils.reader_mode import ReaderMode

# ===== الإعدادات =====
SERIAL_PORT = '/dev/ttyACM0'   # غيّريه إلى '/dev/ttyUSB0' إذا ظهر هكذا في ls /dev/tty*
BAUD_RATE = 9600

COLOR_CAM_INDEX = 0
USE_DEPTH = False

START_MODE = 'detector'        # 'detector' أو 'reader'
READ_INTERVAL_SEC = 30         # بوضع القراءة: كل كم ثانية يلتقط تلقائياً


def resolve_serial_port(preferred_port):
    if os.name == 'nt':
        ports = list(list_ports.comports())
        for p in ports:
            desc = (p.description or "").lower()
            if "arduino" in desc or "ch340" in desc or "usb serial" in desc or "acm" in desc:
                return p.device
        if ports:
            return ports[0].device
    return preferred_port


def connect_arduino(port, baud):
    target_port = resolve_serial_port(port)
    try:
        ser = serial.Serial(target_port, baud, timeout=0.05)
        time.sleep(2)
        print(f"[✓] تم الاتصال بالأردوينو على {target_port}")
        return ser
    except serial.SerialException as e:
        print(f"[!] تعذر الاتصال بالأردوينو ({e}). سيعمل البرنامج بدون ربط تسلسلي.")
        return None


def set_face_recognition(detector, enabled: bool):
    """
    فعّلي أو عطّلي ميزة Face Recognition حسب اسم الخاصية أو الدالة داخل ObjectDetector.
    عدّلي اسم المتغير/الدالة هنا إذا كان له اسم مختلف في utils/detector.py.
    """
    if hasattr(detector, "face_recognition_enabled"):
        detector.face_recognition_enabled = enabled
    elif hasattr(detector, "enable_face_recognition"):
        detector.enable_face_recognition = enabled
    elif hasattr(detector, "set_face_recognition"):
        detector.set_face_recognition(enabled)
    print(f"[Face Recognition]: {'مفعّل (ON)' if enabled else 'متوقف (OFF)'}")


def set_pothole_detection(detector, enabled: bool):
    if hasattr(detector, "pothole_enabled"):
        detector.pothole_enabled = enabled
    elif hasattr(detector, "enable_pothole_detection"):
        detector.enable_pothole_detection = enabled
    elif hasattr(detector, "set_pothole_enabled"):
        detector.set_pothole_enabled(enabled)
    print(f"[Pothole]: {'مفعّل (ON)' if enabled else 'متوقف (OFF)'}")


def main():
    print("جاري تشغيل البرنامج...")
    ser = connect_arduino(SERIAL_PORT, BAUD_RATE)

    detector = ObjectDetector(color_cam_index=COLOR_CAM_INDEX, use_depth=USE_DEPTH)
    reader = ReaderMode(detector, interval_sec=READ_INTERVAL_SEC)

    pothole_enabled = False  # تتبع حالة زر الحفرة القادمة من الأردوينو

    if START_MODE == 'reader':
        reader.start()

    print("النظام جاهز وينتظر أوامر الأزرار من الأردوينو (FACE / OCR / POTHOLE)...")

    try:
        while True:
            # 1. قراءة أوامر الأزرار من الأردوينو
            if ser is not None and ser.in_waiting > 0:
                msg = ser.readline().decode('utf-8', errors='ignore').strip()
                if msg:
                    print(f"[Arduino]: {msg}")

                    if msg == "FACE_ON":
                        set_face_recognition(detector, True)
                    elif msg == "FACE_OFF":
                        set_face_recognition(detector, False)

                    elif msg == "OCR_ON":
                        if not reader.active:
                            reader.start()
                            reader.capture_now()
                    elif msg == "OCR_OFF":
                        if reader.active:
                            reader.stop()

                    elif msg == "POTHOLE_ON":
                        pothole_enabled = True
                        set_pothole_detection(detector, True)
                    elif msg == "POTHOLE_OFF":
                        pothole_enabled = False
                        set_pothole_detection(detector, False)

            # 2. جلب إطار من الكاميرا ومعالجته
            ret, frame, depth_array = detector.get_frame()
            if not ret or frame is None:
                print("تحذير: لم يتم استلام إطار من الكاميرا!")
                time.sleep(0.1)
                continue

            if reader.active:
                reader.update(frame, depth_array)
            else:
                detector.process_frame(frame, depth_array)

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nتم إيقاف البرنامج يدوياً.")

    except Exception:
        print("\nحدث خطأ أثناء التشغيل:")
        traceback.print_exc()

    finally:
        if ser is not None and ser.is_open:
            ser.close()
        try:
            detector.release()
        except Exception:
            pass
        print("تم إغلاق البرنامج والكاميرا بأمان.")


if __name__ == "__main__":
    main()