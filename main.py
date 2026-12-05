
import os
import platform
import time
import traceback

import cv2
import serial
from serial.tools import list_ports

from utils.detector import ObjectDetector
from utils.reader_mode import ReaderMode


# ==========================================
# SYSTEM SETTINGS
# ==========================================

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

if IS_WINDOWS:
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"


# ==========================================
# CONFIGURATION
# ==========================================

SERIAL_PORT = None
BAUD_RATE = 9600

COLOR_CAM_INDEX = 0
USE_DEPTH = False

YOLO_IMGSZ = 416 if IS_LINUX else 640
OCR_MAX_WIDTH = 480 if IS_LINUX else 800

OCR_LANGUAGES = ('en',) if IS_LINUX else ('ar', 'en')

HEADLESS_MODE = False

START_MODE = 'detector'

DETECTOR_KEY = '1'
READER_KEY = '2'
FACE_KEY = '3'

CAPTURE_KEY = 'r'
LANG_TOGGLE_KEY = 'l'

READ_INTERVAL_SEC = 30


# ==========================================
# SERIAL COMMUNICATION
# ==========================================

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


# ==========================================
# MAIN
# ==========================================

def main():

    global HEADLESS_MODE

    print("Starting Smart Blind Stick (CPU Mode)...")
    

    ser = None
    detector = None
    reader = None
    face_mode = None

    current_mode = None

    try:

        # ----------------------------------
        # 1. Arduino Connection
        # ----------------------------------

        resolved_port = detect_serial_port(SERIAL_PORT)

        ser = connect_arduino(resolved_port, BAUD_RATE)


        # ----------------------------------
        # 2. Initialize Object Detector
        # ----------------------------------

        detector = ObjectDetector(
            color_cam_index=COLOR_CAM_INDEX,
            use_depth=USE_DEPTH,
            imgsz=YOLO_IMGSZ,
            use_gpu=False,
        )


        # ----------------------------------
        # 3. Initialize OCR Reader
        # ----------------------------------

        reader = ReaderMode(
            detector,
            languages=OCR_LANGUAGES,
            interval_sec=READ_INTERVAL_SEC,
            ocr_max_width=OCR_MAX_WIDTH,
            use_gpu=False,
        )


        # ----------------------------------
        # 4. Face Recognition
        # ----------------------------------

        # Loaded only when entering face recognition mode.
        face_mode = None


        # ==================================
        # MODE SWITCHING
        # ==================================

        def switch_mode(new_mode):

            nonlocal current_mode, face_mode

            if new_mode == current_mode:
                return True

            # Stop OCR if it was active.
            if reader.active:
                reader.stop()

            # ----------------------------------
            # DETECTOR MODE
            # ----------------------------------

            if new_mode == 'detector':

                current_mode = 'detector'

                print("\n[MODE] Object Detection")

                return True


            # ----------------------------------
            # READER MODE
            # ----------------------------------

            elif new_mode == 'reader':

                if not reader.start():

                    print("[!] Failed to start OCR mode.")

                    current_mode = 'detector'

                    return False

                current_mode = 'reader'

                print("\n[MODE] Text Recognition")

                return True


            # ----------------------------------
            # FACE RECOGNITION MODE
            # ----------------------------------

            elif new_mode == 'face':

                try:

                    if face_mode is None:

                        from utils.face_recognition_mode import FaceRecognitionMode

                        print("\nLoading Face Recognition...")

                        face_mode = FaceRecognitionMode(
                            detector,
                            model_dir="models/face_recognition",
                            database_path="data/known_faces.json",
                            threshold=0.363,
                            process_every_n_frames=3,
                            announce_cooldown=3,
                        )

                    current_mode = 'face'

                    print("\n[MODE] Face Recognition")

                    return True

                except Exception as e:

                    print(f"[!] Face Recognition initialization failed: {e}")

                    current_mode = 'detector'

                    return False

            return False


        # ==================================
        # START MODE
        # ==================================

        switch_mode(START_MODE)


        # ==================================
        # MAIN LOOP
        # ==================================

        while True:

            # ----------------------------------
            # 1. Arduino Commands
            # ----------------------------------

            if ser is not None and ser.in_waiting > 0:

                arduino_msg = ser.readline().decode(
                    'utf-8',
                    errors='ignore'
                ).strip()

                if arduino_msg:

                    print(f"[Arduino]: {arduino_msg}")

                    if arduino_msg == "CAPTURE":

                        switch_mode('reader')

                        if current_mode == 'reader':
                            reader.capture_now()


                    elif arduino_msg == "MODE:HAZARD_DETECTION":

                        switch_mode('detector')


                    elif arduino_msg == "MODE:FACE_RECOGNITION":

                        switch_mode('face')


            # ----------------------------------
            # 2. Get Camera Frame
            # ----------------------------------

            ret, frame, depth_array = detector.get_frame()

            if not ret or frame is None:

                print("Warning: No camera frame received!")

                time.sleep(0.1)

                continue


            # ----------------------------------
            # 3. Process Current Mode
            # ----------------------------------

            if current_mode == 'detector':

                shown, _ = detector.process_frame(
                    frame,
                    depth_array
                )

                cv2.putText(
                    shown,
                    "OBJECT DETECTION | 2: OCR | 3: FACE",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )


            elif current_mode == 'reader':

                shown = reader.update(
                    frame,
                    depth_array
                )


            elif current_mode == 'face':

                shown = face_mode.update(frame)


            else:

                shown = frame.copy()


            # ----------------------------------
            # 4. Display
            # ----------------------------------

            if not HEADLESS_MODE:

                try:

                    cv2.imshow("Smart Blind Stick", shown)

                    key = cv2.waitKey(1) & 0xFF

                except cv2.error:

                    print(
                        "[!] Cannot open display. "
                        "Switching to Headless Mode."
                    )

                    key = 255
                    HEADLESS_MODE = True


                # ----------------------------------
                # Keyboard Controls
                # ----------------------------------

                if key == ord('q'):

                    break


                elif key == ord(DETECTOR_KEY):

                    switch_mode('detector')


                elif key == ord(READER_KEY):

                    switch_mode('reader')


                elif key == ord(FACE_KEY):

                    switch_mode('face')


                elif key == ord(CAPTURE_KEY):

                    if current_mode == 'reader':

                        reader.capture_now()


                elif key == ord(LANG_TOGGLE_KEY):

                    if current_mode == 'reader':

                        new_langs = (
                            ('ar', 'en')
                            if reader.languages == ['en']
                            else ('en',)
                        )

                        reader.set_languages(new_langs)

            else:

                time.sleep(0.01)


    # ======================================
    # ERROR HANDLING
    # ======================================

    except KeyboardInterrupt:

        print("\nProgram stopped by user.")


    except Exception:

        print("\nAn unexpected error occurred:")

        traceback.print_exc()


    # ======================================
    # CLEANUP
    # ======================================

    finally:

        print("\nClosing Smart Blind Stick...")

        if reader is not None and reader.active:

            reader.stop()

        if ser is not None and ser.is_open:

            ser.close()

        if detector is not None:

            detector.release()

        if not HEADLESS_MODE:

            try:

                cv2.destroyAllWindows()

            except cv2.error:

                pass

        print("Smart Blind Stick closed safely.")


if __name__ == "__main__":

    main()
