import os
import platform
import time
import traceback
from pathlib import Path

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

BASE_DIR = Path(__file__).resolve().parent

if IS_WINDOWS:
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"


# ==========================================
# CONFIGURATION
# ==========================================

SERIAL_PORT = None
BAUD_RATE = 9600

# Camera settings
COLOR_CAM_INDEX = 0
USE_DEPTH = False

# CPU performance settings
YOLO_IMGSZ = 416 if IS_LINUX else 640
OCR_MAX_WIDTH = 480 if IS_LINUX else 800

# OCR languages
OCR_LANGUAGES = ('en',) if IS_LINUX else ('ar', 'en')

# Speaker volume: 0.0 to 1.0
SPEAKER_VOLUME = 0.65

# Display settings
HEADLESS_MODE = False

# Initial mode
START_MODE = 'detector'

# Keyboard controls
DETECTOR_KEY = '1'
READER_KEY = '2'
FACE_KEY = '3'

CAPTURE_KEY = 'r'
LANG_TOGGLE_KEY = 'l'

# OCR settings
READ_INTERVAL_SEC = 30

# Face recognition settings
FACE_THRESHOLD = 0.55
FACE_MIN_MATCH_MARGIN = 0.08


# ==========================================
# SERIAL COMMUNICATION & HELPERS
# ==========================================

def resolve_serial_port(preferred_port=None):
    if os.name == 'nt':
        ports = list(list_ports.comports())
        for p in ports:
            desc = (p.description or "").lower()
            if (
                "arduino" in desc
                or "ch340" in desc
                or "usb serial" in desc
                or "acm" in desc
            ):
                return p.device
        if ports:
            return ports[0].device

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

    return resolve_serial_port(preferred_port)


def connect_arduino(port, baud):

    try:

        ser = serial.Serial(port, baud, timeout=0.05)

        time.sleep(2)

        print(f"[✓] Arduino connected successfully on {port}")

        return ser

    except serial.SerialException as e:

        print(f"[!] Warning: Could not connect to Arduino on {port}: {e}")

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


# ==========================================
# MAIN
# ==========================================

def main():

    print("Starting Smart Blind Stick (CPU Mode)...")

    ser = None
    detector = None
    reader = None
    face_mode = None

    current_mode = None
    pothole_enabled = False  # تتبع حالة زر الحفرة القادمة من الأردوينو

    headless_mode = HEADLESS_MODE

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
            speaker_volume=SPEAKER_VOLUME,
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

        # Initialized only when entering face mode.
        face_mode = None


        # ==================================
        # MODE VOICE ANNOUNCEMENT
        # ==================================

        def announce_mode(mode):

            messages = {
                "detector": "Object detection mode activated.",
                "reader": "Text reading mode activated.",
                "face": "Face recognition mode activated."
            }

            message = messages.get(mode)

            if message:
                detector.speak_text(
                    message,
                    lang="en"
                )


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

                announce_mode('detector')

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

                announce_mode('reader')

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
                            model_dir=(
                                BASE_DIR / "models" / "face_recognition"
                            ),
                            database_path=(
                                BASE_DIR / "data" / "known_faces.json"
                            ),
                            threshold=FACE_THRESHOLD,
                            min_match_margin=FACE_MIN_MATCH_MARGIN,
                            process_every_n_frames=3,
                            announce_cooldown=3,
                        )

                    current_mode = 'face'

                    print("\n[MODE] Face Recognition")

                    announce_mode('face')

                    return True

                except Exception as e:

                    print(
                        f"[!] Face Recognition initialization failed: {e}"
                    )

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

                    if arduino_msg == "FACE_ON":
                        set_face_recognition(detector, True)
                        switch_mode('face')

                    elif arduino_msg == "FACE_OFF":
                        set_face_recognition(detector, False)
                        if current_mode == 'face':
                            switch_mode('detector')

                    elif arduino_msg == "OCR_ON":
                        switch_mode('reader')
                        if current_mode == 'reader':
                            reader.capture_now()

                    elif arduino_msg == "OCR_OFF":
                        if current_mode == 'reader':
                            switch_mode('detector')

                    elif arduino_msg == "POTHOLE_ON":
                        pothole_enabled = True
                        set_pothole_detection(detector, True)

                    elif arduino_msg == "POTHOLE_OFF":
                        pothole_enabled = False
                        set_pothole_detection(detector, False)

                    # Capture text
                    elif arduino_msg == "CAPTURE":

                        switch_mode('reader')

                        if current_mode == 'reader':
                            reader.capture_now()


                    # Return to object detection
                    elif arduino_msg == "MODE:HAZARD_DETECTION":

                        switch_mode('detector')


                    # Enter face recognition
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

            if not headless_mode:

                try:

                    cv2.imshow("Smart Blind Stick", shown)

                    key = cv2.waitKey(1) & 0xFF

                except cv2.error:

                    print(
                        "[!] Cannot open display. "
                        "Switching to Headless Mode."
                    )

                    key = 255
                    headless_mode = True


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

                        current_langs = tuple(reader.languages)

                        new_langs = (
                            ('ar', 'en')
                            if current_langs == ('en',)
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

        if not headless_mode:

            try:

                cv2.destroyAllWindows()

            except cv2.error:

                pass

        print("Smart Blind Stick closed safely.")


if __name__ == "__main__":

    main()