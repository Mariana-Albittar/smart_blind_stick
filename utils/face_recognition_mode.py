
import json
import time
from pathlib import Path

import cv2
import numpy as np


class FaceRecognitionMode:

    def __init__(
        self,
        detector,
        model_dir=None,
        database_path=None,
        threshold=0.55,
        min_match_margin=0.08,
        process_every_n_frames=3,
        announce_cooldown=3
    ):

        self.detector = detector

        # =========================
        # Paths
        # =========================

        base_dir = Path(__file__).resolve().parent.parent

        if model_dir is None:
            model_dir = base_dir / "models" / "face_recognition"

        if database_path is None:
            database_path = base_dir / "data" / "known_faces.json"

        model_dir = Path(model_dir)
        database_path = Path(database_path)

        yunet_path = model_dir / "face_detection_yunet_2023mar.onnx"
        sface_path = model_dir / "face_recognition_sface_2021dec.onnx"

        # =========================
        # Settings
        # =========================

        self.threshold = float(threshold)
        self.min_match_margin = float(min_match_margin)

        self.process_every_n_frames = max(
            1, process_every_n_frames
        )

        self.announce_cooldown = announce_cooldown

        self.frame_count = 0
        self.last_results = []

        self.last_announced = None
        self.last_announcement_time = 0

        # =========================
        # Person names and pronunciation
        # =========================

        self.people = {
            "person_1": {
                "display_name": "Rusul",
                "spoken_name": "Russul"
            },

            "person_2": {
                "display_name": "Sedra",
                "spoken_name": "Sedra"
            }
        }

        # =========================
        # Validate files
        # =========================

        if not yunet_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {yunet_path}"
            )

        if not sface_path.exists():
            raise FileNotFoundError(
                f"SFace model not found: {sface_path}"
            )

        if not database_path.exists():
            raise FileNotFoundError(
                f"Face database not found: {database_path}. "
                "Run enroll_faces.py first."
            )

        # =========================
        # Load models
        # =========================

        print("Loading face recognition models...")

        self.face_detector = cv2.FaceDetectorYN_create(
            str(yunet_path),
            "",
            (320, 320),
            0.8,
            0.3,
            5000
        )

        self.face_recognizer = cv2.FaceRecognizerSF_create(
            str(sface_path),
            ""
        )

        # =========================
        # Load known faces
        # =========================

        with open(
            database_path,
            "r",
            encoding="utf-8"
        ) as file:

            raw_database = json.load(file)

        self.known_faces = {}

        for name, info in raw_database.items():

            embedding = np.asarray(
                info["embedding"],
                dtype=np.float32
            ).reshape(1, -1)

            self.known_faces[name] = embedding

        if not self.known_faces:
            raise ValueError("Face database is empty.")

        print(
            f"Face recognition ready. "
            f"Registered people: {len(self.known_faces)}"
        )

        print(
            f"Recognition threshold: {self.threshold:.2f}"
        )

    # =====================================
    # Extract face embedding
    # =====================================

    def extract_embedding(self, frame, face):

        aligned_face = self.face_recognizer.alignCrop(
            frame,
            face
        )

        feature = self.face_recognizer.feature(
            aligned_face
        )

        feature = cv2.normalize(
            feature,
            None,
            norm_type=cv2.NORM_L2
        )

        return feature.astype(np.float32)

    # =====================================
    # Compare with database
    # =====================================

    def recognize(self, feature):

        scores = []

        for name, known_embedding in self.known_faces.items():

            score = self.face_recognizer.match(
                feature,
                known_embedding,
                cv2.FaceRecognizerSF_FR_COSINE
            )

            scores.append((name, float(score)))

        if not scores:
            return "UNKNOWN", -1.0

        # Sort from highest similarity to lowest.
        scores.sort(
            key=lambda item: item[1],
            reverse=True
        )

        best_name, best_score = scores[0]

        second_score = (
            scores[1][1]
            if len(scores) > 1
            else None
        )

        # Condition 1:
        # Best similarity must pass the threshold.
        if best_score < self.threshold:
            return "UNKNOWN", best_score

        # Condition 2:
        # If the two best matches are too close,
        # the identity is ambiguous.
        if second_score is not None:

            margin = best_score - second_score

            if margin < self.min_match_margin:
                return "UNKNOWN", best_score

        return best_name, best_score

    # =====================================
    # Voice announcement
    # =====================================

    def announce(self, person_name):

        now = time.time()

        # Do not repeat the same announcement.
        if person_name == self.last_announced:
            return

        # Avoid announcements too close together.
        if now - self.last_announcement_time < self.announce_cooldown:
            return

        if self.detector.is_speaking:
            return

        if person_name == "UNKNOWN":

            message = "Unknown person in front of you."

        else:

            person = self.people.get(
                person_name,
                {
                    "display_name": person_name,
                    "spoken_name": person_name
                }
            )

            spoken_name = person["spoken_name"]

            message = f"{spoken_name} is in front of you."

        self.detector.speak_text(
            message,
            lang="en"
        )

        self.last_announced = person_name
        self.last_announcement_time = now

    # =====================================
    # Detect and recognize
    # =====================================

    def process_faces(self, frame):

        height, width = frame.shape[:2]

        self.face_detector.setInputSize(
            (width, height)
        )

        _, faces = self.face_detector.detect(frame)

        results = []

        if faces is None or len(faces) == 0:

            self.last_results = []

            # Allow a new announcement when a person
            # leaves and later enters the camera view.
            self.last_announced = None

            return

        for face in faces:

            try:

                feature = self.extract_embedding(
                    frame,
                    face
                )

                name, score = self.recognize(feature)

                x, y, w, h = map(
                    int,
                    face[:4]
                )

                results.append({
                    "name": name,
                    "score": score,
                    "box": (x, y, w, h)
                })

            except cv2.error as error:

                print(
                    f"Face processing error: {error}"
                )

        self.last_results = results

        # Announce only when exactly one face is visible.
        if len(results) == 1:

            self.announce(results[0]["name"])

        else:

            # Wait for a clear single-person situation
            # before announcing again.
            self.last_announced = None

    # =====================================
    # Draw results
    # =====================================

    def draw_results(self, frame):

        shown = frame.copy()

        for result in self.last_results:

            x, y, w, h = result["box"]

            name = result["name"]
            score = result["score"]

            if name == "UNKNOWN":

                color = (0, 0, 255)
                display_name = "UNKNOWN"

            else:

                color = (0, 255, 0)

                person = self.people.get(
                    name,
                    {"display_name": name}
                )

                display_name = person["display_name"]

            cv2.rectangle(
                shown,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"{display_name} | {score:.2f}"

            cv2.putText(
                shown,
                label,
                (x, max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        cv2.putText(
            shown,
            "FACE RECOGNITION MODE",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        return shown

    # =====================================
    # Main update
    # =====================================

    def update(self, frame):

        self.frame_count += 1

        if (
            self.frame_count
            % self.process_every_n_frames == 0
        ):

            self.process_faces(frame)

        return self.draw_results(frame)
