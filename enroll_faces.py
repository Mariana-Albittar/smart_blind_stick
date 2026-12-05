
import json
from pathlib import Path

import cv2
import numpy as np


# =========================
# Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "face_dataset"
MODELS_DIR = BASE_DIR / "models" / "face_recognition"
OUTPUT_FILE = BASE_DIR / "data" / "known_faces.json"

YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"


# =========================
# Settings
# =========================

DETECTION_THRESHOLD = 0.8
MIN_IMAGES_PER_PERSON = 3

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


def load_models():

    if not YUNET_MODEL.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {YUNET_MODEL}"
        )

    if not SFACE_MODEL.exists():
        raise FileNotFoundError(
            f"SFace model not found: {SFACE_MODEL}"
        )

    detector = cv2.FaceDetectorYN_create(
        str(YUNET_MODEL),
        "",
        (320, 320),
        DETECTION_THRESHOLD,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF_create(
        str(SFACE_MODEL),
        ""
    )

    return detector, recognizer


def extract_embedding(image, detector, recognizer):

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        return None, "No face detected"

    if len(faces) != 1:
        return None, "Expected exactly one face"

    face = faces[0]

    aligned_face = recognizer.alignCrop(
        image,
        face
    )

    feature = recognizer.feature(aligned_face)

    feature = cv2.normalize(
        feature,
        None,
        norm_type=cv2.NORM_L2
    )

    return feature.flatten().astype(np.float32), None


def main():

    print("=" * 45)
    print("FACE ENROLLMENT")
    print("=" * 45)

    detector, recognizer = load_models()

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            "face_dataset folder does not exist."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    database = {}

    person_folders = [
        folder for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    ]

    if not person_folders:
        print("No person folders found!")
        return

    for person_folder in person_folders:

        person_name = person_folder.name

        print(f"\nProcessing: {person_name}")

        image_paths = sorted([
            path for path in person_folder.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        embeddings = []

        for image_path in image_paths:

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"[SKIP] Cannot read: {image_path.name}")
                continue

            embedding, error = extract_embedding(
                image,
                detector,
                recognizer
            )

            if embedding is None:
                print(f"[SKIP] {image_path.name}: {error}")
                continue

            embeddings.append(embedding)

            print(f"[OK] {image_path.name}")

        if len(embeddings) < MIN_IMAGES_PER_PERSON:

            print(
                f"[WARNING] {person_name}: "
                f"Only {len(embeddings)} valid images."
            )

            print("This person will not be added.")
            continue

        # Average all embeddings for this person
        mean_embedding = np.mean(
            np.stack(embeddings),
            axis=0
        ).reshape(1, -1)

        # Normalize the final embedding
        mean_embedding = cv2.normalize(
            mean_embedding,
            None,
            norm_type=cv2.NORM_L2
        )

        database[person_name] = {
            "embedding": mean_embedding.flatten().tolist(),
            "samples": len(embeddings)
        }

        print(
            f"[SUCCESS] {person_name}: "
            f"{len(embeddings)} images enrolled."
        )

    if not database:
        print("\nNo valid people were enrolled.")
        return

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            database,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 45)
    print("ENROLLMENT COMPLETED")
    print(f"Registered people: {len(database)}")
    print(f"Database saved at: {OUTPUT_FILE}")
    print("=" * 45)


if __name__ == "__main__":
    main()
