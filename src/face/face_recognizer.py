from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from config.settings import (
    CONFIDENCE_THRESHOLD,
    FACE_MODEL_PATH,
    IMAGE_SIZE,
    LABEL_ENCODER_PATH,
)

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from tensorflow.keras.models import load_model
except ImportError:
    load_model = None


class FaceRecognizer:
    """Nhan dien sinh vien tu anh khuon mat bang model da train."""

    def __init__(self) -> None:
        if cv2 is None:
            raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

        if load_model is None:
            raise ImportError("Khong import duoc TensorFlow/Keras. Hay chay: pip install -r requirements.txt")

        if not FACE_MODEL_PATH.exists():
            raise FileNotFoundError(f"Chua co model: {FACE_MODEL_PATH}")

        if not LABEL_ENCODER_PATH.exists():
            raise FileNotFoundError(f"Chua co label encoder: {LABEL_ENCODER_PATH}")

        from src.face.face_detector import FaceDetector

        self.model = load_model(str(FACE_MODEL_PATH))
        self.label_encoder = self._load_label_encoder()
        self.face_detector = FaceDetector()

    def _load_label_encoder(self):
        """Load LabelEncoder de doi class index ve ten sinh vien."""
        with open(LABEL_ENCODER_PATH, "rb") as file:
            return pickle.load(file)

    def preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """Resize va chuan hoa anh khuon mat ve dung input cua model."""
        if face_image is None or face_image.size == 0:
            raise ValueError("Anh khuon mat khong hop le.")

        # Dataset train duoc doc bang OpenCV va doi tu BGR sang RGB.
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        face_normalized = face_resized.astype("float32") / 255.0

        # Them batch dimension: (160, 160, 3) -> (1, 160, 160, 3).
        return np.expand_dims(face_normalized, axis=0)

    def predict_face(self, face_image: np.ndarray) -> tuple[str, float]:
        """Du doan nhan sinh vien va confidence tu anh khuon mat da cat."""
        processed_face = self.preprocess_face(face_image)
        probabilities = self.model.predict(processed_face, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        confidence_score = float(probabilities[predicted_index])

        if confidence_score < CONFIDENCE_THRESHOLD:
            return "UNKNOWN", confidence_score

        predicted_label = self.label_encoder.inverse_transform([predicted_index])[0]
        return str(predicted_label), confidence_score

    def recognize_from_image(self, image: np.ndarray) -> dict:
        """Phat hien khuon mat trong anh va tra ve ket qua nhan dien."""
        if image is None or image.size == 0:
            raise ValueError("Anh dau vao khong hop le.")

        face_box = self.face_detector.get_largest_face(image)
        if face_box is None:
            return {
                "predicted_label": "UNKNOWN",
                "confidence_score": 0.0,
                "face_box": None,
                "message": "Khong tim thay khuon mat trong anh.",
            }

        face_image = self.face_detector.crop_face(image, face_box)
        if face_image is None:
            return {
                "predicted_label": "UNKNOWN",
                "confidence_score": 0.0,
                "face_box": face_box,
                "message": "Khong cat duoc khuon mat.",
            }

        predicted_label, confidence_score = self.predict_face(face_image)
        return {
            "predicted_label": predicted_label,
            "confidence_score": confidence_score,
            "face_box": face_box,
            "message": "Nhan dien thanh cong.",
        }


def main() -> None:
    if len(sys.argv) < 2:
        print("Cach dung: python -m src.face.face_recognizer path\\to\\image.jpg")
        return

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Khong tim thay anh mau: {image_path}")
        return

    if cv2 is None:
        print("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")
        return

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Khong doc duoc anh: {image_path}")
        return

    try:
        recognizer = FaceRecognizer()
        result = recognizer.recognize_from_image(image)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Loi nhan dien khuon mat: {exc}")
        return

    print("Ket qua nhan dien:")
    print(f"Label: {result['predicted_label']}")
    print(f"Confidence: {result['confidence_score']:.4f}")
    print(f"Face box: {result['face_box']}")
    print(f"Message: {result['message']}")


if __name__ == "__main__":
    main()
