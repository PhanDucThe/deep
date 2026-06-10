from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FaceDetector:
    """Phat hien va cat khuon mat bang OpenCV Haar Cascade."""

    def __init__(
        self,
        cascade_path: str | Path | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (40, 40),
    ) -> None:
        if cascade_path is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(str(cascade_path))
        if self.face_cascade.empty():
            raise RuntimeError(f"Khong load duoc Haar Cascade: {cascade_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Tra ve danh sach box khuon mat dang (x, y, w, h)."""
        if image is None or image.size == 0:
            return []

        # Haar Cascade lam viec tot hon tren anh xam.
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

        if len(faces) == 0:
            return []

        return [tuple(map(int, face_box)) for face_box in faces]

    def crop_face(self, image: np.ndarray, face_box: tuple[int, int, int, int]) -> np.ndarray | None:
        """Cat khuon mat tu anh goc dua tren box (x, y, w, h)."""
        if image is None or image.size == 0:
            return None

        x, y, width, height = face_box
        image_height, image_width = image.shape[:2]

        # Gioi han toa do trong kich thuoc anh de tranh loi cat ngoai bien.
        x1 = max(x, 0)
        y1 = max(y, 0)
        x2 = min(x + width, image_width)
        y2 = min(y + height, image_height)

        if x1 >= x2 or y1 >= y2:
            return None

        return image[y1:y2, x1:x2]

    def resize_face(self, face: np.ndarray, size: tuple[int, int] = (160, 160)) -> np.ndarray | None:
        """Resize khuon mat ve kich thuoc dau vao cho mo hinh."""
        if face is None or face.size == 0:
            return None

        return cv2.resize(face, size, interpolation=cv2.INTER_AREA)

    def get_largest_face(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        """Lay khuon mat lon nhat trong anh, tra ve None neu khong tim thay."""
        faces = self.detect_faces(image)
        if not faces:
            return None

        return max(faces, key=lambda box: box[2] * box[3])
