from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

try:
    import cv2
except ImportError:
    cv2 = None

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import IMAGE_SIZE, PROCESSED_DATASET_DIR, RAW_DATASET_DIR
from src.utils.path_utils import create_dir_if_not_exists


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class PreprocessStats:
    total_images: int = 0
    success_images: int = 0
    error_images: int = 0
    no_face_images: int = 0


def is_image_file(path: Path) -> bool:
    """Kiem tra file co phai dinh dang anh duoc ho tro hay khong."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def normalize_face(face):
    """Chuan hoa anh khuon mat truoc khi luu.

    O buoc nay anh duoc chuan hoa bang histogram equalization tren kenh Y
    de giam anh huong cua anh sang, sau do luu lai dang JPG 160x160.
    """
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    ycrcb_face = cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb_face)
    y_channel = cv2.equalizeHist(y_channel)
    normalized_face = cv2.merge((y_channel, cr_channel, cb_channel))
    return cv2.cvtColor(normalized_face, cv2.COLOR_YCrCb2BGR)


def preprocess_image(
    image_path: Path,
    output_path: Path,
    face_detector,
) -> str:
    """Xu ly mot anh: doc anh, tim mat, cat, resize, chuan hoa va luu."""
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    image = cv2.imread(str(image_path))
    if image is None:
        return "error"

    face_box = face_detector.get_largest_face(image)
    if face_box is None:
        return "no_face"

    face = face_detector.crop_face(image, face_box)
    resized_face = face_detector.resize_face(face, IMAGE_SIZE)
    if resized_face is None:
        return "error"

    normalized_face = normalize_face(resized_face)
    create_dir_if_not_exists(output_path.parent)

    if not cv2.imwrite(str(output_path), normalized_face):
        return "error"

    return "success"


def preprocess_student_folder(
    student_raw_dir: Path,
    student_processed_dir: Path,
    face_detector,
    stats: PreprocessStats,
) -> None:
    """Tien xu ly toan bo anh cua mot sinh vien."""
    image_paths = sorted(path for path in student_raw_dir.iterdir() if is_image_file(path))

    for image_path in image_paths:
        stats.total_images += 1
        output_path = student_processed_dir / image_path.name
        result = preprocess_image(image_path, output_path, face_detector)

        if result == "success":
            stats.success_images += 1
            print(f"OK: {image_path} -> {output_path}")
        elif result == "no_face":
            stats.no_face_images += 1
            print(f"Khong tim thay khuon mat: {image_path}")
        else:
            stats.error_images += 1
            print(f"Loi xu ly anh: {image_path}")


def preprocess_dataset() -> PreprocessStats:
    """Doc dataset/raw va luu anh khuon mat da xu ly sang dataset/processed."""
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    from src.face.face_detector import FaceDetector

    create_dir_if_not_exists(PROCESSED_DATASET_DIR)
    face_detector = FaceDetector()
    stats = PreprocessStats()

    if not RAW_DATASET_DIR.exists():
        print(f"Thu muc dataset raw khong ton tai: {RAW_DATASET_DIR}")
        return stats

    student_dirs = sorted(path for path in RAW_DATASET_DIR.iterdir() if path.is_dir())
    if not student_dirs:
        print(f"Chua co thu muc sinh vien trong: {RAW_DATASET_DIR}")
        return stats

    for student_raw_dir in student_dirs:
        student_processed_dir = PROCESSED_DATASET_DIR / student_raw_dir.name
        create_dir_if_not_exists(student_processed_dir)
        preprocess_student_folder(student_raw_dir, student_processed_dir, face_detector, stats)

    return stats


def preprocess_all_faces() -> PreprocessStats:
    """Ham goi tien xu ly toan bo anh, dung cho Streamlit va cac module khac."""
    return preprocess_dataset()


def print_stats(stats: PreprocessStats) -> None:
    """In thong ke sau khi tien xu ly dataset."""
    print("\nThong ke tien xu ly:")
    print(f"Tong so anh xu ly: {stats.total_images}")
    print(f"So anh thanh cong: {stats.success_images}")
    print(f"So anh loi: {stats.error_images}")
    print(f"So anh khong tim thay khuon mat: {stats.no_face_images}")


def main() -> None:
    stats = preprocess_dataset()
    print_stats(stats)


if __name__ == "__main__":
    main()
