from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import IMAGE_SIZE, LABEL_ENCODER_PATH, PROCESSED_DATASET_DIR
from src.utils.path_utils import create_dir_if_not_exists

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
except ImportError:
    train_test_split = None
    LabelEncoder = None


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image_file(path: Path) -> bool:
    """Kiem tra file co phai la anh hop le hay khong."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def load_image(image_path: Path) -> np.ndarray | None:
    """Doc anh, resize ve IMAGE_SIZE va chuan hoa pixel ve khoang [0, 1]."""
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    image = cv2.imread(str(image_path))
    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = image.astype("float32") / 255.0
    return image


def load_images_from_directory(
    dataset_dir: Path = PROCESSED_DATASET_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Doc toan bo anh trong dataset/processed va tao X, y tu ten thu muc."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc dataset processed: {dataset_dir}")

    student_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    if not student_dirs:
        raise ValueError(f"dataset/processed dang rong: {dataset_dir}")

    images: list[np.ndarray] = []
    labels: list[str] = []

    for student_dir in student_dirs:
        image_paths = sorted(path for path in student_dir.iterdir() if is_image_file(path))

        for image_path in image_paths:
            image = load_image(image_path)
            if image is None:
                print(f"Bo qua anh loi: {image_path}")
                continue

            images.append(image)
            labels.append(student_dir.name)

    if not images:
        raise ValueError(f"Khong co anh hop le trong dataset processed: {dataset_dir}")

    X = np.array(images, dtype="float32")
    y = np.array(labels)
    return X, y


def save_label_encoder(label_encoder: LabelEncoder) -> None:
    """Luu LabelEncoder de dung lai khi du doan va diem danh."""
    create_dir_if_not_exists(LABEL_ENCODER_PATH.parent)

    with open(LABEL_ENCODER_PATH, "wb") as file:
        pickle.dump(label_encoder, file)

    print(f"Da luu LabelEncoder: {LABEL_ENCODER_PATH}")


def prepare_dataset(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """Load anh, ma hoa label va chia du lieu train/validation."""
    if train_test_split is None or LabelEncoder is None:
        raise ImportError("Khong import duoc scikit-learn. Hay chay: pip install -r requirements.txt")

    X, y_labels = load_images_from_directory()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_labels)

    class_count = len(label_encoder.classes_)
    print(f"So luong class sinh vien: {class_count}")

    if class_count < 2:
        raise ValueError("Can it nhat 2 sinh vien/class de chia train va validation.")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"So luong anh train: {len(X_train)}")
    print(f"So luong anh validation: {len(X_val)}")

    return X_train, X_val, y_train, y_val, label_encoder


def main() -> None:
    try:
        X_train, X_val, y_train, y_val, label_encoder = prepare_dataset()
        save_label_encoder(label_encoder)

        print("Load dataset thanh cong.")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_val shape: {X_val.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_val shape: {y_val.shape}")
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Loi dataset: {exc}")


if __name__ == "__main__":
    main()
