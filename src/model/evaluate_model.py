from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from config.settings import LABEL_ENCODER_PATH, MODELS_DIR, REPORTS_DIR
from src.data.dataset_loader import load_images_from_directory
from src.utils.path_utils import create_dir_if_not_exists

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import train_test_split
except ImportError:
    accuracy_score = None
    classification_report = None
    confusion_matrix = None
    f1_score = None
    precision_score = None
    recall_score = None
    train_test_split = None

try:
    from tensorflow.keras.models import load_model
except ImportError:
    load_model = None


MODEL_PATH = MODELS_DIR / "face_recognition_model.h5"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"


def check_dependencies() -> None:
    """Kiem tra cac thu vien can thiet truoc khi danh gia model."""
    if load_model is None:
        raise ImportError("Khong import duoc TensorFlow/Keras. Hay chay: pip install -r requirements.txt")

    required_sklearn_items = [
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        train_test_split,
    ]
    if any(item is None for item in required_sklearn_items):
        raise ImportError("Khong import duoc scikit-learn. Hay chay: pip install -r requirements.txt")

    if plt is None:
        raise ImportError("Khong import duoc matplotlib. Hay chay: pip install -r requirements.txt")


def load_trained_model():
    """Load model da huan luyen tu thu muc models."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Chua co model: {MODEL_PATH}")

    return load_model(str(MODEL_PATH))


def load_saved_label_encoder():
    """Load LabelEncoder da luu sau khi train."""
    if not LABEL_ENCODER_PATH.exists():
        raise FileNotFoundError(f"Chua co label encoder: {LABEL_ENCODER_PATH}")

    with open(LABEL_ENCODER_PATH, "rb") as file:
        return pickle.load(file)


def load_validation_dataset(label_encoder, test_size: float = 0.2, random_state: int = 42):
    """Load lai dataset va tach tap validation giong qua trinh train."""
    X, y_labels = load_images_from_directory()
    y = label_encoder.transform(y_labels)

    if len(label_encoder.classes_) < 2:
        raise ValueError("Can it nhat 2 sinh vien/class de danh gia model.")

    _, X_val, _, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_val, y_val


def predict_validation_set(model, X_val: np.ndarray) -> np.ndarray:
    """Du doan nhan cho tap validation."""
    probabilities = model.predict(X_val)
    return np.argmax(probabilities, axis=1)


def save_classification_report(y_true, y_pred, class_names: list[str]) -> Path:
    """Tinh va luu classification report ra file txt."""
    create_dir_if_not_exists(CLASSIFICATION_REPORT_PATH.parent)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(report)

    print(f"Da luu classification report: {CLASSIFICATION_REPORT_PATH}")
    return CLASSIFICATION_REPORT_PATH


def save_confusion_matrix(y_true, y_pred, class_names: list[str]) -> Path:
    """Ve va luu confusion matrix thanh file PNG."""
    create_dir_if_not_exists(CONFUSION_MATRIX_PATH.parent)

    matrix = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            color = "white" if matrix[row_index, col_index] > threshold else "black"
            plt.text(
                col_index,
                row_index,
                str(matrix[row_index, col_index]),
                ha="center",
                va="center",
                color=color,
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()

    print(f"Da luu confusion matrix: {CONFUSION_MATRIX_PATH}")
    return CONFUSION_MATRIX_PATH


def calculate_metrics(y_true, y_pred) -> dict:
    """Tinh cac chi so danh gia chinh."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def print_metrics(metrics: dict) -> None:
    """In cac chi so danh gia chinh ra terminal."""
    print("\nKet qua danh gia model:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1_score']:.4f}")


def evaluate_face_model() -> dict:
    """Load model, du doan tap validation, luu bao cao va tra ve ket qua."""
    check_dependencies()

    model = load_trained_model()
    label_encoder = load_saved_label_encoder()
    class_names = list(label_encoder.classes_)

    X_val, y_val = load_validation_dataset(label_encoder)
    y_pred = predict_validation_set(model, X_val)

    metrics = calculate_metrics(y_val, y_pred)
    report_path = save_classification_report(y_val, y_pred, class_names)
    confusion_matrix_path = save_confusion_matrix(y_val, y_pred, class_names)

    print(f"So luong anh validation: {len(X_val)}")
    print_metrics(metrics)

    return {
        **metrics,
        "classification_report_path": report_path,
        "confusion_matrix_path": confusion_matrix_path,
        "validation_images": len(X_val),
    }


def evaluate_model() -> None:
    """Ham tuong thich cu de chay danh gia bang terminal."""
    evaluate_face_model()


def main() -> None:
    try:
        evaluate_model()
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Loi danh gia model: {exc}")
        print("Hay kiem tra model, label encoder, dataset/processed va thu vien can thiet.")


if __name__ == "__main__":
    main()
