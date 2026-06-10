from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

from config.settings import (
    BATCH_SIZE,
    EPOCHS,
    IMAGE_SIZE,
    LABEL_ENCODER_PATH,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.data.dataset_loader import prepare_dataset, save_label_encoder
from src.utils.path_utils import create_dir_if_not_exists
from src.utils.plot_utils import plot_training_history

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
except ImportError:
    tf = None
    EarlyStopping = None
    ModelCheckpoint = None
    ReduceLROnPlateau = None


MODEL_PATHS = {
    "cnn": MODELS_DIR / "cnn_face_recognition_model.h5",
    "mobilenet": MODELS_DIR / "mobilenet_face_recognition_model.h5",
}
TRAINING_HISTORY_PLOT_PATH = REPORTS_DIR / "training_history.png"


def merge_histories(*histories):
    """Gop history cua nhieu giai doan train de ve chung mot bieu do."""
    merged_history = {}

    for history in histories:
        if history is None:
            continue

        for metric_name, metric_values in history.history.items():
            merged_history.setdefault(metric_name, [])
            merged_history[metric_name].extend(metric_values)

    return SimpleNamespace(history=merged_history)


def get_model_path(model_type: str):
    """Lay duong dan luu model theo loai model."""
    if model_type not in MODEL_PATHS:
        raise ValueError("model_type khong hop le. Chi chap nhan: cnn, mobilenet.")

    return MODEL_PATHS[model_type]


def create_callbacks(model_path) -> list:
    """Tao cac callback giup qua trinh train on dinh hon."""
    if ModelCheckpoint is None or EarlyStopping is None or ReduceLROnPlateau is None:
        raise ImportError("Khong import duoc TensorFlow/Keras. Hay chay: pip install -r requirements.txt")

    create_dir_if_not_exists(MODELS_DIR)

    return [
        # Luu model tot nhat dua tren validation loss.
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
        # Dung som neu model khong con cai thien.
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # Giam learning rate khi validation loss bi chung.
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def create_train_dataset(X_train, y_train, batch_size: int, use_augmentation: bool):
    """Tao tf.data dataset cho tap train, chi augmentation tren tap train."""
    if tf is None:
        raise ImportError("Khong import duoc TensorFlow/Keras. Hay chay: pip install -r requirements.txt")

    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(buffer_size=len(X_train))
    train_dataset = train_dataset.batch(batch_size)

    if use_augmentation:
        from src.data.data_augmentation import get_data_augmentation

        data_augmentation = get_data_augmentation()

        # training=True dam bao cac layer augmentation chi bien doi anh train.
        train_dataset = train_dataset.map(
            lambda images, labels: (data_augmentation(images, training=True), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return train_dataset.prefetch(tf.data.AUTOTUNE)


def create_validation_dataset(X_val, y_val, batch_size: int):
    """Tao tf.data dataset cho validation, khong ap dung augmentation."""
    if tf is None:
        raise ImportError("Khong import duoc TensorFlow/Keras. Hay chay: pip install -r requirements.txt")

    return (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def print_final_training_result(history) -> None:
    """In ket qua train cuoi cung ra terminal."""
    if not history.history.get("loss"):
        print("Khong co lich su train de hien thi.")
        return

    final_train_loss = history.history["loss"][-1]
    final_train_accuracy = history.history["accuracy"][-1]
    final_val_loss = history.history["val_loss"][-1]
    final_val_accuracy = history.history["val_accuracy"][-1]

    print("\nKet qua train cuoi cung:")
    print(f"Train loss: {final_train_loss:.4f}")
    print(f"Train accuracy: {final_train_accuracy:.4f}")
    print(f"Validation loss: {final_val_loss:.4f}")
    print(f"Validation accuracy: {final_val_accuracy:.4f}")


def get_final_metrics(history) -> dict:
    """Lay metric cuoi cung tu history da train."""
    required_metrics = ["loss", "accuracy", "val_loss", "val_accuracy"]
    missing_metrics = [metric for metric in required_metrics if not history.history.get(metric)]

    if missing_metrics:
        raise ValueError(f"Thieu metric trong history: {', '.join(missing_metrics)}")

    return {
        "final_train_loss": float(history.history["loss"][-1]),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
    }


def build_model_by_type(model_type: str, input_shape: tuple[int, int, int], num_classes: int):
    """Tao model theo lua chon cnn hoac mobilenet."""
    if model_type == "cnn":
        from src.model.cnn_model import build_cnn_model, print_model_summary

        model = build_cnn_model(input_shape=input_shape, num_classes=num_classes)
        return model, print_model_summary

    if model_type == "mobilenet":
        from src.model.mobilenet_model import build_mobilenet_model

        model = build_mobilenet_model(input_shape=input_shape, num_classes=num_classes)
        return model, lambda current_model: current_model.summary()

    raise ValueError("model_type khong hop le. Chi chap nhan: cnn, mobilenet.")


def train_face_model(
    epochs: int | None = None,
    batch_size: int | None = None,
    model_type: str = "mobilenet",
    fine_tune: bool = False,
    fine_tune_epochs: int = 10,
    unfreeze_layers: int = 30,
    fine_tune_lr: float = 1e-5,
    use_augmentation: bool = True,
) -> dict:
    """Load dataset, tao model theo model_type, train va tra ve cac duong dan ket qua."""
    model_type = model_type.lower().strip()
    model_path = get_model_path(model_type)

    if fine_tune and model_type != "mobilenet":
        raise ValueError("fine_tune chi ho tro cho model_type='mobilenet'.")

    effective_epochs = epochs if epochs is not None else EPOCHS
    effective_batch_size = batch_size if batch_size is not None else BATCH_SIZE

    if effective_epochs <= 0:
        raise ValueError("epochs phai lon hon 0.")
    if effective_batch_size <= 0:
        raise ValueError("batch_size phai lon hon 0.")
    if fine_tune_epochs <= 0:
        raise ValueError("fine_tune_epochs phai lon hon 0.")
    if unfreeze_layers <= 0:
        raise ValueError("unfreeze_layers phai lon hon 0.")
    if fine_tune_lr <= 0:
        raise ValueError("fine_tune_lr phai lon hon 0.")

    training_start_time = time.perf_counter()

    X_train, X_val, y_train, y_val, label_encoder = prepare_dataset()
    num_classes = len(label_encoder.classes_)
    input_shape = (*IMAGE_SIZE, 3)

    print(f"Dang su dung model: {model_type}")
    print(f"Su dung Data Augmentation: {'Co' if use_augmentation else 'Khong'}")
    model, print_model_summary = build_model_by_type(model_type, input_shape, num_classes)
    print_model_summary(model)

    train_dataset = create_train_dataset(
        X_train,
        y_train,
        batch_size=effective_batch_size,
        use_augmentation=use_augmentation,
    )
    validation_dataset = create_validation_dataset(X_val, y_val, batch_size=effective_batch_size)

    print("\nGiai doan 1: Feature Extraction")
    feature_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=effective_epochs,
        callbacks=create_callbacks(model_path),
    )

    fine_tune_history = None
    if fine_tune:
        from src.model.mobilenet_model import unfreeze_last_layers

        print("\nGiai doan 2: Fine-tuning")
        print(f"Unfreeze {unfreeze_layers} layer cuoi cua MobileNetV2.")
        print(f"Fine-tune learning rate: {fine_tune_lr}")

        model = unfreeze_last_layers(
            model,
            num_layers=unfreeze_layers,
            learning_rate=fine_tune_lr,
        )

        fine_tune_history = model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=fine_tune_epochs,
            callbacks=create_callbacks(model_path),
        )

    history = merge_histories(feature_history, fine_tune_history)
    final_metrics = get_final_metrics(history)
    training_time = round(time.perf_counter() - training_start_time, 2)

    create_dir_if_not_exists(model_path.parent)
    model.save(model_path)
    print(f"Da luu model: {model_path}")

    save_label_encoder(label_encoder)
    plot_training_history(history, TRAINING_HISTORY_PLOT_PATH)
    print_final_training_result(history)

    from src.model.training_logger import log_training_result

    training_log_path = log_training_result(
        model_type=model_type,
        image_size=f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}",
        batch_size=effective_batch_size,
        epochs=effective_epochs,
        fine_tune=fine_tune,
        fine_tune_epochs=fine_tune_epochs if fine_tune else 0,
        use_augmentation=use_augmentation,
        num_classes=num_classes,
        num_train_images=len(X_train),
        num_val_images=len(X_val),
        final_train_accuracy=final_metrics["final_train_accuracy"],
        final_val_accuracy=final_metrics["final_val_accuracy"],
        final_train_loss=final_metrics["final_train_loss"],
        final_val_loss=final_metrics["final_val_loss"],
        model_path=str(model_path),
        training_time=training_time,
    )
    print(f"Da luu training log: {training_log_path}")

    return {
        "model_type": model_type,
        "model_path": model_path,
        "best_model_path": model_path,
        "label_encoder_path": LABEL_ENCODER_PATH,
        "training_plot_path": TRAINING_HISTORY_PLOT_PATH,
        "history": history,
        "feature_history": feature_history,
        "fine_tune_history": fine_tune_history,
        "use_augmentation": use_augmentation,
        "training_log_path": training_log_path,
        "training_time": training_time,
        **final_metrics,
    }


def train_model(
    model_type: str = "mobilenet",
    fine_tune: bool = False,
    fine_tune_epochs: int = 10,
    unfreeze_layers: int = 30,
    fine_tune_lr: float = 1e-5,
    use_augmentation: bool = True,
) -> None:
    """Ham tuong thich cu de chay train bang terminal."""
    train_face_model(
        model_type=model_type,
        fine_tune=fine_tune,
        fine_tune_epochs=fine_tune_epochs,
        unfreeze_layers=unfreeze_layers,
        fine_tune_lr=fine_tune_lr,
        use_augmentation=use_augmentation,
    )


def parse_args() -> argparse.Namespace:
    """Doc tham so command line."""
    parser = argparse.ArgumentParser(description="Train face recognition model.")
    parser.add_argument(
        "--model",
        choices=["cnn", "mobilenet"],
        default="mobilenet",
        help="Loai model can train: cnn hoac mobilenet.",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Bat fine-tuning cho MobileNetV2 sau giai doan feature extraction.",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=10,
        help="So epoch cho giai doan fine-tuning.",
    )
    parser.add_argument(
        "--unfreeze-layers",
        type=int,
        default=30,
        help="So layer cuoi cua MobileNetV2 duoc mo khoa khi fine-tuning.",
    )
    parser.add_argument(
        "--fine-tune-lr",
        type=float,
        default=1e-5,
        help="Learning rate nho cho giai doan fine-tuning.",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Tat Data Augmentation khi train.",
    )
    return parser.parse_args()


def main() -> None:
    try:
        args = parse_args()
        train_model(
            model_type=args.model,
            fine_tune=args.fine_tune,
            fine_tune_epochs=args.fine_tune_epochs,
            unfreeze_layers=args.unfreeze_layers,
            fine_tune_lr=args.fine_tune_lr,
            use_augmentation=not args.no_augmentation,
        )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Loi huan luyen model: {exc}")
        print("Hay kiem tra lai dataset/processed va cai thu vien bang: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
