from __future__ import annotations

from pathlib import Path

from src.utils.path_utils import create_dir_if_not_exists

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def plot_training_history(history, save_path: str | Path) -> None:
    """Ve va luu bieu do accuracy/loss cua qua trinh huan luyen."""
    if plt is None:
        raise ImportError("Khong import duoc matplotlib. Hay chay: pip install -r requirements.txt")

    save_path = Path(save_path)
    create_dir_if_not_exists(save_path.parent)

    # Lay du lieu tu doi tuong History cua Keras.
    accuracy = history.history.get("accuracy", [])
    val_accuracy = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    if not loss:
        raise ValueError("Khong co du lieu lich su huan luyen de ve bieu do.")

    epochs_range = range(1, len(loss) + 1)

    plt.figure(figsize=(12, 5))

    # Bieu do accuracy cua tap train va validation.
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, accuracy, label="Training Accuracy")
    plt.plot(epochs_range, val_accuracy, label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Bieu do loss cua tap train va validation.
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Da luu bieu do huan luyen: {save_path}")
