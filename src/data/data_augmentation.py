from __future__ import annotations

try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import RandomContrast, RandomFlip, RandomRotation, RandomZoom
except ImportError:
    tf = None
    Sequential = None
    RandomContrast = None
    RandomFlip = None
    RandomRotation = None
    RandomZoom = None


def get_data_augmentation() -> Sequential:
    """Tao pipeline Data Augmentation nhe cho anh khuon mat.

    Cac tham so duoc giu nhe de tang do da dang du lieu nhung khong lam
    bien dang khuon mat qua manh.
    """
    if tf is None:
        raise ImportError("Khong import duoc TensorFlow. Hay chay: pip install -r requirements.txt")

    augmentation_layers = [
        RandomFlip("horizontal"),
        RandomRotation(0.05),
        RandomZoom(height_factor=0.08, width_factor=0.08),
        RandomContrast(0.10),
    ]

    # RandomBrightness co tren cac phien ban TensorFlow moi. Neu khong co thi bo qua.
    if hasattr(tf.keras.layers, "RandomBrightness"):
        augmentation_layers.append(tf.keras.layers.RandomBrightness(factor=0.08))

    return Sequential(augmentation_layers, name="data_augmentation")
