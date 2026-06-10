from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from config.settings import IMAGE_SIZE


def build_mobilenet_model(
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = 2,
) -> Model:
    """Tao model nhan dien khuon mat bang Transfer Learning voi MobileNetV2."""
    if num_classes < 2:
        raise ValueError("num_classes phai >= 2 de train mo hinh phan loai.")

    # MobileNetV2 pretrained ImageNet dung de trich xuat dac trung anh.
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )

    # Freeze base model ban dau de train nhanh va tranh pha vo trong so pretrained.
    base_model.trainable = False

    model = Sequential(
        [
            Input(shape=input_shape),
            base_model,

            # Chuyen feature map thanh vector dac trung gon.
            GlobalAveragePooling2D(),
            Dropout(0.30),

            # Lop fully-connected hoc dac trung rieng cua dataset sinh vien.
            Dense(128, activation="relu"),
            Dropout(0.50),

            # Softmax output theo so luong sinh vien/class.
            Dense(num_classes, activation="softmax"),
        ],
        name="face_attendance_mobilenetv2",
    )

    model.compile(
        optimizer=Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def unfreeze_last_layers(model: Model, num_layers: int = 30, learning_rate: float = 1e-5) -> Model:
    """Mo khoa mot so layer cuoi cua MobileNetV2 de fine-tuning."""
    if num_layers <= 0:
        raise ValueError("num_layers phai lon hon 0.")
    if learning_rate <= 0:
        raise ValueError("learning_rate phai lon hon 0.")

    # Tim base model MobileNetV2 nam ben trong Sequential.
    base_model = None
    for layer in model.layers:
        if isinstance(layer, Model) and layer.name.startswith("mobilenetv2"):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Khong tim thay base model MobileNetV2 trong model.")

    base_model.trainable = True

    # Freeze phan dau, chi fine-tune num_layers layer cuoi.
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    for layer in base_model.layers[-num_layers:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
