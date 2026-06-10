from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def build_cnn_model(input_shape: tuple[int, int, int], num_classes: int) -> Model:
    """Tao va compile mo hinh CNN de phan loai khuon mat sinh vien."""
    if num_classes < 2:
        raise ValueError("num_classes phai >= 2 de train mo hinh phan loai.")

    model = Sequential(
        [
            Input(shape=input_shape),

            # Block 1: hoc cac dac trung canh va texture co ban.
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),

            # Block 2: tang so filter de hoc dac trung khuon mat phuc tap hon.
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            # Block 3: trich xuat dac trung muc cao.
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.30),

            # Block 4: gom thong tin truoc khi dua vao lop phan loai.
            Conv2D(256, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            GlobalAveragePooling2D(),

            # Lop fully-connected de phan loai tung sinh vien.
            Dense(128, activation="relu"),
            Dropout(0.50),
            Dense(num_classes, activation="softmax"),
        ],
        name="face_attendance_cnn",
    )

    model.compile(
        optimizer=Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def print_model_summary(model: Model) -> None:
    """In cau truc model ra terminal."""
    model.summary()
