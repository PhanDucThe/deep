from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from config.settings import LOGS_DIR
from src.utils.path_utils import create_dir_if_not_exists

try:
    import pandas as pd
except ImportError:
    pd = None


TRAINING_HISTORY_LOG_PATH = LOGS_DIR / "training_history.csv"

TRAINING_LOG_COLUMNS = [
    "training_id",
    "model_type",
    "image_size",
    "batch_size",
    "epochs",
    "fine_tune",
    "fine_tune_epochs",
    "use_augmentation",
    "num_classes",
    "num_train_images",
    "num_val_images",
    "final_train_accuracy",
    "final_val_accuracy",
    "final_train_loss",
    "final_val_loss",
    "model_path",
    "training_time",
    "created_at",
]


def validate_training_info(training_info: dict) -> None:
    """Kiem tra cac truong bat buoc truoc khi ghi log."""
    missing_fields = [
        column
        for column in TRAINING_LOG_COLUMNS
        if column != "training_id" and column != "created_at" and column not in training_info
    ]

    if missing_fields:
        raise ValueError(f"Thieu thong tin training log: {', '.join(missing_fields)}")


def log_training_result(**training_info) -> Path:
    """Ghi metadata cua mot lan train vao outputs/logs/training_history.csv."""
    if pd is None:
        raise ImportError("Khong import duoc pandas. Hay chay: pip install -r requirements.txt")

    validate_training_info(training_info)
    create_dir_if_not_exists(TRAINING_HISTORY_LOG_PATH.parent)

    log_row = {
        "training_id": training_info.get("training_id", str(uuid4())),
        "created_at": training_info.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        **training_info,
    }
    log_row = {column: log_row.get(column, "") for column in TRAINING_LOG_COLUMNS}

    new_log_df = pd.DataFrame([log_row], columns=TRAINING_LOG_COLUMNS)

    if TRAINING_HISTORY_LOG_PATH.exists():
        history_df = pd.read_csv(TRAINING_HISTORY_LOG_PATH, dtype=str).fillna("")
        history_df = history_df.reindex(columns=TRAINING_LOG_COLUMNS, fill_value="")
        history_df = pd.concat([history_df, new_log_df], ignore_index=True)
    else:
        history_df = new_log_df

    history_df.to_csv(TRAINING_HISTORY_LOG_PATH, index=False, encoding="utf-8")
    return TRAINING_HISTORY_LOG_PATH
