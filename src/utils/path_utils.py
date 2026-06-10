from pathlib import Path
from datetime import date

from config.settings import (
    LOGS_DIR,
    MODELS_DIR,
    PROCESSED_DATASET_DIR,
    RAW_DATASET_DIR,
    REPORTS_DIR,
)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def create_dir_if_not_exists(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def make_dir(path: str | Path) -> Path:
    return create_dir_if_not_exists(path)


def resolve_from_root(*parts: str) -> Path:
    return get_project_root().joinpath(*parts)


def create_project_directories() -> None:
    required_directories = [
        RAW_DATASET_DIR,
        PROCESSED_DATASET_DIR,
        MODELS_DIR,
        LOGS_DIR,
        REPORTS_DIR,
    ]

    for directory in required_directories:
        create_dir_if_not_exists(directory)


def get_today_report_path() -> Path:
    today = date.today().strftime("%Y-%m-%d")
    return REPORTS_DIR / f"attendance_{today}.xlsx"
