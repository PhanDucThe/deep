from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT_DIR

DATASET_DIR = ROOT_DIR / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw"
PROCESSED_DATASET_DIR = DATASET_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"

OUTPUTS_DIR = ROOT_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

SRC_DIR = ROOT_DIR / "src"
APP_DIR = ROOT_DIR / "app"

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20

FACE_MODEL_PATH = MODELS_DIR / "face_recognition_model.h5"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
CONFIDENCE_THRESHOLD = 0.75


def print_project_paths() -> None:
    print(f"ROOT_DIR: {ROOT_DIR}")
    print(f"RAW_DATASET_DIR: {RAW_DATASET_DIR}")
    print(f"PROCESSED_DATASET_DIR: {PROCESSED_DATASET_DIR}")
    print(f"MODELS_DIR: {MODELS_DIR}")
    print(f"OUTPUTS_DIR: {OUTPUTS_DIR}")
    print(f"LOGS_DIR: {LOGS_DIR}")
    print(f"REPORTS_DIR: {REPORTS_DIR}")
    print(f"FACE_MODEL_PATH: {FACE_MODEL_PATH}")
    print(f"LABEL_ENCODER_PATH: {LABEL_ENCODER_PATH}")
    print(f"CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")


if __name__ == "__main__":
    print_project_paths()
