from __future__ import annotations

import re
from pathlib import Path

from config.settings import RAW_DATASET_DIR
from src.utils.path_utils import create_dir_if_not_exists

try:
    import cv2
except ImportError:
    cv2 = None


DEFAULT_MAX_IMAGES = 50
WINDOW_NAME = "Collect Face Dataset"


def normalize_folder_name(value: str) -> str:
    """Chuyen chuoi ve dang an toan de dat ten thu muc."""
    value = value.strip().replace(" ", "_")
    return re.sub(r"[^a-zA-Z0-9_-]", "", value)


def get_student_info() -> tuple[str, str]:
    """Nhap ma sinh vien va ho ten tu ban phim khi chay bang terminal."""
    student_id = input("Nhap student_id: ").strip()
    full_name = input("Nhap full_name: ").strip()

    if not student_id or not full_name:
        raise ValueError("student_id va full_name khong duoc de trong.")

    return student_id, full_name


def get_student_image_dir(student_id: str, full_name: str) -> Path:
    """Tao duong dan thu muc luu anh theo dang student_id_full_name."""
    safe_student_id = normalize_folder_name(student_id)
    safe_full_name = normalize_folder_name(full_name)

    if not safe_student_id or not safe_full_name:
        raise ValueError("student_id hoac full_name khong hop le sau khi chuan hoa.")

    return RAW_DATASET_DIR / f"{safe_student_id}_{safe_full_name}"


def get_next_image_index(student_dir: Path) -> int:
    """Tim so thu tu anh tiep theo neu thu muc da co anh tu truoc."""
    image_files = sorted(student_dir.glob("image_*.jpg"))
    if not image_files:
        return 1

    last_image = image_files[-1].stem
    try:
        return int(last_image.split("_")[-1]) + 1
    except ValueError:
        return len(image_files) + 1


def draw_capture_info(frame, captured_count: int, max_images: int) -> None:
    """Hien thi huong dan va so anh da chup len man hinh webcam."""
    cv2.putText(
        frame,
        f"Captured: {captured_count}/{max_images}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        "SPACE: capture | Q: quit",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


def collect_faces(student_id: str, full_name: str, max_images: int = DEFAULT_MAX_IMAGES) -> Path:
    """Mo webcam va chup anh khuon mat cho mot sinh vien.

    Nhan SPACE de chup anh, nhan Q de thoat. Ham tra ve thu muc da luu anh.
    """
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    if max_images <= 0:
        raise ValueError("max_images phai lon hon 0.")

    student_dir = get_student_image_dir(student_id, full_name)
    create_dir_if_not_exists(student_dir)

    cap = cv2.VideoCapture(0)

    # Kiem tra webcam truoc khi bat dau doc frame.
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc webcam. Hay kiem tra camera hoac quyen truy cap.")

    image_index = get_next_image_index(student_dir)
    captured_count = 0

    print("Nhan SPACE de chup anh.")
    print("Nhan Q de thoat.")
    print(f"So anh can chup: {max_images}")
    print(f"Thu muc luu anh: {student_dir}")

    try:
        while captured_count < max_images:
            # Doc tung frame tu webcam.
            ret, frame = cap.read()
            if not ret:
                print("Khong doc duoc frame tu webcam.")
                break

            # Ve thong tin len ban sao de anh luu ra khong bi dinh chu.
            display_frame = frame.copy()
            draw_capture_info(display_frame, captured_count, max_images)
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" "):
                # Luu frame hien tai theo dinh dang image_001.jpg, image_002.jpg, ...
                image_path = student_dir / f"image_{image_index:03d}.jpg"
                cv2.imwrite(str(image_path), frame)
                print(f"Da luu: {image_path}")

                image_index += 1
                captured_count += 1
    finally:
        # Luon giai phong webcam va dong cua so OpenCV khi ket thuc.
        cap.release()
        cv2.destroyAllWindows()

    if captured_count < max_images:
        print(f"Canh bao: moi chup {captured_count}/{max_images} anh.")
    else:
        print(f"Hoan tat. Da chup du {captured_count} anh.")

    return student_dir


def main() -> None:
    student_id, full_name = get_student_info()
    student_dir = collect_faces(student_id, full_name, max_images=DEFAULT_MAX_IMAGES)
    print(f"Thu muc luu anh: {student_dir}")


if __name__ == "__main__":
    main()
