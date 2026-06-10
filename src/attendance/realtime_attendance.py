from __future__ import annotations

from config.settings import CONFIDENCE_THRESHOLD
from src.attendance.attendance_manager import AttendanceManager
from src.face.face_recognizer import FaceRecognizer

try:
    import cv2
except ImportError:
    cv2 = None


WINDOW_NAME = "Realtime Attendance"


def draw_attendance_info(
    frame,
    face_box: tuple[int, int, int, int],
    label: str,
    confidence: float,
    status: str,
) -> None:
    """Ve khung khuon mat, label, confidence va trang thai diem danh len frame."""
    x, y, width, height = face_box
    x2 = x + width
    y2 = y + height

    if status == "CHECKED IN":
        color = (0, 255, 0)
    elif status == "ALREADY CHECKED":
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    cv2.rectangle(frame, (x, y), (x2, y2), color, 2)

    first_line = f"{label} ({confidence:.2f})"
    second_line = status

    # Hien thi thong tin ngay phia tren khung mat neu con du khoang trong.
    text_y = max(y - 35, 25)
    cv2.putText(frame, first_line, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, second_line, (x, text_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def process_frame(
    frame,
    recognizer: FaceRecognizer,
    attendance_manager: AttendanceManager,
) -> None:
    """Nhan dien va tu dong diem danh tat ca khuon mat trong mot frame."""
    face_boxes = recognizer.face_detector.detect_faces(frame)

    for face_box in face_boxes:
        face_image = recognizer.face_detector.crop_face(frame, face_box)
        if face_image is None:
            continue

        label, confidence = recognizer.predict_face(face_image)
        status = "UNKNOWN"

        # Chi diem danh khi model tu tin, label hop le va sinh vien chua check-in.
        if label != "UNKNOWN" and confidence >= CONFIDENCE_THRESHOLD:
            student_id = attendance_manager.student_manager.extract_student_id_from_label(label)

            if attendance_manager.has_checked_in_today(student_id):
                status = "ALREADY CHECKED"
            else:
                is_checked_in = attendance_manager.mark_attendance(label, confidence)
                status = "CHECKED IN" if is_checked_in else "ALREADY CHECKED"

        draw_attendance_info(frame, face_box, label, confidence, status)


def run_realtime_attendance() -> None:
    """Mo webcam, nhan dien sinh vien va ghi diem danh realtime."""
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    recognizer = FaceRecognizer()
    attendance_manager = AttendanceManager()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc webcam. Hay kiem tra camera hoac quyen truy cap.")

    print("Nhan Q de thoat.")

    try:
        while True:
            # Doc frame lien tuc tu webcam.
            ret, frame = cap.read()
            if not ret:
                print("Khong doc duoc frame tu webcam.")
                break

            process_frame(frame, recognizer, attendance_manager)

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        # Luon giai phong webcam va dong cua so OpenCV khi ket thuc.
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    try:
        run_realtime_attendance()
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Loi diem danh realtime: {exc}")
        print("Hay kiem tra webcam, model, label encoder, students.csv va cac thu vien can thiet.")


if __name__ == "__main__":
    main()
