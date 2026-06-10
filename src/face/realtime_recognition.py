from __future__ import annotations

from config.settings import CONFIDENCE_THRESHOLD
from src.face.face_recognizer import FaceRecognizer

try:
    import cv2
except ImportError:
    cv2 = None


WINDOW_NAME = "Realtime Face Recognition"


def draw_prediction(
    frame,
    face_box: tuple[int, int, int, int],
    predicted_label: str,
    confidence_score: float,
) -> None:
    """Ve khung khuon mat va thong tin du doan len frame webcam."""
    x, y, width, height = face_box
    x2 = x + width
    y2 = y + height

    # Doi mau khung de de phan biet UNKNOWN voi sinh vien da nhan dien.
    color = (0, 255, 0) if predicted_label != "UNKNOWN" else (0, 0, 255)
    text = f"{predicted_label} ({confidence_score:.2f})"

    cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
    cv2.putText(
        frame,
        text,
        (x, max(y - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def recognize_frame(frame, recognizer: FaceRecognizer) -> None:
    """Phat hien va nhan dien tat ca khuon mat trong mot frame."""
    face_boxes = recognizer.face_detector.detect_faces(frame)

    for face_box in face_boxes:
        face_image = recognizer.face_detector.crop_face(frame, face_box)
        if face_image is None:
            continue

        predicted_label, confidence_score = recognizer.predict_face(face_image)

        # Dam bao neu confidence thap hon nguong thi hien thi UNKNOWN.
        if confidence_score < CONFIDENCE_THRESHOLD:
            predicted_label = "UNKNOWN"

        draw_prediction(frame, face_box, predicted_label, confidence_score)


def run_realtime_recognition() -> None:
    """Mo webcam va nhan dien khuon mat realtime."""
    if cv2 is None:
        raise ImportError("Khong import duoc OpenCV. Hay chay: pip install -r requirements.txt")

    recognizer = FaceRecognizer()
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

            recognize_frame(frame, recognizer)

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
        run_realtime_recognition()
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Loi nhan dien realtime: {exc}")
        print("Hay kiem tra webcam, model, label encoder va cac thu vien can thiet.")


if __name__ == "__main__":
    main()
