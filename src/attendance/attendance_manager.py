from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from config.settings import REPORTS_DIR
from src.attendance.student_manager import StudentManager
from src.utils.path_utils import create_dir_if_not_exists

try:
    import pandas as pd
except ImportError:
    pd = None


ATTENDANCE_COLUMNS = [
    "student_id",
    "full_name",
    "class_name",
    "date",
    "time",
    "status",
    "confidence",
]


class AttendanceManager:
    """Quan ly ghi diem danh sinh vien ra file CSV theo ngay."""

    def __init__(self, reports_dir: str | Path = REPORTS_DIR) -> None:
        if pd is None:
            raise ImportError("Khong import duoc pandas. Hay chay: pip install -r requirements.txt")

        self.reports_dir = Path(reports_dir)
        self.student_manager = StudentManager()
        create_dir_if_not_exists(self.reports_dir)

    def get_today_attendance_file(self) -> Path:
        """Tra ve duong dan file diem danh cua ngay hom nay."""
        today = date.today().strftime("%Y_%m_%d")
        return self.reports_dir / f"attendance_{today}.csv"

    def _ensure_today_attendance_file(self) -> Path:
        """Tu dong tao file diem danh hom nay neu chua ton tai."""
        attendance_file = self.get_today_attendance_file()

        if not attendance_file.exists():
            empty_df = pd.DataFrame(columns=ATTENDANCE_COLUMNS)
            empty_df.to_csv(attendance_file, index=False, encoding="utf-8")

        return attendance_file

    def load_today_attendance(self) -> pd.DataFrame:
        """Doc file diem danh hom nay, neu chua co thi tao file moi."""
        attendance_file = self._ensure_today_attendance_file()
        return pd.read_csv(attendance_file, dtype=str).fillna("")

    def has_checked_in_today(self, student_id: str) -> bool:
        """Kiem tra sinh vien da duoc diem danh trong ngay hay chua."""
        attendance_df = self.load_today_attendance()
        student_id = str(student_id).strip()

        if attendance_df.empty:
            return False

        return bool((attendance_df["student_id"] == student_id).any())

    def mark_attendance(self, student_label: str, confidence: float) -> bool:
        """Ghi diem danh cho sinh vien neu trong ngay chua diem danh."""
        student_id = self.student_manager.extract_student_id_from_label(student_label)
        if not student_id:
            raise ValueError("student_label khong hop le.")

        if self.has_checked_in_today(student_id):
            print(f"Sinh vien da diem danh hom nay, khong ghi trung: {student_id}")
            return False

        student_info = self.student_manager.get_student_by_id(student_id)
        if student_info is None:
            full_name = "UNKNOWN"
            class_name = "UNKNOWN"
        else:
            full_name = student_info.get("full_name", "UNKNOWN") or "UNKNOWN"
            class_name = student_info.get("class_name", "UNKNOWN") or "UNKNOWN"

        now = datetime.now()
        new_record = {
            "student_id": student_id,
            "full_name": full_name,
            "class_name": class_name,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "status": "PRESENT",
            "confidence": f"{float(confidence):.4f}",
        }

        attendance_df = self.load_today_attendance()
        attendance_df = pd.concat([attendance_df, pd.DataFrame([new_record])], ignore_index=True)
        attendance_df = attendance_df.reindex(columns=ATTENDANCE_COLUMNS, fill_value="")
        attendance_df.to_csv(self.get_today_attendance_file(), index=False, encoding="utf-8")

        print(f"Da ghi diem danh: {student_id} - {full_name}")
        return True


def main() -> None:
    try:
        manager = AttendanceManager()
        manager.mark_attendance("SV001_NguyenVanA", confidence=0.92)

        print("\nFile diem danh hom nay:")
        print(manager.get_today_attendance_file())

        print("\nNoi dung diem danh hom nay:")
        print(manager.load_today_attendance())
    except (ImportError, ValueError) as exc:
        print(f"Loi diem danh: {exc}")


if __name__ == "__main__":
    main()
