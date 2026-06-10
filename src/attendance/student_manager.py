from __future__ import annotations

from pathlib import Path

from config.settings import DATASET_DIR
from src.utils.path_utils import create_dir_if_not_exists

try:
    import pandas as pd
except ImportError:
    pd = None


STUDENT_COLUMNS = ["student_id", "full_name", "class_name", "email", "phone"]
STUDENTS_CSV_PATH = DATASET_DIR / "students.csv"


class StudentManager:
    """Quan ly thong tin sinh vien bang file CSV."""

    def __init__(self, csv_path: str | Path = STUDENTS_CSV_PATH) -> None:
        if pd is None:
            raise ImportError("Khong import duoc pandas. Hay chay: pip install -r requirements.txt")

        self.csv_path = Path(csv_path)
        self._ensure_students_file()

    def _ensure_students_file(self) -> None:
        """Tu dong tao students.csv neu file chua ton tai."""
        create_dir_if_not_exists(self.csv_path.parent)

        if not self.csv_path.exists():
            empty_df = pd.DataFrame(columns=STUDENT_COLUMNS)
            empty_df.to_csv(self.csv_path, index=False, encoding="utf-8")

    def _read_students(self) -> pd.DataFrame:
        """Doc danh sach sinh vien tu CSV."""
        self._ensure_students_file()
        return pd.read_csv(self.csv_path, dtype=str).fillna("")

    def _write_students(self, students_df: pd.DataFrame) -> None:
        """Ghi danh sach sinh vien xuong CSV."""
        students_df = students_df.reindex(columns=STUDENT_COLUMNS, fill_value="")
        students_df.to_csv(self.csv_path, index=False, encoding="utf-8")

    @staticmethod
    def extract_student_id_from_label(label: str) -> str:
        """Tach student_id tu label dang SV001_NguyenVanA."""
        return str(label).split("_", 1)[0].strip()

    def student_exists(self, student_id: str) -> bool:
        """Kiem tra student_id da ton tai hay chua."""
        students_df = self._read_students()
        student_id = str(student_id).strip()
        return bool((students_df["student_id"] == student_id).any())

    def add_student(
        self,
        student_id: str,
        full_name: str,
        class_name: str,
        email: str = "",
        phone: str = "",
    ) -> bool:
        """Them sinh vien moi, khong ghi trung student_id."""
        student_id = str(student_id).strip()
        full_name = str(full_name).strip()
        class_name = str(class_name).strip()
        email = str(email).strip()
        phone = str(phone).strip()

        if not student_id or not full_name or not class_name:
            raise ValueError("student_id, full_name va class_name khong duoc de trong.")

        if self.student_exists(student_id):
            print(f"Sinh vien da ton tai, khong them trung: {student_id}")
            return False

        students_df = self._read_students()
        new_student = pd.DataFrame(
            [
                {
                    "student_id": student_id,
                    "full_name": full_name,
                    "class_name": class_name,
                    "email": email,
                    "phone": phone,
                }
            ]
        )

        students_df = pd.concat([students_df, new_student], ignore_index=True)
        self._write_students(students_df)
        print(f"Da them sinh vien: {student_id} - {full_name}")
        return True

    def get_student_by_id(self, student_id: str) -> dict | None:
        """Lay thong tin sinh vien theo student_id."""
        students_df = self._read_students()
        student_id = str(student_id).strip()
        matched_students = students_df[students_df["student_id"] == student_id]

        if matched_students.empty:
            print(f"Khong tim thay sinh vien: {student_id}")
            return None

        return matched_students.iloc[0].to_dict()

    def get_student_by_label(self, label: str) -> dict | None:
        """Lay thong tin sinh vien tu label dataset dang SV001_NguyenVanA."""
        student_id = self.extract_student_id_from_label(label)
        return self.get_student_by_id(student_id)

    def get_all_students(self) -> pd.DataFrame:
        """Lay toan bo danh sach sinh vien."""
        return self._read_students()


def main() -> None:
    try:
        manager = StudentManager()
    except ImportError as exc:
        print(f"Loi quan ly sinh vien: {exc}")
        return

    # Test them sinh vien mau. Neu da ton tai thi se khong them trung.
    manager.add_student(
        student_id="SV001",
        full_name="Nguyen Van A",
        class_name="DL01",
        email="sv001@example.com",
        phone="0900000001",
    )

    print("\nThong tin sinh vien theo ID:")
    print(manager.get_student_by_id("SV001"))

    print("\nThong tin sinh vien theo label:")
    print(manager.get_student_by_label("SV001_NguyenVanA"))

    print("\nDanh sach tat ca sinh vien:")
    print(manager.get_all_students())


if __name__ == "__main__":
    main()
