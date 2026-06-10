from __future__ import annotations

from pathlib import Path

from config.settings import REPORTS_DIR
from src.utils.path_utils import create_dir_if_not_exists

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from openpyxl.styles import Font
except ImportError:
    Font = None


def get_attendance_csv_path(date_str: str) -> Path:
    """Tao duong dan file CSV diem danh theo ngay YYYY_MM_DD."""
    return REPORTS_DIR / f"attendance_{date_str}.csv"


def get_attendance_excel_path(date_str: str) -> Path:
    """Tao duong dan file Excel diem danh theo ngay YYYY_MM_DD."""
    return REPORTS_DIR / f"attendance_{date_str}.xlsx"


def adjust_column_widths(worksheet) -> None:
    """Tu dong dieu chinh do rong cot theo noi dung dai nhat."""
    for column_cells in worksheet.columns:
        max_length = 0
        column_letter = column_cells[0].column_letter

        for cell in column_cells:
            cell_value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(cell_value))

        worksheet.column_dimensions[column_letter].width = max_length + 2


def export_attendance_to_excel(date_str: str) -> Path:
    """Xuat bao cao diem danh tu CSV sang Excel."""
    if pd is None:
        raise ImportError("Khong import duoc pandas. Hay chay: pip install -r requirements.txt")

    if Font is None:
        raise ImportError("Khong import duoc openpyxl. Hay chay: pip install -r requirements.txt")

    csv_path = get_attendance_csv_path(date_str)
    excel_path = get_attendance_excel_path(date_str)

    if not csv_path.exists():
        raise FileNotFoundError(f"Khong tim thay file CSV diem danh: {csv_path}")

    attendance_df = pd.read_csv(csv_path, dtype=str).fillna("")
    if attendance_df.empty:
        raise ValueError("Du lieu diem danh rong, khong the xuat Excel.")

    create_dir_if_not_exists(excel_path.parent)

    total_checked_in = attendance_df["student_id"].nunique() if "student_id" in attendance_df.columns else len(attendance_df)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        attendance_df.to_excel(writer, sheet_name="Attendance", index=False, startrow=0)

        workbook = writer.book
        worksheet = writer.sheets["Attendance"]

        # In dam dong header de file Excel de doc hon.
        for cell in worksheet[1]:
            cell.font = Font(bold=True)

        # Them dong thong ke tong so sinh vien da diem danh.
        summary_row = len(attendance_df) + 3
        worksheet.cell(row=summary_row, column=1, value="Tong so sinh vien da diem danh")
        worksheet.cell(row=summary_row, column=2, value=int(total_checked_in))
        worksheet.cell(row=summary_row, column=1).font = Font(bold=True)
        worksheet.cell(row=summary_row, column=2).font = Font(bold=True)

        adjust_column_widths(worksheet)
        workbook.save(excel_path)

    return excel_path


def main() -> None:
    date_str = input("Nhap ngay can xuat bao cao (YYYY_MM_DD): ").strip()
    try:
        excel_path = export_attendance_to_excel(date_str)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Loi xuat bao cao Excel: {exc}")
    else:
        print(f"Da xuat bao cao Excel: {excel_path}")


if __name__ == "__main__":
    main()
