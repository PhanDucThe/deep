from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.attendance.student_manager import StudentManager


MENU_ITEMS = [
    "Trang chủ",
    "Quản lý sinh viên",
    "Thu thập dữ liệu khuôn mặt",
    "Tiền xử lý dữ liệu",
    "Huấn luyện mô hình",
    "Đánh giá mô hình",
    "Điểm danh realtime",
    "Xem báo cáo điểm danh",
]


def render_home_page() -> None:
    """Hiển thị trang giới thiệu tổng quan hệ thống."""
    st.header("Trang chủ")
    st.write(
        "Ứng dụng demo cho đồ án Deep Learning: xây dựng hệ thống điểm danh "
        "tự động bằng nhận diện khuôn mặt."
    )
    st.write(
        "Hệ thống gồm các bước chính: thu thập ảnh, tiền xử lý khuôn mặt, "
        "huấn luyện mô hình CNN, nhận diện realtime và ghi điểm danh."
    )


def render_student_management_page() -> None:
    """Hiển thị danh sách sinh viên và form thêm sinh viên mới."""
    st.header("Quản lý sinh viên")
    st.write("Quản lý thông tin sinh viên trong file `dataset/students.csv`.")

    try:
        student_manager = StudentManager()
    except ImportError as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("Thêm sinh viên mới")

    # st.form giúp gom dữ liệu nhập và chỉ xử lý khi người dùng bấm submit.
    with st.form("add_student_form", clear_on_submit=True):
        student_id = st.text_input("Mã sinh viên")
        full_name = st.text_input("Họ tên")
        class_name = st.text_input("Lớp")
        email = st.text_input("Email")
        phone = st.text_input("Số điện thoại")
        submitted = st.form_submit_button("Thêm sinh viên")

    if submitted:
        student_id = student_id.strip()
        full_name = full_name.strip()
        class_name = class_name.strip()
        email = email.strip()
        phone = phone.strip()

        # Kiểm tra dữ liệu bắt buộc trước khi ghi vào CSV.
        if not student_id:
            st.error("Mã sinh viên không được rỗng.")
        elif not full_name:
            st.error("Họ tên không được rỗng.")
        elif not class_name:
            st.error("Lớp không được rỗng.")
        elif student_manager.student_exists(student_id):
            st.error(f"Mã sinh viên `{student_id}` đã tồn tại.")
        else:
            try:
                is_added = student_manager.add_student(
                    student_id=student_id,
                    full_name=full_name,
                    class_name=class_name,
                    email=email,
                    phone=phone,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                if is_added:
                    st.success(f"Đã thêm sinh viên `{student_id}` thành công.")
                else:
                    st.error(f"Mã sinh viên `{student_id}` đã tồn tại.")

    st.subheader("Danh sách sinh viên")
    students_df = student_manager.get_all_students()

    if students_df.empty:
        st.info("Chưa có sinh viên nào trong `dataset/students.csv`.")
    else:
        st.dataframe(students_df, use_container_width=True)


def render_collect_data_page() -> None:
    """Hiển thị form thu thập ảnh khuôn mặt bằng webcam."""
    st.header("Thu thập dữ liệu khuôn mặt")
    st.write(
        "Nhập thông tin sinh viên, sau đó bấm nút để mở webcam và chụp ảnh "
        "lưu vào `dataset/raw/{student_id}_{full_name}/`."
    )

    st.info("Khi cửa sổ webcam mở: nhấn SPACE để chụp ảnh, nhấn Q để thoát webcam.")

    with st.form("collect_faces_form"):
        student_id = st.text_input("Mã sinh viên")
        full_name = st.text_input("Họ tên")
        max_images = st.number_input(
            "Số lượng ảnh cần chụp",
            min_value=1,
            max_value=500,
            value=50,
            step=1,
        )
        submitted = st.form_submit_button("Bắt đầu thu thập ảnh")

    if submitted:
        student_id = student_id.strip()
        full_name = full_name.strip()

        if not student_id:
            st.error("Mã sinh viên không được rỗng.")
            return

        if not full_name:
            st.error("Họ tên không được rỗng.")
            return

        try:
            from src.data.collect_faces import collect_faces

            with st.spinner("Đang mở webcam để thu thập ảnh..."):
                output_dir = collect_faces(student_id, full_name, max_images=int(max_images))
        except ImportError as exc:
            st.error(str(exc))
        except (RuntimeError, ValueError) as exc:
            st.error(f"Lỗi thu thập ảnh: {exc}")
        else:
            st.success("Hoàn thành thu thập ảnh.")
            st.write("Thư mục lưu ảnh:")
            st.code(str(output_dir), language="text")


def render_preprocess_page() -> None:
    """Hiển thị chức năng tiền xử lý dữ liệu ảnh khuôn mặt."""
    st.header("Tiền xử lý dữ liệu")
    st.write("Chức năng này chuẩn bị dữ liệu ảnh trước khi huấn luyện mô hình.")

    st.markdown(
        """
        Quy trình xử lý:
        - Đọc ảnh từ `dataset/raw/`
        - Phát hiện khuôn mặt
        - Cắt khuôn mặt
        - Resize về `160x160`
        - Lưu ảnh đã xử lý sang `dataset/processed/`
        """
    )

    if st.button("Bắt đầu tiền xử lý"):
        try:
            from src.data.preprocess_faces import preprocess_all_faces

            with st.spinner("Đang tiền xử lý dữ liệu khuôn mặt..."):
                stats = preprocess_all_faces()
        except ImportError as exc:
            st.error(f"Lỗi import thư viện: {exc}")
        except Exception as exc:
            st.error(f"Lỗi tiền xử lý dữ liệu: {exc}")
        else:
            st.success("Tiền xử lý dữ liệu hoàn tất.")

            # Hiển thị thống kê kết quả sau khi xử lý.
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Tổng số ảnh", stats.total_images)
            col2.metric("Thành công", stats.success_images)
            col3.metric("Ảnh lỗi", stats.error_images)
            col4.metric("Không phát hiện mặt", stats.no_face_images)


def render_train_model_page() -> None:
    """Hiển thị chức năng huấn luyện mô hình CNN hoặc MobileNetV2."""
    from config.settings import (
        BATCH_SIZE,
        EPOCHS,
        IMAGE_SIZE,
        LABEL_ENCODER_PATH,
        PROCESSED_DATASET_DIR,
    )
    from src.model.train_model import TRAINING_HISTORY_PLOT_PATH

    st.header("Huấn luyện mô hình")
    st.write(
        "Chức năng này load ảnh đã xử lý từ `dataset/processed/`, chọn CNN tự xây "
        "hoặc MobileNetV2 Transfer Learning và lưu model vào thư mục `models/`."
    )

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    student_dirs = []
    total_images = 0

    if PROCESSED_DATASET_DIR.exists():
        student_dirs = sorted(path for path in PROCESSED_DATASET_DIR.iterdir() if path.is_dir())
        for student_dir in student_dirs:
            total_images += sum(
                1
                for image_path in student_dir.iterdir()
                if image_path.is_file() and image_path.suffix.lower() in image_extensions
            )

    class_count = len(student_dirs)

    st.subheader("Thông tin cấu hình train")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("IMAGE_SIZE", f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    col2.metric("BATCH_SIZE", BATCH_SIZE)
    col3.metric("EPOCHS", EPOCHS)
    col4.metric("Số lượng ảnh", total_images)
    col5.metric("Số class", class_count)

    with st.form("train_model_form"):
        model_type = st.selectbox("Loại model", ["mobilenet", "cnn"], index=0)
        use_augmentation = st.checkbox("Sử dụng Data Augmentation", value=True)
        epochs = st.number_input("Số epochs", min_value=1, max_value=500, value=int(EPOCHS), step=1)
        batch_size = st.number_input("Batch size", min_value=1, max_value=256, value=int(BATCH_SIZE), step=1)
        submitted = st.form_submit_button("Bắt đầu huấn luyện")

    if submitted:
        if class_count == 0 or total_images == 0:
            st.error("dataset/processed/ chưa có dữ liệu. Hãy tiền xử lý dữ liệu trước khi train.")
            return

        if class_count < 2:
            st.error("Cần ít nhất 2 sinh viên/class để huấn luyện mô hình phân loại.")
            return

        try:
            from src.model.train_model import train_face_model

            with st.spinner("Đang huấn luyện mô hình, vui lòng chờ..."):
                result = train_face_model(
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    model_type=model_type,
                    use_augmentation=use_augmentation,
                )
        except (FileNotFoundError, ImportError, ValueError) as exc:
            st.error(f"Lỗi huấn luyện mô hình: {exc}")
        except Exception as exc:
            st.error(f"Lỗi không xác định khi huấn luyện: {exc}")
        else:
            st.success("Huấn luyện mô hình hoàn tất.")
            st.write(f"Model đã sử dụng: `{result['model_type']}`")
            st.write(f"Data Augmentation: `{'Có' if result['use_augmentation'] else 'Không'}`")

            st.write("Đường dẫn model đã lưu:")
            st.code(str(result["model_path"]), language="text")

            st.write("Đường dẫn label encoder:")
            st.code(str(result.get("label_encoder_path", LABEL_ENCODER_PATH)), language="text")

            st.write("Đường dẫn biểu đồ training history:")
            st.code(str(result.get("training_plot_path", TRAINING_HISTORY_PLOT_PATH)), language="text")

            training_plot_path = result.get("training_plot_path", TRAINING_HISTORY_PLOT_PATH)
            if training_plot_path.exists():
                st.image(str(training_plot_path), caption="Training History", use_container_width=True)


def render_evaluate_model_page() -> None:
    """Hiển thị chức năng đánh giá mô hình đã huấn luyện."""
    from src.model.evaluate_model import CLASSIFICATION_REPORT_PATH, CONFUSION_MATRIX_PATH

    st.header("Đánh giá mô hình")
    st.write(
        "Chức năng này load model đã huấn luyện, load label encoder, tạo lại tập "
        "validation từ `dataset/processed/`, sau đó tính accuracy, precision, recall, "
        "f1-score, classification report và confusion matrix."
    )

    if st.button("Bắt đầu đánh giá mô hình"):
        try:
            from src.model.evaluate_model import evaluate_face_model

            with st.spinner("Đang đánh giá mô hình..."):
                result = evaluate_face_model()
        except FileNotFoundError as exc:
            st.error(f"Thiếu file cần thiết: {exc}")
        except ImportError as exc:
            st.error(f"Lỗi import thư viện: {exc}")
        except ValueError as exc:
            st.error(f"Lỗi dữ liệu đánh giá: {exc}")
        except Exception as exc:
            st.error(f"Lỗi không xác định khi đánh giá: {exc}")
        else:
            st.success("Đánh giá mô hình hoàn tất.")

            # Hiển thị các chỉ số đánh giá chính.
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{result['accuracy']:.4f}")
            col2.metric("Precision", f"{result['precision']:.4f}")
            col3.metric("Recall", f"{result['recall']:.4f}")
            col4.metric("F1-score", f"{result['f1_score']:.4f}")

    if CLASSIFICATION_REPORT_PATH.exists():
        st.subheader("Classification Report")
        report_text = CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8")
        st.text(report_text)
    else:
        st.info("Chưa có `classification_report.txt`. Hãy bấm đánh giá mô hình để tạo report.")

    if CONFUSION_MATRIX_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion Matrix", use_container_width=True)
    else:
        st.info("Chưa có `confusion_matrix.png`. Hãy bấm đánh giá mô hình để tạo ảnh.")


def render_realtime_attendance_page() -> None:
    """Hiển thị chức năng điểm danh realtime bằng webcam."""
    from config.settings import DATASET_DIR, FACE_MODEL_PATH, LABEL_ENCODER_PATH

    students_csv_path = DATASET_DIR / "students.csv"

    st.header("Điểm danh realtime")
    st.write("Chức năng này mở webcam, nhận diện sinh viên và tự động ghi điểm danh.")

    st.markdown(
        """
        Hướng dẫn sử dụng:
        - Hệ thống sẽ mở webcam trong một cửa sổ OpenCV riêng
        - Khi nhận diện đúng sinh viên, hệ thống tự động ghi điểm danh
        - Nhấn `Q` trên cửa sổ webcam để thoát
        """
    )

    st.subheader("Kiểm tra điều kiện trước khi chạy")
    model_exists = FACE_MODEL_PATH.exists()
    label_encoder_exists = LABEL_ENCODER_PATH.exists()
    students_csv_exists = students_csv_path.exists()

    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "OK" if model_exists else "Thiếu")
    col2.metric("Label encoder", "OK" if label_encoder_exists else "Thiếu")
    col3.metric("students.csv", "OK" if students_csv_exists else "Thiếu")

    if st.button("Bắt đầu điểm danh realtime"):
        # Kiểm tra các file bắt buộc trước khi mở webcam.
        missing_files = []
        if not model_exists:
            missing_files.append(str(FACE_MODEL_PATH))
        if not label_encoder_exists:
            missing_files.append(str(LABEL_ENCODER_PATH))
        if not students_csv_exists:
            missing_files.append(str(students_csv_path))

        if missing_files:
            st.error("Thiếu file cần thiết, chưa thể điểm danh realtime:")
            for missing_file in missing_files:
                st.code(missing_file, language="text")
            return

        try:
            from src.attendance.attendance_manager import AttendanceManager
            from src.attendance.realtime_attendance import run_realtime_attendance

            with st.spinner("Đang chạy điểm danh realtime. Nhấn Q trên cửa sổ webcam để thoát..."):
                run_realtime_attendance()

            attendance_file = AttendanceManager().get_today_attendance_file()
        except FileNotFoundError as exc:
            st.error(f"Thiếu file cần thiết: {exc}")
        except ImportError as exc:
            st.error(f"Lỗi import thư viện: {exc}")
        except RuntimeError as exc:
            st.error(f"Lỗi webcam: {exc}")
        except ValueError as exc:
            st.error(f"Lỗi dữ liệu: {exc}")
        except Exception as exc:
            st.error(f"Lỗi không xác định khi điểm danh realtime: {exc}")
        else:
            st.success("Đã thoát webcam điểm danh realtime.")
            st.write("File điểm danh hôm nay:")
            st.code(str(attendance_file), language="text")


def render_reports_page() -> None:
    """Hiển thị báo cáo điểm danh theo ngày."""
    from datetime import date

    from config.settings import REPORTS_DIR

    try:
        import pandas as pd
    except ImportError:
        st.error("Không import được pandas. Hãy chạy: pip install -r requirements.txt")
        return

    st.header("Xem báo cáo điểm danh")
    st.write("Chọn ngày để xem file điểm danh trong `outputs/reports/`.")

    selected_date = st.date_input("Chọn ngày", value=date.today())
    attendance_file = REPORTS_DIR / f"attendance_{selected_date.strftime('%Y_%m_%d')}.csv"

    st.write("File báo cáo:")
    st.code(str(attendance_file), language="text")

    if not attendance_file.exists():
        st.warning("Chưa có dữ liệu điểm danh cho ngày này")
        return

    attendance_df = pd.read_csv(attendance_file, dtype=str).fillna("")

    if attendance_df.empty:
        st.warning("File điểm danh tồn tại nhưng chưa có bản ghi nào.")
        return

    date_str = selected_date.strftime("%Y_%m_%d")
    if st.button("Xuất báo cáo Excel"):
        try:
            from src.attendance.export_report import export_attendance_to_excel

            excel_path = export_attendance_to_excel(date_str)
        except FileNotFoundError as exc:
            st.error(f"Không tìm thấy file CSV: {exc}")
        except ImportError as exc:
            st.error(f"Lỗi import thư viện: {exc}")
        except ValueError as exc:
            st.error(f"Lỗi dữ liệu: {exc}")
        except Exception as exc:
            st.error(f"Lỗi không xác định khi xuất Excel: {exc}")
        else:
            st.success("Đã xuất báo cáo Excel.")
            st.write("File Excel đã xuất:")
            st.code(str(excel_path), language="text")

            with open(excel_path, "rb") as excel_file:
                st.download_button(
                    label="Tải file Excel",
                    data=excel_file,
                    file_name=excel_path.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

    # Chuẩn hóa các cột cần dùng để tránh lỗi nếu file CSV thiếu cột.
    required_columns = ["student_id", "full_name", "class_name", "date", "time", "status", "confidence"]
    for column in required_columns:
        if column not in attendance_df.columns:
            attendance_df[column] = ""

    st.subheader("Thống kê điểm danh")
    total_checked_in = attendance_df["student_id"].nunique()
    present_count = (attendance_df["status"].str.upper() == "PRESENT").sum()
    valid_times = attendance_df["time"][attendance_df["time"].astype(str).str.len() > 0]
    earliest_time = valid_times.min() if not valid_times.empty else "N/A"
    latest_time = valid_times.max() if not valid_times.empty else "N/A"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng đã điểm danh", total_checked_in)
    col2.metric("Số lượng PRESENT", int(present_count))
    col3.metric("Sớm nhất", earliest_time)
    col4.metric("Muộn nhất", latest_time)

    st.subheader("Bộ lọc báo cáo")
    search_keyword = st.text_input("Tìm kiếm theo student_id, full_name hoặc class_name").strip().lower()

    class_options = sorted(
        class_name for class_name in attendance_df["class_name"].unique().tolist() if class_name
    )
    selected_class = st.selectbox("Lọc theo lớp", ["Tất cả"] + class_options)

    filtered_df = attendance_df.copy()

    # Tìm kiếm trên 3 cột chính của sinh viên.
    if search_keyword:
        search_mask = (
            filtered_df["student_id"].str.lower().str.contains(search_keyword, na=False)
            | filtered_df["full_name"].str.lower().str.contains(search_keyword, na=False)
            | filtered_df["class_name"].str.lower().str.contains(search_keyword, na=False)
        )
        filtered_df = filtered_df[search_mask]

    # Lọc theo lớp nếu người dùng chọn một lớp cụ thể.
    if selected_class != "Tất cả":
        filtered_df = filtered_df[filtered_df["class_name"] == selected_class]

    st.subheader("Bảng điểm danh")
    if filtered_df.empty:
        st.info("Không có bản ghi phù hợp với bộ lọc hiện tại.")
    else:
        st.dataframe(filtered_df, use_container_width=True)


def render_page(selected_page: str) -> None:
    """Điều hướng nội dung theo menu được chọn ở sidebar."""
    if selected_page == "Trang chủ":
        render_home_page()
    elif selected_page == "Quản lý sinh viên":
        render_student_management_page()
    elif selected_page == "Thu thập dữ liệu khuôn mặt":
        render_collect_data_page()
    elif selected_page == "Tiền xử lý dữ liệu":
        render_preprocess_page()
    elif selected_page == "Huấn luyện mô hình":
        render_train_model_page()
    elif selected_page == "Đánh giá mô hình":
        render_evaluate_model_page()
    elif selected_page == "Điểm danh realtime":
        render_realtime_attendance_page()
    elif selected_page == "Xem báo cáo điểm danh":
        render_reports_page()


def main() -> None:
    st.set_page_config(
        page_title="Hệ thống điểm danh tự động",
        layout="wide",
    )

    st.title("Hệ thống điểm danh tự động bằng nhận diện khuôn mặt")

    # Sidebar là nơi chọn các chức năng chính của hệ thống.
    with st.sidebar:
        st.subheader("Menu chức năng")
        selected_page = st.radio("Chọn chức năng", MENU_ITEMS)

    render_page(selected_page)


if __name__ == "__main__":
    main()
