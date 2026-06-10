# Hệ Thống Điểm Danh Tự Động Bằng Nhận Diện Khuôn Mặt

## 1. Giới Thiệu Dự Án

**Tên đề tài:** Xây dựng hệ thống điểm danh tự động bằng cách nhận diện khuôn mặt.

**Mục tiêu:**

- Thu thập dữ liệu ảnh khuôn mặt của sinh viên.
- Tiền xử lý ảnh: phát hiện khuôn mặt, cắt khuôn mặt, resize ảnh.
- Huấn luyện mô hình Deep Learning bằng TensorFlow/Keras để phân loại sinh viên.
- Nhận diện khuôn mặt realtime bằng webcam.
- Tự động ghi điểm danh ra file CSV theo ngày.
- Xuất báo cáo điểm danh ra file Excel.
- Cung cấp giao diện demo bằng Streamlit.

**Công nghệ sử dụng:**

- Python 3.10.10
- TensorFlow/Keras
- OpenCV
- Haar Cascade/MTCNN cho phát hiện khuôn mặt
- NumPy, Pandas
- scikit-learn
- Matplotlib
- OpenPyXL
- Streamlit
- VS Code

## 2. Cấu Trúc Thư Mục Dự Án

```text
.
|-- app/
|   `-- streamlit_app.py
|-- config/
|   `-- settings.py
|-- dataset/
|   |-- raw/
|   |-- processed/
|   `-- students.csv
|-- models/
|-- outputs/
|   |-- logs/
|   `-- reports/
|-- src/
|   |-- attendance/
|   |-- data/
|   |-- face/
|   |-- model/
|   `-- utils/
|-- main_setup.py
|-- requirements.txt
`-- README.md
```

Giải thích nhanh:

- `dataset/raw/`: lưu ảnh gốc chụp từ webcam, chưa xử lý.
- `dataset/processed/`: lưu ảnh khuôn mặt đã được cắt, resize và chuẩn hóa.
- `models/`: lưu model đã train và label encoder.
- `src/data/`: chứa code thu thập ảnh, tiền xử lý ảnh, load dataset.
- `src/face/`: chứa code phát hiện khuôn mặt, nhận diện ảnh, nhận diện realtime.
- `src/model/`: chứa code xây dựng CNN, train model, đánh giá model.
- `src/attendance/`: chứa code quản lý sinh viên, ghi điểm danh, xuất báo cáo.
- `app/`: chứa giao diện demo Streamlit.
- `outputs/reports/`: chứa báo cáo train, đánh giá, điểm danh CSV/Excel.
- `config/`: chứa cấu hình chung như đường dẫn, kích thước ảnh, batch size, epochs.

## 3. Cài Đặt Môi Trường

Dự án dùng **Python 3.10.10**. Nên cài đúng phiên bản này để tránh lỗi tương thích TensorFlow.

Tạo virtual environment trên Windows:

```bash
python -m venv venv
```

Kích hoạt môi trường ảo:

```bash
venv\Scripts\activate
```

Nâng cấp pip:

```bash
python -m pip install --upgrade pip
```

Cài thư viện:

```bash
pip install -r requirements.txt
```

Kiểm tra môi trường:

```bash
python src\utils\check_environment.py
```

## 4. Quy Trình Chạy Bằng Command Line

Khởi tạo các thư mục cần thiết:

```bash
python main_setup.py
```

Thu thập ảnh khuôn mặt từ webcam:

```bash
python -m src.data.collect_faces
```

Trong cửa sổ webcam:

- Nhấn `SPACE` để chụp ảnh.
- Nhấn `Q` để thoát.

Tiền xử lý ảnh:

```bash
python -m src.data.preprocess_faces
```

Train model:

```bash
python -m src.model.train_model
```

Đánh giá model:

```bash
python -m src.model.evaluate_model
```

Nhận diện realtime, chỉ hiển thị kết quả nhận diện, chưa ghi điểm danh:

```bash
python -m src.face.realtime_recognition
```

Điểm danh realtime bằng webcam:

```bash
python -m src.attendance.realtime_attendance
```

Trong cửa sổ webcam:

- Hệ thống sẽ tự động nhận diện sinh viên.
- Nếu sinh viên hợp lệ và chưa điểm danh trong ngày, hệ thống sẽ ghi vào CSV.
- Nhấn `Q` để thoát.

## 5. Quy Trình Chạy Bằng Giao Diện Streamlit

Chạy giao diện:

```bash
streamlit run app/streamlit_app.py
```

Các menu trong giao diện:

- **Trang chủ**: giới thiệu tổng quan hệ thống.
- **Quản lý sinh viên**: thêm sinh viên mới và xem danh sách trong `dataset/students.csv`.
- **Thu thập dữ liệu khuôn mặt**: nhập mã sinh viên, họ tên, số ảnh cần chụp và mở webcam để thu thập ảnh.
- **Tiền xử lý dữ liệu**: đọc ảnh từ `dataset/raw/`, phát hiện khuôn mặt, cắt và lưu sang `dataset/processed/`.
- **Huấn luyện mô hình**: hiển thị cấu hình train, số ảnh, số class và chạy train model.
- **Đánh giá mô hình**: chạy đánh giá model, hiển thị accuracy, precision, recall, f1-score, report và confusion matrix.
- **Điểm danh realtime**: mở webcam, nhận diện sinh viên và tự động ghi điểm danh.
- **Xem báo cáo điểm danh**: chọn ngày, xem file điểm danh CSV, tìm kiếm, lọc theo lớp và xuất Excel.

## 6. Quy Ước Dữ Liệu

Mỗi sinh viên nên có tối thiểu **50 ảnh** để model học tốt hơn.

Thư mục ảnh raw có dạng:

```text
dataset/raw/SV001_NguyenVanA/
```

Ví dụ:

```text
dataset/raw/SV001_NguyenVanA/image_001.jpg
dataset/raw/SV001_NguyenVanA/image_002.jpg
```

Sau tiền xử lý, ảnh được lưu tại:

```text
dataset/processed/SV001_NguyenVanA/
```

File thông tin sinh viên:

```text
dataset/students.csv
```

Các cột trong `students.csv`:

```csv
student_id,full_name,class_name,email,phone
```

Ví dụ:

```csv
SV001,Nguyen Van A,DL01,sv001@example.com,0900000001
```

Label trong dataset có dạng:

```text
SV001_NguyenVanA
```

Khi điểm danh, hệ thống tách `student_id = SV001` để tra cứu thông tin trong `students.csv`.

## 7. Kết Quả Đầu Ra

Model đã train:

```text
models/face_recognition_model.h5
```

Label encoder:

```text
models/label_encoder.pkl
```

Biểu đồ quá trình train:

```text
outputs/reports/training_history.png
```

Classification report:

```text
outputs/reports/classification_report.txt
```

Confusion matrix:

```text
outputs/reports/confusion_matrix.png
```

File điểm danh CSV theo ngày:

```text
outputs/reports/attendance_YYYY_MM_DD.csv
```

Ví dụ:

```text
outputs/reports/attendance_2026_06_02.csv
```

File điểm danh Excel:

```text
outputs/reports/attendance_YYYY_MM_DD.xlsx
```

## 8. Lỗi Thường Gặp

**Không mở được webcam**

Nguyên nhân có thể là webcam đang bị ứng dụng khác sử dụng hoặc chưa cấp quyền camera.

Cách xử lý:

```bash
python -m src.data.collect_faces
```

Nếu vẫn lỗi, hãy đóng Zoom/Teams/Camera app rồi chạy lại.

**TensorFlow không import được**

Nguyên nhân thường là sai phiên bản Python hoặc chưa cài requirements.

Cách xử lý:

```bash
python --version
pip install -r requirements.txt
```

Đảm bảo Python là `3.10.10`.

**Chưa có dữ liệu train**

Nếu `dataset/processed/` rỗng, model không thể train.

Cách xử lý:

```bash
python -m src.data.collect_faces
python -m src.data.preprocess_faces
```

**Chưa train model**

Nếu chưa có file model, các chức năng nhận diện hoặc điểm danh realtime sẽ lỗi.

Cách xử lý:

```bash
python -m src.model.train_model
```

**Không nhận diện được khuôn mặt**

Nguyên nhân có thể là ánh sáng yếu, mặt bị che, ảnh quá mờ hoặc góc mặt quá nghiêng.

Cách xử lý:

- Chụp thêm ảnh rõ hơn.
- Đảm bảo mặt nhìn thẳng camera.
- Tăng số lượng ảnh cho mỗi sinh viên.
- Chạy lại tiền xử lý và train model.

```bash
python -m src.data.preprocess_faces
python -m src.model.train_model
```
