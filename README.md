🚦 Traffic Sign Classification App

Nhận dạng biển báo giao thông + xử lý ảnh nâng cao (Python, TensorFlow, Tkinter)
Đây là ứng dụng Python cho phép nhận diện biển báo giao thông từ ảnh đầu vào.
Ứng dụng bao gồm:
Model CNN được huấn luyện từ bộ dữ liệu GTSRB (German Traffic Sign Recognition Benchmark – 43 lớp).
Ứng dụng GUI (Tkinter) cho phép:
Tải ảnh biển báo
Chỉnh sáng / tối / màu / tương phản
Tăng nét, giảm nhiễu
Tự động tăng cường chất lượng ảnh (Auto Enhance)
Nhận diện biển báo sau khi xử lý
Ứng dụng phù hợp cho học tập, trực quan hóa và thử nghiệm xử lý ảnh thời gian thực.

📂 Cấu trúc dự án
📁 project_root
│
├── traffic_sign.py # File huấn luyện model CNN
├── trafic_app.py # File ứng dụng GUI + xử lý ảnh + nhận diện
│
├── Checkpoint/
│ └── traffic_classifier.h5 # Model đã huấn luyện (tự sinh khi train)
│
├── Data/
│ ├── Train/ # Folder chứa 43 thư mục lớp (0-42)
│ ├── Test/ # Ảnh test
│ └── Test.csv # Metadata test
│
└── Plots/
├── accuracy.png # Biểu đồ độ chính xác
└── loss.png # Biểu đồ mất mát

🧠 1. Mô hình nhận diện biển báo (traffic_sign.py)

File traffic_sign.py thực hiện toàn bộ quá trình:

✔ Chuẩn hóa ảnh

Mở ảnh → RGB

Chuyển sang NumPy

Resize về kích thước 30x30

Chuẩn hóa [0,1] bằng /255.0

Đây là kích thước chuẩn cho model CNN

✔ Kiến trúc CNN

4 lớp Conv2D

MaxPooling giảm kích thước

Dropout chống overfitting

Fully Connected 256 neuron

Output 43 lớp (softmax)

✔ Huấn luyện

Sử dụng EarlyStopping và ModelCheckpoint

Lưu lại model tốt nhất: traffic_classifier.h5

✔ Đánh giá test

Load dataset từ Test.csv

Xử lý ảnh giống lúc train (resize + normalize)

Xuất ma trận nhầm lẫn và báo cáo phân loại

🖼 2. Ứng dụng GUI nhận diện biển báo (trafic_app.py)

Ứng dụng GUI sử dụng Tkinter, có hai phần quan trọng:

2.1. Xử lý ảnh (Image Enhancement)

Ứng dụng cho phép:

✔ Tuỳ chỉnh thủ công

Độ sáng (brightness)

Tương phản (contrast)

Màu sắc (hue shift)

Độ bão hòa (saturation)

Tăng nét (sharpen)

Giảm nhiễu (denoise – bilateral filter)

Anh tóm gọn quy trình:

Tính năng Mô tả
brightness/contrast Điều chỉnh pixel theo công thức new = pixel * c + b
hue Dịch chuyển màu trong không gian HSV
saturation Điều chỉnh độ rực màu
sharpen Unsharp Mask: sharp = img*α - blur\*β
noise reduction Sử dụng bilateral filter giúp giảm nhiễu nhưng giữ nét
✔ Tự động tăng cường (Auto Enhance)

Hàm này chạy chuỗi xử lý ảnh chất lượng cao:

CLAHE tăng tương phản cục bộ

Bilateral Filter khử nhiễu nhưng giữ biên

Gaussian Blur nhẹ để chuẩn bị sharpen

Sharpen (Unsharp Mask) để làm nổi biên cạnh

Kết quả: biển báo sắc nét – dễ nhận dạng hơn.

2.2. Nhận diện ảnh

Quy trình nhận diện:

Lấy ảnh sau xử lý (processed)

Chuyển thành NumPy array

Resize về 30x30

Chuẩn hóa /255.0

Thêm dimension batch (1, 30, 30, 3)

Cho vào model CNN đã train

Hiển thị:

Tên biển báo

Độ tin cậy %

Màu thông báo theo confidence

▶️ 3. Hướng dẫn chạy ứng dụng
3.1. Cài đặt thư viện
pip install tensorflow pillow numpy opencv-python matplotlib scikit-learn tkinter

(Tkinter có sẵn trong bản cài Python Windows/Mac)

3.2. Huấn luyện model (tùy chọn)

Nếu muốn train lại model:

python traffic_sign.py

Model sẽ được lưu vào:

Checkpoint/traffic_classifier.h5

3.3. Chạy ứng dụng GUI
python trafic_app.py

🛠 4. Các tính năng chính
Tính năng Mô tả
🖼 Tải ảnh Hỗ trợ JPG, PNG
🎛 Điều chỉnh thủ công Brightness, Contrast, Hue, Saturation
✨ Auto Enhance CLAHE + Bilateral + Sharpen
🔍 Nhận diện biển báo Model CNN dự đoán 43 lớp
💾 Lưu ảnh đã xử lý Xuất PNG/JPEG
⚖ So sánh ảnh Hiển thị mức độ thay đổi giữa ảnh gốc và ảnh đã xử lý
📊 5. Kết quả huấn luyện

Model đạt độ chính xác:

Training accuracy: ~98–99%

Validation accuracy: 95–97%

Test accuracy: 93–96%

(Thông số phụ thuộc epoch & seed)

📸 6. Một số ảnh mẫu minh họa

(Thêm vào nếu em có ảnh)

📘 7. Công nghệ sử dụng

Python 3.x

TensorFlow / Keras

OpenCV (xử lý ảnh)

PIL (xử lý & hiển thị ảnh)

Tkinter (Giao diện người dùng)

NumPy, Pandas, Matplotlib

📝 8. Ghi chú

Kích thước ảnh input cho model phải là 30×30 RGB

Nếu ảnh quá mờ/tối, dùng Auto Enhance để cải thiện nhận diện

Nên có GPU để train model nhanh hơn
