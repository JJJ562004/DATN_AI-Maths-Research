# Nghiên cứu các mô hình toán học sử dụng trong AI

Đồ án tốt nghiệp: tự cài đặt từ đầu các thành phần toán học của học máy bằng **NumPy**, xây dựng mạng nơ-ron nhiều lớp (MLP) trên thư viện đó, rồi đối chiếu kết quả với **scikit-learn** và **PyTorch**. Ứng dụng web **Streamlit** giúp huấn luyện, quan sát từng giai đoạn tính toán và so sánh.

- Ứng dụng trực tuyến: https://trucquantoanai.streamlit.app
- Mã nguồn: https://github.com/jjj562004/datn_ai-maths-research

> Tác giả: Nguyễn Ngọc Tuấn - 22115053122146 · Giảng viên hướng dẫn: PGS. TS. Võ Trung Hùng · Trường: Đại học Sư phạm Kỹ thuật Đà Nẵng

## Tính năng

| Trang | Nội dung |
|---|---|
| Trang chủ | Giới thiệu và điều hướng |
| MNIST · Huấn luyện | Phân loại chữ số viết tay, 6 giai đoạn: dữ liệu, xử lí, tinh chỉnh tốc độ học, huấn luyện, đánh giá, triển khai |
| MNIST · Dự đoán ảnh | Tải ảnh chữ số lên, xem dự đoán và từng bước tính (tiền xử lí, chuẩn hoá, qua các lớp, softmax) |
| Thời tiết · Huấn luyện | Hồi quy nhiều đầu ra (nhiệt độ, lượng mưa, gió) theo ngày trong năm, cũng gồm 6 giai đoạn |
| Thời tiết · Dự đoán | Chọn ngày trên lịch, xem dự đoán kèm khoảng ước lượng (ở đây là 95%) và so với khí hậu trung bình |
| Thực nghiệm so sánh | Thư viện tự viết so với scikit-learn và PyTorch: độ hội tụ, độ chính xác, tốc độ, độ nhạy tốc độ học, xuất đồ thị và CSV |
| Kiểm tra thư viện | Đối chiếu từng hàm tự viết với NumPy, SciPy, scikit-learn, PyTorch về kết quả và tốc độ |

## Thư viện tự viết (`src/script_from_scratch/`)

| Module | Nội dung |
|---|---|
| `calculus_modules/calculus.py` | Hàm kích hoạt (sigmoid, ReLU, tanh, softmax) và đạo hàm, hàm mất mát (MSE...), gradient số học |
| `calculus_modules/optimizers.py` | Gradient Descent, SGD, SGD có quán tính (momentum) |
| `linear_algebra_modules/linear_algebra.py` | Chuyển vị, nhân ma trận, định thức, nghịch đảo, hạng, hệ phương trình chuẩn, SVD, PCA |
| `probability_modules/probability.py` | Trung bình, phương sai, hiệp phương sai, chuẩn hoá z-score, Gaussian Naive Bayes |
| `statistic_modules/statistic.py` | Thống kê mô tả, phân phối Gaussian, ước lượng MLE và MAP, chia K-Fold |

Mạng nơ-ron (`src/core/mo_hinh_mnist.py`) được xây trên các module này, gồm lớp `LopDense`, mô hình `MoHinhTuanTu`, lan truyền xuôi và lan truyền ngược viết tay.

> Pandas, scikit-learn và PyTorch chỉ dùng để xử lí và hiển thị dữ liệu, hoặc làm đối chứng so sánh.

## Cấu trúc thư mục

```
.
├── run.py                       # chạy ứng dụng ở máy cá nhân
├── requirements.txt
├── models/                      # model mặc định cho trang Dự đoán (.pkl)
├── du_lieu/                     # dữ liệu tải về (MNIST, Open-Meteo), tự tạo khi chạy
└── src/
    ├── application/             # giao diện Streamlit (app.py là file chính)
    ├── core/                    # dữ liệu, mô hình, chỉ số, thực nghiệm, xử lí ảnh
    ├── script_from_scratch/     # thư viện toán học tự viết bằng NumPy
    └── assets/                  # CSS, JS, hình ảnh
```

## Cài đặt và chạy ở máy

Cần Python 3.11 trở lên.

```bash
git clone https://github.com/jjj562004/datn_ai-maths-research.git
cd datn_ai-maths-research

python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

Có thể chạy trực tiếp bằng `streamlit run src/application/app.py` từ thư mục gốc. Ứng dụng mở ở `http://localhost:8501`.

## Lưu và dùng mô hình

- **Lưu:** khi huấn luyện xong với ô "Tự tải mô hình về máy" bật, trình duyệt tải về file `mo_hinh_mnist.pkl` hoặc `mo_hinh_thoi_tiet.pkl`. Tab "6 · Triển khai" có nút tải lại nếu trình duyệt chặn.
- **Dùng mô hình mặc định:** chép file vào thư mục `models/` với tên `mo_hinh_mnist_da_luu.pkl` hoặc `mo_hinh_thoi_tiet.pkl`. Trang Dự đoán sẽ tự đọc.
- **Dùng mô hình khác:** ở đầu trang Dự đoán, mở mục "Dùng file mô hình khác (tùy chọn)" và tải file `.pkl` lên. Chỉ nạp file do chính ứng dụng tạo ra.
- Thứ tự ưu tiên: file tải lên, rồi mô hình vừa huấn luyện, rồi mô hình mặc định.
- File `.pkl` phụ thuộc phiên bản NumPy và pandas, nên giữ đúng phiên bản trong `requirements.txt`.

## Triển khai trên Streamlit Community Cloud

1. Đẩy mã nguồn lên GitHub (kèm thư mục `models/` chứa file `.pkl`).
2. Vào https://share.streamlit.io, chọn **Create app**.
3. Chọn repository và nhánh, đặt **Main file path** là `src/application/app.py` (không dùng `run.py`).
4. Trong **Advanced settings**, chọn Python 3.12 hoặc mới hơn rồi Deploy.

Ghi chú:
- App không có người dùng trong 12 giờ sẽ chuyển sang chế độ ngủ. Mở lại link và bấm "Yes, get this app back up!" để đánh thức, không cần deploy lại.
- Hệ thống file của host chỉ tạm thời, nên model người dùng huấn luyện trong phiên không được giữ lại nếu chưa tải về.
- Tập MNIST đầy đủ cần tải từ mạng và tốn tài nguyên; với bản trực tuyến nên dùng bộ Digits 8x8.

## Công nghệ

Python · NumPy · pandas · Streamlit · scikit-learn · PyTorch · SciPy · Matplotlib · Pillow

## Nguồn dữ liệu

- **MNIST** (qua `sklearn.datasets.fetch_openml`) và **Digits 8x8** (có sẵn trong scikit-learn).
- **Thời tiết:** [Open-Meteo Historical Weather API](https://open-meteo.com/), hoặc file CSV do người dùng tải lên.
