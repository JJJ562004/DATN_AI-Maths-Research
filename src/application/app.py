import gc
import time

import streamlit as st
import numpy as np
import pandas as pd
import torch

from scipy.special import softmax as scipy_softmax
from scipy.stats import norm as scipy_norm, multivariate_normal as scipy_mvn

from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA

import src.script_from_scratch.calculus_modules.calculus as my_calc
import src.script_from_scratch.calculus_modules.optimizers as my_opt
import src.script_from_scratch.linear_algebra_modules.linear_algebra as my_la
import src.script_from_scratch.probability_modules.probability as my_prob
import src.script_from_scratch.statistic_modules.statistic as my_stat

from src.application.giao_dien_thuc_nghiem import hien_thi_thuc_nghiem_mnist, hien_thi_thuc_nghiem_thoi_tiet
from src.application.giao_dien_chung import ap_dung_giao_dien, chan_trang, gioi_thieu, hero, hero_trang_chu,hien_thi_viec_nen_sidebar, so_lieu, the_dieu_huong, thanh_dau,thu_ket_qua_viec_nen, tieu_de_muc
from src.application.giao_dien_mo_hinh_mnist import hien_thi_huan_luyen_mnist, hien_thi_du_doan_mnist
from src.application.giao_dien_mo_hinh_thoi_tiet import hien_thi_huan_luyen_thoi_tiet, hien_thi_du_doan_thoi_tiet

TRANG = {}

BANG_TONG_HOP = [] #tổng hợp đo thời gian khi chạy tab kiểm tra thư viện

ANH_THU_MUC = "src/image/"

# Cấu hình streamlit
st.set_page_config(page_title="Toán học trong AI", page_icon=f"{ANH_THU_MUC}web_icon.png", layout="wide", initial_sidebar_state="expanded")
ap_dung_giao_dien()

# Hàm tiện ích: đo thời gian + hiển thị so sánh
def do_thoi_gian(ham, so_dot=15, thoi_gian_moi_dot=0.005):
    """
    Đo tốc độ theo cách của `timeit`:
    - Khởi động (warm-up) 1 lần, đồng thời lấy kết quả để so sánh.
    - Tự chọn số lần gọi `n` trong mỗi đợt sao cho 1 đợt kéo dài >= `thoi_gian_moi_dot` giây
      (hàm chỉ tốn vài micro giây thì một lần gọi quá ngắn, nhiễu của hệ điều hành lấn át).
    - Chạy `so_dot` đợt, lấy đợt NHANH NHẤT (best-of) chia cho n: nhiễu từ hệ điều hành,
      GC, CPU khác chỉ làm chậm thêm, không bao giờ làm nhanh hơn, nên giá trị nhỏ nhất ổn định nhất.
    Trả về (kết quả, thời gian mỗi lần gọi tính bằng micro giây).
    """
    ket_qua = ham()

    gc_cu = gc.isenabled()
    gc.disable()
    try:
        n = 1
        while True:
            t0 = time.perf_counter()
            for _ in range(n):
                ham()
            if time.perf_counter() - t0 >= thoi_gian_moi_dot or n >= 1_000_000:
                break
            n *= 2

        cac_dot = []
        for _ in range(so_dot):
            t0 = time.perf_counter_ns()
            for _ in range(n):
                ham()
            cac_dot.append((time.perf_counter_ns() - t0) / n)
    finally:
        if gc_cu:
            gc.enable()
    return ket_qua, float(min(cac_dot)) / 1e3


def _thanh_bang(x):
    """Đưa kết quả (số vô hướng, vector, ma trận) về dạng 2D để hiển thị dataframe."""
    x = np.asarray(x)
    if x.ndim == 0:
        return x.reshape(1, 1)
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x


def _dinh_dang_thoi_gian(micro_giay):
    if micro_giay >= 1000:
        return f"{micro_giay / 1000:.3f} ms"
    return f"{micro_giay:.2f} µs"


def so_sanh(ten, ham_tu_viet, ham_chuan, so_khop=None, so_lan=100,
            ten_chuan="Thư viện nền tảng", tab=None):
    """
    Chạy cả hai hàm, đo tốc độ, hiển thị kết quả, độ khớp và tốc độ.
    - ham_tu_viet / ham_chuan: hàm không tham số, trả về kết quả cần so sánh.
    - so_khop: hàm (a, b) -> bool. Mặc định dùng np.allclose.
               Truyền False để chỉ hiển thị mà không đánh giá độ khớp.
    """
    if so_khop is None:
        so_khop = lambda a, b: np.allclose(a, b)

    # Streamlit chạy lại toàn bộ script mỗi khi bạn tương tác với widget (vd: bộ lọc ở tab 6),
    # nên thời gian đo được lưu lại theo session để không bị đo lại và thay đổi liên tục.
    kho = st.session_state.setdefault("kho_thoi_gian", {})
    khoa = f"{tab}|{ten}"
    so_dot = min(so_lan, 15)
    if khoa in kho:
        kq_tu_viet, kq_chuan = ham_tu_viet(), ham_chuan()
        t_tu_viet, t_chuan = kho[khoa]
    else:
        kq_tu_viet, t_tu_viet = do_thoi_gian(ham_tu_viet, so_dot)
        kq_chuan, t_chuan = do_thoi_gian(ham_chuan, so_dot)
        kho[khoa] = (t_tu_viet, t_chuan)
    khop = None if so_khop is False else bool(so_khop(kq_tu_viet, kq_chuan))

    st.subheader(ten)
    col1, col2 = st.columns(2)
    with col1:
        st.write("Hàm tự viết:")
        st.dataframe(_thanh_bang(kq_tu_viet))
    with col2:
        st.write(f"{ten_chuan}:")
        st.dataframe(_thanh_bang(kq_chuan))

    #Độ khớp
    if khop is None:
        st.info(f"[{ten}] không đánh giá độ khớp (chỉ hiển thị).")
    elif khop:
        st.success(f"[{ten}] kết quả khớp: {khop}")
    else:
        st.error(f"[{ten}] kết quả khớp: {khop}")

    # --- Tốc độ ---
    ty_le = t_tu_viet / t_chuan if t_chuan > 0 else float("inf")
    m1, m2, m3 = st.columns(3)
    m1.metric("Thời gian hàm tự viết", _dinh_dang_thoi_gian(t_tu_viet))
    m2.metric(f"Thời gian {ten_chuan.lower()}", _dinh_dang_thoi_gian(t_chuan))
    if ty_le >= 1:
        m3.metric("Tự viết so với chuẩn", f"{ty_le:.2f}x", "chậm hơn", delta_color="inverse")
    else:
        m3.metric("Tự viết so với chuẩn", f"{1 / ty_le:.2f}x", "nhanh hơn", delta_color="normal")
    st.caption("Thời gian mỗi lần gọi, lấy đợt nhanh nhất (best-of) trong nhiều đợt đo, đã tắt GC khi đo.")
    st.divider()

    BANG_TONG_HOP.append({
        "Module": tab or "",
        "Hàm": ten,
        "Khớp": "—" if khop is None else ("✅" if khop else "❌"),
        "Tự viết (µs)": round(t_tu_viet, 2),
        "Chuẩn (µs)": round(t_chuan, 2),
        "Tự viết / Chuẩn (x)": round(ty_le, 2),
    })
    return kq_tu_viet, kq_chuan, khop



# ----------------------------------------------------------------------------- các trang
def trang_chu():
    mnist, tt = TRANG.get(trang_mnist_huan_luyen), TRANG.get(trang_thoi_tiet_huan_luyen)
    tn, kt = TRANG.get(trang_thuc_nghiem_mnist), TRANG.get(muc_a)
    thanh_dau("Toán học trong AI", [("MNIST", mnist), ("Thời tiết", tt), ("Thực nghiệm", tn), ("Kiểm tra", kt)])
    hero_trang_chu("Đề tài nghiên cứu", "Các mô hình toán học trong AI",
                   "Tự cài đặt từ đầu và đối chiếu với thư viện chuẩn.",
                   mnist, "Bắt đầu huấn luyện", tn, "Xem thực nghiệm")
    so_lieu([(5, "module tự viết"), (2, "bài toán"), (6, "giai đoạn mỗi mô hình"), (3, "thư viện đối chiếu")])
    gioi_thieu("Giới thiệu về đề tài", [
        ("Mục tiêu", "Hiểu toán học đằng sau các mô hình AI."),
        ("Cách làm", "Tự viết thư viện bằng NumPy, xây mạng nơ-ron trên đó."),
        ("Kiểm chứng", "So sánh với scikit-learn và PyTorch."),
    ])
    tieu_de_muc("Chức năng")
    the_dieu_huong([
        ("Phân loại ảnh MNIST", "Nhận dạng chữ số viết tay.", mnist),
        ("Hồi quy thời tiết", "Dự đoán thời tiết theo ngày.", tt),
        ("Thực nghiệm so sánh", "Tự viết so với thư viện chuẩn.", tn),
        ("Kiểm tra thư viện", "Đối chiếu từng hàm tự viết.", kt),
    ])
    chan_trang("Toán học trong AI", "Đề tài: Nghiên cứu các mô hình toán học sử dụng trong AI.",
               [("Phân loại MNIST", mnist), ("Hồi quy thời tiết", tt), ("Thực nghiệm", tn), ("Kiểm tra thư viện", kt)],
               ["Python, NumPy", "scikit-learn, SciPy", "PyTorch", "Streamlit"],
               "© 2026 · Sinh viên: [Họ tên] · GVHD: [Tên giảng viên]")


def muc_a():
    hero("Kiểm tra thư viện tự viết",
         "Mỗi tab kiểm tra một file trong script_from_scratch: kết quả so với thư viện chuẩn, độ khớp và tốc độ.",
         ["Giải tích", "Tối ưu", "Đại số tuyến tính", "Xác suất", "Thống kê"])
    BANG_TONG_HOP.clear()
    with st.sidebar:
        st.header("Đo tốc độ")
        if st.button("Đo lại tốc độ"):
            st.session_state.pop("kho_thoi_gian", None)
            st.rerun()
        st.caption("Tốc độ được lưu lại trong phiên để không đổi khi bạn thao tác với bộ lọc. "
                   "Bấm nút trên để đo lại.")
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1. Giải Tích (Calculus)",
        "2. Hàm Tối Ưu (Optimizers)",
        "3. Đại Số Tuyến Tính (Linear Algebra)",
        "4. Xác Suất (Probability)",
        "5. Thống Kê (Statistic)",
        "6. Tổng hợp tốc độ",
    ])
    np.random.seed(0)
    torch.manual_seed(0)

    # Tab 1: Giải tích
    with tab1:
        st.header("Kiểm tra các hàm kích hoạt và hàm mất mát (Loss Function)")
        T = "Giải tích"

        x_np = np.random.rand(2, 3).astype(np.float32)
        x_torch = torch.tensor(x_np, requires_grad=True)

        st.write("Dữ liệu đầu vào từ thư viện numpy, X: ")
        st.dataframe(x_np)
        st.divider()

        # 1. Sigmoid
        so_sanh("Sigmoid",
                lambda: my_calc.sigmoid(x_np),
                lambda: torch.sigmoid(x_torch).detach().numpy(),
                ten_chuan="PyTorch", tab=T)

        # 2. ReLU
        so_sanh("ReLU",
                lambda: my_calc.relu(x_np),
                lambda: torch.relu(x_torch).detach().numpy(),
                ten_chuan="PyTorch", tab=T)

        # 3. Tanh
        so_sanh("Tanh",
                lambda: my_calc.tanh(x_np),
                lambda: torch.tanh(x_torch).detach().numpy(),
                ten_chuan="PyTorch", tab=T)

        # 4. Softmax
        so_sanh("Softmax",
                lambda: my_calc.softmax(x_np),
                lambda: scipy_softmax(x_np, axis=-1),
                ten_chuan="SciPy", tab=T)

        # 5. MSE Gradient (đối chiếu với gradient số học)
        y_pred = np.random.rand(2, 2).astype(np.float64)
        y_true = np.random.rand(2, 2).astype(np.float64)
        f_loss = lambda yp: my_calc.MSELoss.chay_xuoi(yp, y_true)
        so_sanh("MSE Gradient",
                lambda: my_calc.MSELoss.chay_nguoc(y_pred=y_pred, y_true=y_true),
                lambda: my_calc.tinh_gradient_theo_so_hoc(f_loss, y_pred),
                ten_chuan="Gradient số học", so_lan=30, tab=T)

    # Tab 2: Hàm tối ưu
    with tab2:
        st.header("Kiểm tra các hàm thuật toán tối ưu")
        T = "Tối ưu"
        lr = 0.01
        w_bandau = {"W": np.random.rand(2, 2).astype(np.float32)}
        grads = {"W": np.random.rand(2, 2).astype(np.float32)}

        col_w, col_g = st.columns(2)
        with col_w:
            st.write("Trọng số ban đầu W: ")
            st.dataframe(w_bandau["W"])
        with col_g:
            st.write("Gradients:")
            st.dataframe(grads["W"])
        st.divider()

        # 1. Gradient Descent / SGD (mỗi lần chạy dùng bản sao mới để kết quả không bị cộng dồn)
        def sgd_tu_viet():
            w = {"W": w_bandau["W"].copy()}
            my_opt.SGD(tocdohoc=lr).cap_nhat(w, grads)
            return w["W"]

        def sgd_torch():
            w = torch.tensor(w_bandau["W"].copy(), requires_grad=True)
            opt = torch.optim.SGD([w], lr=lr)
            w.grad = torch.tensor(grads["W"])
            opt.step()
            return w.detach().numpy()

        so_sanh("SGD/Gradient Descent", sgd_tu_viet, sgd_torch, ten_chuan="PyTorch", tab=T)

        # 2. SGD có quán tính động lực (Momentum), 2 bước cập nhật
        lucquantinh = 0.9

        def sgd_mom_tu_viet():
            w = {"W": w_bandau["W"].copy()}
            opt = my_opt.SGDMomentum(tocdohoc=lr, lucquantinh=lucquantinh)
            for _ in range(2):
                opt.cap_nhat(w, grads)
            return w["W"]

        def sgd_mom_torch():
            w = torch.tensor(w_bandau["W"].copy(), requires_grad=True)
            opt = torch.optim.SGD([w], lr=lr, momentum=lucquantinh)
            for _ in range(2):
                w.grad = torch.tensor(grads["W"])
                opt.step()
            return w.detach().numpy()

        so_sanh("SGD quán tính động lực", sgd_mom_tu_viet, sgd_mom_torch,
                ten_chuan="PyTorch", tab=T)

    # Tab 3: Đại số tuyến tính
    with tab3:
        st.header("Kiểm tra các hàm Đại Số Tuyến Tính")
        T = "Đại số tuyến tính"
        A = np.random.rand(4, 3).astype(np.float64)
        B = np.random.rand(4, 3).astype(np.float64)
        X = np.random.rand(3, 3).astype(np.float64)
        y = np.random.rand(3).astype(np.float64)

        st.write("Ma trận A:")
        st.dataframe(A)
        st.write("Ma trận B:")
        st.dataframe(B)
        st.divider()

        # 1. Chuyển vị
        so_sanh("Chuyển vị ma trận",
                lambda: my_la.DaiSoTuyenTinh.chuyen_vi_ma_tran(A),
                lambda: A.T,
                ten_chuan="NumPy", tab=T)

        # 2. Nhân hai ma trận
        so_sanh("Nhân hai ma trận",
                lambda: my_la.DaiSoTuyenTinh.nhan_hai_ma_tran(A, X),
                lambda: A @ X,
                ten_chuan="NumPy", tab=T)

        # 3. Hạng ma trận
        so_sanh("Hạng ma trận",
                lambda: my_la.DaiSoTuyenTinh.hang_ma_tran(A),
                lambda: np.linalg.matrix_rank(A),
                so_khop=lambda a, b: a == b,
                ten_chuan="NumPy", tab=T)

        # 4. Định thức
        M = np.array([[4.0, 1.0], [2.0, 3.0]])
        so_sanh("Định thức ma trận",
                lambda: my_la.DaiSoTuyenTinh.dinh_thuc_ma_tran(M),
                lambda: np.linalg.det(M),
                ten_chuan="NumPy", tab=T)

        # 5. Nghịch đảo
        so_sanh("Ma trận nghịch đảo",
                lambda: my_la.DaiSoTuyenTinh.nghich_dao_ma_tran(M),
                lambda: np.linalg.inv(M),
                ten_chuan="NumPy", tab=T)

        # 6. Giải hệ phương trình chuẩn (hồi quy tuyến tính)
        X_design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
        y_vec = np.array([1.0, 3.0, 5.0], dtype=np.float64)
        so_sanh("Giải hệ phương trình chuẩn",
                lambda: np.asarray(my_la.DaiSoTuyenTinh.giai_he_phuong_trinh_chuan(X_design, y_vec)).reshape(-1, 1),
                lambda: np.linalg.lstsq(X_design, y_vec, rcond=None)[0].reshape(-1, 1),
                ten_chuan="NumPy lstsq", tab=T)

        # 7. Giảm chiều PCA bằng SVD
        k = 2
        st.subheader(f"Giảm chiều PCA bằng phân tích SVD với k={k}")
        A_giam_chieu, vector_rieng_chon = my_la.DaiSoTuyenTinh.giam_chieu_pca_voi_svd(A, k)
        col1, col2 = st.columns(2)
        with col1:
            st.write("Ma trận giảm chiều A_giam_chieu:")
            st.dataframe(A_giam_chieu)
        with col2:
            st.write("Các vector riêng chọn lọc (principal components):")
            st.dataframe(vector_rieng_chon)
        so_sanh("PCA (SVD) – so sánh |A_giam_chieu|",
                lambda: np.abs(my_la.DaiSoTuyenTinh.giam_chieu_pca_voi_svd(A, k)[0]),
                lambda: np.abs(PCA(n_components=k).fit_transform(A)),
                ten_chuan="scikit-learn PCA", so_lan=30, tab=T)

    # Tab 4: Xác suất
    with tab4:
        st.header("Kiểm tra các hàm xác suất và mô hình phân phối Gaussian Naive Bayes")
        T = "Xác suất"
        st.subheader("1. Kiểm tra các hàm xác suất")
        np.random.seed(42)

        X_xs = np.random.rand(5, 3).astype(np.float64)
        st.write("Ma trận dữ liệu đầu vào X (5 mẫu, 3 đặc trưng):")
        st.dataframe(X_xs)
        st.divider()

        so_sanh("Trung bình mẫu",
                lambda: my_prob.XacSuat.mean(X_xs, axis=0).reshape(1, -1),
                lambda: np.mean(X_xs, axis=0).reshape(1, -1),
                ten_chuan="NumPy", tab=T)

        so_sanh("Phương sai mẫu",
                lambda: my_prob.XacSuat.phuong_sai_mau(X_xs, axis=0, ddof=1).reshape(1, -1),
                lambda: np.var(X_xs, axis=0, ddof=1).reshape(1, -1),
                ten_chuan="NumPy", tab=T)

        so_sanh("Ma trận hiệp phương sai",
                lambda: my_prob.XacSuat.ma_tran_hiep_phuong_sai(X_xs),
                lambda: np.cov(X_xs, rowvar=False),
                ten_chuan="NumPy", tab=T)

        so_sanh("Chuẩn hóa z-score",
                lambda: my_prob.XacSuat.chuan_hoa_z_score(X_xs, eps=0),
                lambda: StandardScaler().fit_transform(X_xs),
                ten_chuan="scikit-learn", tab=T)

        st.subheader("2. Kiểm tra mô hình phân phối Gaussian Naive Bayes")
        X_gnb, y_gnb = make_classification(n_samples=200, n_features=5, n_classes=3,
                                           n_informative=3, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X_gnb, y_gnb, test_size=0.2, random_state=42)

        # Huấn luyện một lần để lấy độ chính xác
        gnb_custom = my_prob.PhanPhoiGaussNaiveBayes(eps=1e-9)
        gnb_custom.huan_luyen(X_train, y_train)
        y_pred_custom = gnb_custom.du_doan(X_test)
        acc_custom = gnb_custom.danh_gia_diem(X_test, y_test)

        gnb_sklearn = GaussianNB(var_smoothing=1e-9)
        gnb_sklearn.fit(X_train, y_train)
        y_pred_sklearn = gnb_sklearn.predict(X_test)
        acc_sklearn = np.mean(y_pred_sklearn == y_test)

        ty_le_khop = np.mean(y_pred_custom == y_pred_sklearn) * 100

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Độ chính xác mô hình tự viết", f"{acc_custom:.4f}")
        with col2:
            st.metric("Độ chính xác mô hình scikit-learn", f"{acc_sklearn:.4f}")
        with col3:
            st.metric("Tỷ lệ dự đoán khớp giữa hai mô hình", f"{ty_le_khop:.2f}%")

        # Đo tốc độ cho toàn bộ quá trình huấn luyện , dự đoán
        def gnb_tu_viet():
            m = my_prob.PhanPhoiGaussNaiveBayes(eps=1e-9)
            m.huan_luyen(X_train, y_train)
            return m.du_doan(X_test).reshape(-1, 1)

        def gnb_chuan():
            m = GaussianNB(var_smoothing=1e-9)
            m.fit(X_train, y_train)
            return m.predict(X_test).reshape(-1, 1)

        so_sanh("So sánh mảng dự đoán trên tập kiểm tra (Y_pred) – huấn luyện + dự đoán",
                gnb_tu_viet, gnb_chuan,
                so_khop=lambda a, b: np.array_equal(a, b),
                so_lan=20, ten_chuan="scikit-learn", tab=T)

    # Tab 5: Thống kê (statistic.py)
    with tab5:
        st.header("Kiểm tra các hàm Thống Kê Mô Tả, Phân Phối Gaussian và Ước Lượng Tham Số")
        T = "Thống kê"
        TK = my_stat.ThongKeMoTa
        PP = my_stat.PhanPhoiGaussian
        UL = my_stat.UocLuongThamSoAI

        rng = np.random.default_rng(42)
        # Dữ liệu có tương quan giữa các đặc trưng để ma trận hiệp phương sai không suy biến
        X_tk = rng.normal(size=(200, 3)) @ np.array([[1.0, 0.5, 0.2],
                                                      [0.0, 1.0, 0.4],
                                                      [0.0, 0.0, 1.0]]) + np.array([1.0, -2.0, 3.0])
        x_tk, y_tk = X_tk[:, 0], X_tk[:, 1]

        st.write("Ma trận dữ liệu đầu vào X_tk (hiển thị 5 mẫu đầu trong 200 mẫu, 3 đặc trưng):")
        st.dataframe(X_tk[:5])
        st.divider()

        # ---- 1. Thống kê mô tả ----
        st.subheader("1. Thống kê mô tả (ThongKeMoTa)")

        so_sanh("Trung bình",
                lambda: TK.trung_binh(X_tk, truc=0),
                lambda: np.mean(X_tk, axis=0),
                ten_chuan="NumPy", tab=T)

        so_sanh("Phương sai (Bessel, ddof=1)",
                lambda: TK.phuong_sai(X_tk, hieu_chinh_bessel=True, truc=0),
                lambda: np.var(X_tk, axis=0, ddof=1),
                ten_chuan="NumPy", tab=T)

        so_sanh("Phương sai (không Bessel, ddof=0)",
                lambda: TK.phuong_sai(X_tk, hieu_chinh_bessel=False, truc=0),
                lambda: np.var(X_tk, axis=0, ddof=0),
                ten_chuan="NumPy", tab=T)

        so_sanh("Độ lệch chuẩn (Bessel, ddof=1)",
                lambda: TK.do_lech_chuan(X_tk, hieu_chinh_bessel=True, truc=0),
                lambda: np.std(X_tk, axis=0, ddof=1),
                ten_chuan="NumPy", tab=T)

        so_sanh("Hiệp phương sai của hai biến",
                lambda: TK.hiep_phuong_sai(x_tk, y_tk),
                lambda: np.cov(x_tk, y_tk)[0, 1],
                ten_chuan="NumPy", tab=T)

        so_sanh("Ma trận hiệp phương sai",
                lambda: TK.ma_tran_hiep_phuong_sai(X_tk),
                lambda: np.cov(X_tk, rowvar=False),
                ten_chuan="NumPy", tab=T)

        # StandardScaler dùng ddof=0 nên truyền hieu_chinh_bessel=False để so sánh công bằng
        so_sanh("Chuẩn hóa z-score (ddof=0)",
                lambda: TK.chuan_hoa_z_score(X_tk, hieu_chinh_bessel=False)[0],
                lambda: StandardScaler().fit_transform(X_tk),
                ten_chuan="scikit-learn", tab=T)

        # ---- 2. Phân phối Gaussian ----
        st.subheader("2. Phân phối Gaussian (PhanPhoiGaussian)")

        diem_1d = np.linspace(-3, 3, 7)
        so_sanh("Mật độ Gaussian 1 chiều",
                lambda: PP.mat_do_1d(diem_1d, 0.5, 1.5),
                lambda: scipy_norm.pdf(diem_1d, loc=0.5, scale=1.5),
                ten_chuan="SciPy norm.pdf", tab=T)

        mu_da_bien = np.mean(X_tk, axis=0)
        sigma_da_bien = np.cov(X_tk, rowvar=False)
        diem_da_bien = X_tk[:10]
        so_sanh("Mật độ Gaussian đa biến",
                lambda: PP.mat_do_da_bien(diem_da_bien, mu_da_bien, sigma_da_bien),
                lambda: scipy_mvn(mean=mu_da_bien, cov=sigma_da_bien).pdf(diem_da_bien),
                ten_chuan="SciPy multivariate_normal", tab=T)

        # ---- 3. Ước lượng tham số ----
        st.subheader("3. Ước lượng tham số (UocLuongThamSoAI)")

        X_hq = X_tk[:, :2]
        w_that = np.array([2.0, -1.0])
        y_hq = X_hq @ w_that + rng.normal(scale=0.1, size=X_hq.shape[0])
        y_du_doan = X_hq @ w_that

        so_sanh("Sai số bình phương trung bình (MSE)",
                lambda: UL.sai_so_binh_phuong_trung_binh(y_hq, y_du_doan),
                lambda: mean_squared_error(y_hq, y_du_doan),
                ten_chuan="scikit-learn", tab=T)

        so_sanh("Ước lượng MLE hồi quy (OLS)",
                lambda: np.asarray(UL.uoc_luong_mle_hoi_quy(X_hq, y_hq)).reshape(-1, 1),
                lambda: np.linalg.lstsq(X_hq, y_hq, rcond=None)[0].reshape(-1, 1),
                ten_chuan="NumPy lstsq", tab=T)

        he_so_lambda = 0.5
        so_sanh("Ước lượng MAP hồi quy (Ridge)",
                lambda: np.asarray(UL.uoc_luong_map_hoi_quy(X_hq, y_hq, he_so_lambda)).reshape(-1, 1),
                lambda: Ridge(alpha=he_so_lambda, fit_intercept=False).fit(X_hq, y_hq).coef_.reshape(-1, 1),
                ten_chuan="scikit-learn Ridge", tab=T)

        # K-Fold: không xáo trộn để kết quả xác định và so sánh được với KFold của sklearn
        def kfold_to_text(danh_sach):
            # Mỗi dòng: (fold, số mẫu train, số mẫu test, chỉ số test)
            return np.array([[f"Fold {i + 1}", str(len(tr)), str(len(te)), str(list(map(int, te)))]
                             for i, (tr, te) in enumerate(danh_sach)])

        so_sanh("Chia K-Fold (không xáo trộn, k=5, 23 mẫu)",
                lambda: kfold_to_text(UL.chia_k_fold(23, k_folds=5, xao_tron=False)),
                lambda: kfold_to_text(list(KFold(n_splits=5, shuffle=False).split(np.arange(23)))),
                so_khop=lambda a, b: np.array_equal(a, b),
                ten_chuan="scikit-learn KFold", tab=T)

    # Tab 6: Tổng hợp tốc độ (chạy sau cùng nên đã thu thập đủ dữ liệu)
    with tab6:
        st.header("Tổng hợp tốc độ: hàm tự viết so với thư viện chuẩn")
        df = pd.DataFrame(BANG_TONG_HOP)
        if df.empty:
            st.info("Chưa có dữ liệu.")
        else:
            so_khop_sai = int((df["Khớp"] == "❌").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Số hàm đã kiểm tra", len(df))
            c2.metric("Số hàm không khớp", so_khop_sai)
            c3.metric("Tỉ lệ trung vị (tự viết / chuẩn)", f"{df['Tự viết / Chuẩn (x)'].median():.2f}x")

            loc_module = st.multiselect("Lọc theo module", sorted(df["Module"].unique()),
                                        default=sorted(df["Module"].unique()))
            df_loc = df[df["Module"].isin(loc_module)]
            st.dataframe(df_loc, use_container_width=True, hide_index=True)

            st.subheader("Biểu đồ thời gian (µs, thang đo càng thấp càng nhanh)")
            st.bar_chart(df_loc.set_index("Hàm")[["Tự viết (µs)", "Chuẩn (µs)"]])
            st.caption("Tỉ lệ > 1x nghĩa là hàm tự viết chậm hơn thư viện chuẩn; < 1x nghĩa là nhanh hơn.")



def trang_mnist_huan_luyen():
    hien_thi_huan_luyen_mnist()


def trang_mnist_du_doan():
    hero("Dự đoán chữ số từ ảnh", "Tải ảnh chữ số của bạn lên, mô hình đã huấn luyện sẽ dự đoán và cho xem từng bước tính.")
    hien_thi_du_doan_mnist()


def trang_thoi_tiet_huan_luyen():
    hien_thi_huan_luyen_thoi_tiet()


def trang_thoi_tiet_du_doan():
    hero("Dự đoán thời tiết", "Chọn một ngày trên lịch, mô hình trả về thời tiết điển hình của ngày đó.")
    hien_thi_du_doan_thoi_tiet()


def trang_thuc_nghiem_mnist():
    hien_thi_thuc_nghiem_mnist()


def trang_thuc_nghiem_thoi_tiet():
    hien_thi_thuc_nghiem_thoi_tiet()


CAC_TRANG = {
    "Tổng quan": [("Trang chủ", "🏠", trang_chu)],
    "Phân loại ảnh (MNIST)": [("Huấn luyện", "⚙️", trang_mnist_huan_luyen), ("Dự đoán ảnh", "🖼️", trang_mnist_du_doan)],
    "Hồi quy thời tiết": [("Huấn luyện", "⚙️", trang_thoi_tiet_huan_luyen), ("Dự đoán", "📅", trang_thoi_tiet_du_doan)],
    "Thực nghiệm so sánh": [("MNIST", "📊", trang_thuc_nghiem_mnist), ("Thời tiết", "🌡️", trang_thuc_nghiem_thoi_tiet)],
    "Kiểm tra thư viện": [("Các hàm tự viết", "🧪", muc_a)],
}

if hasattr(st, "navigation") and hasattr(st, "Page"):
    #mỗi trang là một hàm riêng nên Streamlit tự đặt đường dẫn theo tên hàm
    for cac_trang in CAC_TRANG.values():
        for ten, bieu_tuong, ham in cac_trang:
            TRANG[ham] = st.Page(ham, title=ten, icon=bieu_tuong, default=(ham is trang_chu))
    trang_hien_tai = st.navigation({nhom: [TRANG[ham] for _, _, ham in cac_trang] for nhom, cac_trang in CAC_TRANG.items()})
    thu_ket_qua_viec_nen()
    with st.sidebar:
        hien_thi_viec_nen_sidebar()
    trang_hien_tai.run()
else:
    # Streamlit cũ chưa có st.navigation
    tat_ca = {f"{nhom} · {ten}": ham for nhom, cac_trang in CAC_TRANG.items() for ten, _, ham in cac_trang}
    chon = st.sidebar.radio("Trang", list(tat_ca))
    thu_ket_qua_viec_nen()
    tat_ca[chon]()
