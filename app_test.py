import streamlit as st
import numpy as np
import torch

from scipy.special import softmax as scipy_softmax

from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import src.script_from_scratch.calculus_modules.calculus as my_calc
import src.script_from_scratch.calculus_modules.optimizers as my_opt
import src.script_from_scratch.linear_algebra_modules.linear_algebra as my_la
import src.script_from_scratch.probability_modules.probability as my_prob

#cấu hình streamlit
st.set_page_config(page_title="Kiểm tra thư viện các module toán học", layout="wide")
st.title("Trực quan kiểm tra Giải Tích, Hàm Tối Ưu, Đại Số Tuyến Tính và Xác Suất")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Giải Tích (Calculus)", 
    "2. Hàm Tối Ưu (Optimizers)", 
    "3. Đại Số Tuyến Tính (Linear Algebra)",
    "4. Xác Suất (Probability)"
])

def xuat_ket_qua_so_sanh(ten, my_ket_qua, chuan_ket_qua, khop):
    st.subheader(ten)
    col1, col2 = st.columns(2)
    with col1:
        st.write("Hàm tự viết:")
        st.dataframe(my_ket_qua)
    with col2:
        st.write("Thư viện nền tảng")
        st.dataframe(chuan_ket_qua)
    
    if khop:
        st.success(f"[{ten}] kết quả khớp không: {khop}")
    else:
        st.error(f"[{ten}] kết quả khớp không: {khop}")
    st.divider()

with tab1:
    st.header("Kiểm tra các hàm kích hoạt và hàm mất mát (Loss Function)")
    
    x_np = np.random.rand(2, 3).astype(np.float32)
    x_torch = torch.tensor(x_np, requires_grad=True)
    
    st.write("Dữ liệu đầu vào từ thư viện numpy, X: ")
    st.dataframe(x_np)
    st.divider()
    
    #1.Sigmoid
    my_sig = my_calc.sigmoid(x_np)
    torch_sig = torch.sigmoid(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("Sigmoid", my_sig, torch_sig, np.allclose(my_sig, torch_sig))
    
    #2.Relu
    my_relu = my_calc.relu(x_np)
    torch_relu = torch.relu(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("ReLU", my_relu, torch_relu, np.allclose(my_relu, torch_relu))
    
    #3.Tanh
    my_tanh = my_calc.tanh(x_np)
    torch_tanh = torch.tanh(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("Tanh", my_tanh, torch_tanh, np.allclose(my_tanh, torch_tanh))

    #4.Softmax
    my_sm = my_calc.softmax(x_np)
    scipy_sm = scipy_softmax(x_np, axis=-1)
    xuat_ket_qua_so_sanh("Softmax", my_sm, scipy_sm, np.allclose(my_sm, scipy_sm))
    
    #5.Hàm mất mát MSE Gradient
    st.subheader("MSE Gradient")
    y_pred = np.random.rand(2, 2).astype(np.float64)
    y_true = np.random.rand(2, 2).astype(np.float64)
    
    my_grad_mse = my_calc.MSELoss.chay_nguoc(y_pred=y_pred, y_true=y_true)
    f_loss = lambda yp: my_calc.MSELoss.chay_xuoi(yp, y_true)
    grad_so_hoc = my_calc.tinh_gradient_theo_so_hoc(f_loss, y_pred)
    
    xuat_ket_qua_so_sanh("MSE Gradient", my_grad_mse, grad_so_hoc, np.allclose(my_grad_mse, grad_so_hoc))
    
with tab2:
    st.header("Kiểm tra các hàm thuật toán tối ưu")
    lr = 0.01
    w_bandau = {"W": np.random.rand(2, 2).astype(np.float32)}
    grads = {"W": np.random.rand(2, 2).astype(np.float32)}
    
    col_w, col_g =st.columns(2)
    with col_w:
        st.write("Trọng số ban đầu W: ")
        st.dataframe(w_bandau['W'])
    with col_g:
        st.write("Gradients:")
        st.dataframe(grads["W"])
    st.divider()

    #1. Gradient Descent / SGD
    w_my_sgd = {'W': w_bandau['W'].copy()}
    w_torch_sgd = torch.tensor(w_bandau["W"].copy(), requires_grad=True)
    
    sgd = my_opt.SGD(tocdohoc=lr)
    sgd.cap_nhat(w_my_sgd, grads) 
    
    congcutoiuu_torch = torch.optim.SGD([w_torch_sgd], lr=lr)
    w_torch_sgd.grad = torch.tensor(grads["W"])
    congcutoiuu_torch.step()
    
    xuat_ket_qua_so_sanh("SGD/Gradient Descent", w_my_sgd["W"], w_torch_sgd.detach().numpy(), np.allclose(w_my_sgd['W'], w_torch_sgd.detach().numpy())) 
    
    #2. SGD có quán tính động lực (Momentum)
    lucquantinh = 0.9
    w_my_sgd_mom = w_bandau.copy()
    w_mom_mongdoi= w_bandau.copy()
    
    #cập nhật bằng hàm tự viết
    sgd_mom = my_opt.SGDMomentum(tocdohoc=lr, lucquantinh=lucquantinh)
    for _ in range(2):
        sgd_mom.cap_nhat(w_my_sgd_mom, grads)
    
    #cập nhật bằng thư viện torch
    v_mom_mongdoi = np.zeros_like(grads['W'])
    for _ in range(2):
        v_mom_mongdoi = lucquantinh * v_mom_mongdoi + lr*grads["W"]
        w_mom_mongdoi['W'] -= v_mom_mongdoi
    
    xuat_ket_qua_so_sanh("SGD quán tính động lực", w_my_sgd_mom['W'], w_mom_mongdoi['W'], np.allclose(w_my_sgd_mom['W'], w_mom_mongdoi['W']))

with tab3:
    st.header("Kiểm tra các hàm Đại Số Tuyến Tính")
    A = np.random.rand(4, 3).astype(np.float64)
    B = np.random.rand(4, 3).astype(np.float64) 
    X = np.random.rand(3, 3).astype(np.float64)
    y = np.random.rand(3).astype(np.float64)

    st.write("Ma trận A:")
    st.dataframe(A)
    st.write("Ma trận B:")
    st.dataframe(B)
    st.divider()
    
    #1. Tích ma trận và chuyển vị
    my_transpose = my_la.DaiSoTuyenTinh.chuyen_vi_ma_tran(A)
    np_transpose = A.T
    xuat_ket_qua_so_sanh("Chuyển vị ma trận", my_transpose, np_transpose, np.allclose(my_transpose, np_transpose))

    #2. Nhân hai ma trận
    my_mul = my_la.DaiSoTuyenTinh.nhan_hai_ma_tran(A, X)
    np_mul = A @ X
    xuat_ket_qua_so_sanh("Nhân hai ma trận", my_mul, np_mul, np.allclose(my_mul, np_mul))
    
    #3. Hạng ma trận
    my_rank = my_la.DaiSoTuyenTinh.hang_ma_tran(A)
    np_rank = np.linalg.matrix_rank(A)
    st.subheader("Hạng ma trận")
    st.write(f"Hàm tự viết: {my_rank}")
    st.write(f"NumPy: {np_rank}")
    if my_rank == np_rank:
        st.success(f"[Hạng ma trận] kết quả khớp: {my_rank == np_rank}")
    else:
        st.error(f"[Hạng ma trận] kết quả khớp: {my_rank == np_rank}")
    st.divider()

    #4. Định thức ma trận vuông
    M = np.array([[4.0, 1.0], [2.0, 3.0]])
    my_det = my_la.DaiSoTuyenTinh.dinh_thuc_ma_tran(M)
    np_det = np.linalg.det(M)
    xuat_ket_qua_so_sanh("Định thức ma trận", np.array([[my_det]]), np.array([[np_det]]), np.allclose(my_det, np_det))

    #5. Nghịch đảo ma trận vuông
    my_inv = my_la.DaiSoTuyenTinh.nghich_dao_ma_tran(M)
    np_inv = np.linalg.inv(M)
    xuat_ket_qua_so_sanh("Ma trận nghịch đảo", my_inv, np_inv, np.allclose(my_inv, np_inv))

    #6. Giải hệ phương trình chuẩn (hồi quy tuyến tính)
    X_design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    y_vec = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    my_theta = my_la.DaiSoTuyenTinh.giai_he_phuong_trinh_chuan(X_design, y_vec)
    np_theta = np.linalg.lstsq(X_design, y_vec, rcond=None)[0]
    xuat_ket_qua_so_sanh("Giải hệ phương trình chuẩn", my_theta.reshape(-1, 1), np_theta.reshape(-1, 1), np.allclose(my_theta, np_theta))

    #7. Giảm chiều PCA bằng phân tích SVD
    k = 2
    A_giam_chieu, vector_rieng_chon = my_la.DaiSoTuyenTinh.giam_chieu_pca_voi_svd(A, k)
    np_pca = A - np.mean(A, axis=0)
    st.subheader(f"Giảm chiều PCA bằng phân tích SVD với k={k}")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Ma trận giảm chiều A_giam_chieu:")
        st.dataframe(A_giam_chieu)
    with col2:
        st.write("Các vector riêng chọn lọc (principal components):")
        st.dataframe(vector_rieng_chon)
with tab4:
    st.header("Kiểm tra các hàm xác suất và mô hình phân phối Gaussian Naive Bayes")
    st.subheader("1. Kiểm tra các hàm xác suất")
    np.random.seed(42)
    
    #tạo ma trận nhỏ để hiển thị
    X_xs = np.random.rand(5, 3).astype(np.float64)
    st.write("Ma trận dữ liệu đầu vào X (5 mẫu, 3 đặc trưng):")
    st.dataframe(X_xs)
    st.divider()
    
    #1. trung bình mẫu
    my_trung_binh = my_prob.XacSuat.mean(X_xs, axis=0)
    np_trungbinh_ = np.mean(X_xs, axis=0)    
    xuat_ket_qua_so_sanh("Trung bình mẫu", my_trung_binh.reshape(1, -1), np_trungbinh_.reshape(1, -1), np.allclose(my_trung_binh, np_trungbinh_))
    
    #2. phương sai mẫu
    my_phuong_sai = my_prob.XacSuat.phuong_sai_mau(X_xs, axis=0, ddof=1)
    np_phuong_sai = np.var(X_xs, axis=0, ddof=1)
    xuat_ket_qua_so_sanh("Phương sai mẫu", my_phuong_sai.reshape(1, -1), np_phuong_sai.reshape(1, -1), np.allclose(my_phuong_sai, np_phuong_sai))
    
    #3. ma trận hiệp phương sai
    my_ma_tran_hiep_phuong_sai = my_prob.XacSuat.ma_tran_hiep_phuong_sai(X_xs)
    np_ma_tran_hiep_phuong_sai = np.cov(X_xs, rowvar=False)
    xuat_ket_qua_so_sanh("Ma trận hiệp phương sai", my_ma_tran_hiep_phuong_sai, np_ma_tran_hiep_phuong_sai, np.allclose(my_ma_tran_hiep_phuong_sai, np_ma_tran_hiep_phuong_sai))
    
    #4. chuẩn hóa z-score
    my_z_score = my_prob.XacSuat.chuan_hoa_z_score(X_xs, eps=0)
    scaler = StandardScaler()
    z_sklearn = scaler.fit_transform(X_xs)
    xuat_ket_qua_so_sanh("Chuẩn hóa z-score", my_z_score, z_sklearn, np.allclose(my_z_score, z_sklearn))
    
    st.subheader("2. Kiểm tra mô hình phân phối Gaussian Naive Bayes")
    #tạo tập dữ liệu
    X_gnb, y_gnb = make_classification(n_samples=200, n_features=5, n_classes=3, n_informative=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X_gnb, y_gnb, test_size=0.2, random_state=42)
    
    #1. Huấn luyện mô hình Gaussian Naive Bayes tự viết
    gnb_custom = my_prob.PhanPhoiGaussNaiveBayes(eps=1e-9)
    gnb_custom.huan_luyen(X_train, y_train)
    y_pred_custom = gnb_custom.du_doan(X_test)
    acc_custom = gnb_custom.danh_gia_diem(X_test, y_test)
    
    #2. Huấn luyện bằng scikit-learn
    gnb_sklearn = GaussianNB(var_smoothing=1e-9)
    gnb_sklearn.fit(X_train, y_train)
    y_pred_sklearn = gnb_sklearn.predict(X_test)
    acc_sklearn = np.mean(y_pred_sklearn == y_test)
    
    #3. tính toán tỉ lệ khớp
    ty_le_khop = np.mean(y_pred_custom == y_pred_sklearn) * 100
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Độ chính xác mô hình tự viết", f"{acc_custom:.4f}")
    with col2:
        st.metric("Độ chính xác mô hình scikit-learn", f"{acc_sklearn:.4f}")
    with col3:
        st.metric("Tỷ lệ dự đoán khớp giữa hai mô hình", f"{ty_le_khop:.2f}%")
    
    xuat_ket_qua_so_sanh(
        "So sánh mảng dự đoán trên tập kiểm tra (Y_pred)",
        y_pred_custom.reshape(-1, 1),
        y_pred_sklearn.reshape(-1, 1),
        np.array_equal(y_pred_custom, y_pred_sklearn)
    )
    