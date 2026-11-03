import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from statistic_modules.statistic import ThongKeMoTa, PhanPhoiGaussian, UocLuongThamSoAI
def kiem_thu_toan_bo(): 
    np.random.seed(42) 
    
    # Tạo dữ liệu ngẫu nhiên gồm 100 mẫu, 3 đặc trưng 
    X = np.random.randn(100, 3) 
    y = X @ np.array([1.5, -2.0, 0.5]) + np.random.randn(100) * 0.1 
    
    print("=== 1. KIỂM THỬ THỐNG KÊ MÔ TẢ ===") 
    
    # Trung bình 
    tb_tu_viet = ThongKeMoTa.trung_binh(X) 
    tb_numpy = np.mean(X, axis=0) 
    print("Trung bình trùng khớp:", np.allclose(tb_tu_viet, tb_numpy)) 
    
    # Phương sai mẫu (ddof=1) 
    ps_tu_viet = ThongKeMoTa.phuong_sai(X, hieu_chinh_bessel=True) 
    ps_numpy = np.var(X, axis=0, ddof=1) 
    print("Phương sai mẫu trùng khớp:", np.allclose(ps_tu_viet, ps_numpy)) 
    
    # Ma trận hiệp phương sai 
    cov_tu_viet = ThongKeMoTa.ma_tran_hiep_phuong_sai(X) 
    cov_numpy = np.cov(X, rowvar=False) 
    print("Ma trận hiệp phương sai trùng khớp:", np.allclose(cov_tu_viet, cov_numpy)) 
    
    # Chuẩn hóa Z-Score (so sánh với StandardScaler) 
    z_tu_viet, _, _ = ThongKeMoTa.chuan_hoa_z_score(X, hieu_chinh_bessel=False) 
    z_sklearn = StandardScaler().fit_transform(X) 
    print("Chuẩn hóa Z-score trùng khớp:", np.allclose(z_tu_viet, z_sklearn)) 
    
    print("\n=== 2. KIỂM THỬ PHÂN PHỐI GAUSSIAN ===") 
    
    # Gaussian 1D (so sánh với scipy.stats.norm) 
    pdf_1d_tu_viet = PhanPhoiGaussian.mat_do_1d(X[:, 0], mu=0, sigma=1) 
    pdf_1d_scipy = stats.norm.pdf(X[:, 0], loc=0, scale=1) 
    print("Mật độ Gaussian 1D trùng khớp:", np.allclose(pdf_1d_tu_viet, pdf_1d_scipy)) 
    
    # Gaussian Đa biến (so sánh với scipy.stats.multivariate_normal) 
    mu_vec = np.mean(X, axis=0) 
    cov_mat = np.cov(X, rowvar=False) 
    pdf_mv_tu_viet = PhanPhoiGaussian.mat_do_da_bien(X, mu_vec, cov_mat) 
    pdf_mv_scipy = stats.multivariate_normal.pdf(X, mean=mu_vec, cov=cov_mat) 
    print("Mật độ Gaussian Đa biến trùng khớp:", np.allclose(pdf_mv_tu_viet, pdf_mv_scipy)) 
    
    print("\n=== 3. KIỂM THỬ ƯỚC LƯỢNG THAM SỐ AI/ML ===") 
    
    # Ước lượng MLE (LinearRegression) 
    w_mle_tu_viet = UocLuongThamSoAI.uoc_luong_mle_hoi_quy(X, y) 
    lr = LinearRegression(fit_intercept=False).fit(X, y) 
    print("MLE (Hồi quy tuyến tính) trùng khớp:", np.allclose(w_mle_tu_viet, lr.coef_)) 
    
    # Ước lượng MAP (Ridge Regression) 
    lamda = 1.0 
    w_map_tu_viet = UocLuongThamSoAI.uoc_luong_map_hoi_quy(X, y, lamda) 
    ridge = Ridge(alpha=lamda, fit_intercept=False, solver="cholesky").fit(X, y) 
    print("MAP (Ridge Regression) trùng khớp:", np.allclose(w_map_tu_viet, ridge.coef_)) 
    
    # Sai số MSE (mean_squared_error) 
    mse_tu_viet = UocLuongThamSoAI.sai_so_binh_phuong_trung_binh(y, X @ w_mle_tu_viet) 
    mse_sklearn = mean_squared_error(y, lr.predict(X)) 
    print("MSE trùng khớp:", np.allclose(mse_tu_viet, mse_sklearn))

if __name__ == "__main__": 
    kiem_thu_toan_bo()