import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.script_from_scratch.probability_modules.probability import PhanPhoiGaussNaiveBayes, XacSuat

def kiem_tra_module_xac_suat():
    print("1. Kiểm tra tính đúng đắn của module xác suất:")
    np.random.seed(42)
    X = np.random.rand(100, 5)
    
    #1.Kiem tra trung bình và phương sai mẫu
    mean_custom = XacSuat.mean(X, axis=0)
    mean_np = np.mean(X, axis=0)
    np.testing.assert_allclose(mean_custom, mean_np, err_msg="Hàm mean bị sai")
    
    var_custom = XacSuat.phuong_sai_mau(X, axis=0, ddof=1)
    var_np = np.var(X, axis=0, ddof=1)
    np.testing.assert_allclose(var_custom, var_np, err_msg="Hàm phương sai mẫu bị sai")

    #2.kiem tra ma trận hiệp phương sai
    cov_custom = XacSuat.ma_tran_hiep_phuong_sai(X)
    cov_np = np.cov(X, rowvar=False)
    np.testing.assert_allclose(cov_custom, cov_np, err_msg="Hàm ma trận hiệp phương sai bị sai")
    
    #3.Kiem tra chuẩn hóa z-score
    z_custom = XacSuat.chuan_hoa_z_score(X, eps=0)
    scaler = StandardScaler()
    z_skilearn = scaler.fit_transform(X)
    np.testing.assert_allclose(z_custom, z_skilearn, err_msg="Hàm chuẩn hóa z-score bị sai")
    
    print("Tất cả các kiểm tra xác suất đều đúng!")

def kiem_tra_module_phan_phoi_gauss_naive_bayes():
    print("2. Kiểm tra tính đúng đắn của module phân phối Gaussian Naive Bayes:")
    np.random.seed(42)
    X, y = make_classification(n_samples=500, n_features=10, n_classes=3, n_informative=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    #1. Huấn luyện mô hình Gaussian Naive Bayes tự viết
    gnb_custom = PhanPhoiGaussNaiveBayes(eps=1e-9)
    gnb_custom.huan_luyen(X_train, y_train)
    y_pred_custom = gnb_custom.du_doan(X_test)
    acc_custom = gnb_custom.danh_gia_diem(X_test, y_test)
    
    #2.Huấn luyện bằng scikitlearn
    gnb_sklearn = GaussianNB(var_smoothing=1e-9)
    gnb_sklearn.fit(X_train, y_train)
    y_pred_sklearn = gnb_sklearn.predict(X_test)
    acc_sklearn = np.mean(y_pred_sklearn == y_test)
    
    #3. So sánh kết quả
    ty_le_khop = np.mean(y_pred_custom == y_pred_sklearn) * 100
    print(f"Độ chính xác mô hình tự viết: {acc_custom:.4f}")
    print(f"Độ chính xác mô hình scikit-learn: {acc_sklearn:.4f}")
    print(f"Tỷ lệ dự đoán khớp giữa hai mô hình: {ty_le_khop:.2f}%")
    
    np.testing.assert_allclose(acc_custom, acc_sklearn, err_msg="Độ chính xác giữa hai mô hình chênh lệch quá lớn")
    print("Mô hình Gaussian Naive Bayes tự viết hoạt động khớp")
    
if __name__ == "__main__":
    kiem_tra_module_xac_suat()
    kiem_tra_module_phan_phoi_gauss_naive_bayes()
    