import numpy as np

class XacSuat:
    @staticmethod
    def mean(X, axis=0):
        X = np.asanyarray(X, float)
        return np.mean(X, axis=axis)

    @staticmethod
    def phuong_sai_mau(X, axis=0, ddof=1):
        """ Tính phương sai mẫu với ddof là số bậc tự do """
        X = np.asanyarray(X, float)
        return np.var(X, axis=axis, ddof=ddof)
    @staticmethod
    def ma_tran_hiep_phuong_sai(X):
        """ Tính ma trận hiệp phương sai mẫu """
        X = np.asanyarray(X, float)
        return np.cov(X, rowvar=False)
    @staticmethod
    def chuan_hoa_z_score(X, eps=1e-8):
        """ Chuẩn hóa dữ liệu bằng z-score """
        X = np.asanyarray(X, float)
        mu = XacSuat.mean(X, axis=0)
        sigma = np.std(X, axis=0, ddof=0)
        return (X - mu) / (sigma + eps)
class PhanPhoi:
    @staticmethod
    def log_pdf_gaussian_1d(x, mu, sigma_sq, eps=1e-9):
        """ Log hàm phân phối xác suất Gaussian đơn biến chống chảy xuống """
        sigma_sq = np.maximum(sigma_sq, eps)
        return -0.5 * (np.log(2.0 * np.pi) + np.log(sigma_sq) + ((x - mu) ** 2) / sigma_sq)

class PhanPhoiGaussNaiveBayes:
    def __init__(self, eps=1e-9):
        self.eps = eps
        self.classes = None
        self.priors = {}
        self.means = {}
        self.phuong_sai_maus = {}

    def huan_luyen(self, X, y):
        """ Huấn luyện mô hình Gaussian Naive Bayes """
        X, y = np.asanyarray(X, float), np.asanyarray(y)
        N, _ = X.shape
        self.classes = np.unique(y)
        
        for c in self.classes:
            X_c = X[y == c]
            self.priors[c] = len(X_c) / N
            self.means[c] = XacSuat.mean(X_c, axis=0)
            self.phuong_sai_maus[c] = XacSuat.phuong_sai_mau(X_c, axis=0, ddof=0) + self.eps

    def du_doan_don(self, x):
        log_posteriors = {
            c: np.log(self.priors[c]) + np.sum(PhanPhoi.log_pdf_gaussian_1d(x, self.means[c], self.phuong_sai_maus[c], self.eps))
            for c in self.classes
        }
        return max(log_posteriors, key=log_posteriors.get)
    
    def du_doan(self, X):
        return np.array([self.du_doan_don(x) for x in X])
    
    def danh_gia_diem(self, X, y):
        """ Đánh giá độ chính xác của mô hình trên tập dữ liệu kiểm tra """
        return np.mean(self.du_doan(X) == np.asarray(y))