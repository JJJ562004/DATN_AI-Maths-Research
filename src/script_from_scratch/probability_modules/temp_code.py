import numpy as np

class DescriptiveStatistics:
    """ Module 1: Thống kê mô tả & Ước lượng thực nghiệm (MML Mục 6.4)[cite: 1] """
    
    @staticmethod
    def mean(X, axis=0):
        X = np.asarray(X, dtype=float)
        return np.mean(X, axis=axis)

    @staticmethod
    def variance(X, axis=0, ddof=1):
        X = np.asarray(X, dtype=float)
        return np.var(X, axis=axis, ddof=ddof)

    @staticmethod
    def covariance_matrix(X):
        """ Tính ma trận hiệp phương sai mẫu[cite: 1] """
        X = np.asarray(X, dtype=float)
        return np.cov(X, rowvar=False)

    @staticmethod
    def z_score_normalize(X, eps=1e-8):
        X = np.asarray(X, dtype=float)
        mu = DescriptiveStatistics.mean(X, axis=0)
        sigma = np.std(X, axis=0, ddof=0)
        return (X - mu) / (sigma + eps)

class Distributions:
    """ Module 3: Các hàm phân phối xác suất PMF & PDF[cite: 1] """
    
    @staticmethod
    def gaussian_log_pdf_1d(x, mu, sigma_sq, eps=1e-9):
        """ Log-PDF Gaussian đơn biến chống underflow[cite: 1] """
        sigma_sq = max(sigma_sq, eps)
        return -0.5 * (np.log(2.0 * np.pi) + np.log(sigma_sq) + ((x - mu) ** 2) / sigma_sq)

class GaussianNaiveBayes:
    """ Module 4: Bộ phân loại Gaussian Naive Bayes[cite: 1] """
    
    def __init__(self, eps=1e-9):
        self.eps = eps
        self.classes = None
        self.priors = {}
        self.means = {}
        self.variances = {}

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        N, _ = X.shape
        self.classes = np.unique(y)
        
        for c in self.classes:
            X_c = X[y == c]
            self.priors[c] = len(X_c) / N
            self.means[c] = DescriptiveStatistics.mean(X_c, axis=0)
            self.variances[c] = DescriptiveStatistics.variance(X_c, axis=0, ddof=0) + self.eps

    def _predict_single(self, x):
        log_posteriors = {
            c: np.log(self.priors[c]) + np.sum(Distributions.gaussian_log_pdf_1d(x, self.means[c], self.variances[c], self.eps))
            for c in self.classes
        }
        return max(log_posteriors, key=log_posteriors.get)

    def predict(self, X):
        return np.array([self._predict_single(x) for x in np.asarray(X, dtype=float)])

    def score(self, X, y):
        return np.mean(self.predict(X) == np.asarray(y))