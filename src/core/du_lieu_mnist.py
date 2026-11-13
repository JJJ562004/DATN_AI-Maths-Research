import os

import numpy as np

from src.script_from_scratch.statistic_modules.statistic import ThongKeMoTa
from src.script_from_scratch.probability_modules.probability import XacSuat


def tai_mnist(thu_muc='du_lieu'):
    from sklearn.datasets import fetch_openml
    du_lieu = fetch_openml('mnist_784', as_frame=False, version=1, data_home=thu_muc)
    X, y = du_lieu.data.astype(float), du_lieu.target.astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:]

def tai_digits():
    from sklearn.datasets import load_digits
    du_lieu = load_digits()
    thu_tu = np.random.default_rng(0).permutation(len(du_lieu.data))
    X, y = du_lieu.data[thu_tu], du_lieu.target[thu_tu]
    n_test = len(X) // 5
    return X[n_test:], y[n_test:], X[:n_test], y[:n_test]


def chia_tap(X, y, ty_le=0.15):
    thu_tu = np.random.default_rng(0).permutation(len(X))
    n = int(len(X) * ty_le)
    tinh_chinh, huan_luyen = thu_tu[:n], thu_tu[n:]
    return X[huan_luyen], y[huan_luyen], X[tinh_chinh], y[tinh_chinh]


def one_hot(y, so_lop=10):
    ket_qua = np.zeros((len(y), so_lop))
    ket_qua[np.arange(len(y)), y] = 1
    return ket_qua


class PCA:
    def __init__(self, k):
        self.k = k

    def fit_transform(self, X):
        self.trung_binh = X.mean(axis=0)
        cov = XacSuat.ma_tran_hiep_phuong_sai(X)
        tri_rieng, vector_rieng = np.linalg.eigh(cov)
        thu_tu = np.argsort(tri_rieng)[::-1]
        tri_rieng = tri_rieng[thu_tu].clip(min=0)
        self.ti_le_phuong_sai = tri_rieng / tri_rieng.sum()
        self.truc_chinh = vector_rieng[:, thu_tu[:self.k]]
        return self.transform(X)

    def transform(self, X):
        return (X - self.trung_binh) @ self.truc_chinh


class ChuanHoa:
    # min-max scaling -> z-score -> PCA
    def __init__(self, so_thanh_phan_pca=None):
        self.so_thanh_phan_pca = so_thanh_phan_pca

    def fit_transform(self, X):
        self.x_min = X.min()
        self.x_max = X.max()
        X = (X - self.x_min) / (self.x_max - self.x_min)
        X, self.mu, self.sigma = ThongKeMoTa.chuan_hoa_z_score(X)
        self.sigma[self.sigma < 0.01] = 1.0
        if self.so_thanh_phan_pca:
            self.pca = PCA(self.so_thanh_phan_pca)
            X = self.pca.fit_transform(X)
        return X

    def transform(self, X):
        X = (X - self.x_min) / (self.x_max - self.x_min)
        X = (X - self.mu) / self.sigma
        if self.so_thanh_phan_pca:
            X = self.pca.transform(X)
        return X
