import time

import numpy as np

from src.core.du_lieu_mnist import PCA
from src.script_from_scratch.linear_algebra_modules.linear_algebra import DaiSoTuyenTinh

def so_sanh_pca_svd(X, k, so_mau=200):
    #PCA bằng SVD và PCA bằng hiệp phương sai trên cùng một mẫu nhỏ
    X = X[:so_mau]
    k = min(k, 8, X.shape[0] - 1, X.shape[1])
    bat_dau = time.time()
    diem_svd, truc_svd = DaiSoTuyenTinh.giam_chieu_pca_voi_svd(X, k)
    thoi_gian_svd = time.time() - bat_dau
    bat_dau = time.time()
    pca = PCA(k)
    diem_cov = pca.fit_transform(X)
    thoi_gian_cov = time.time() - bat_dau
    hang = [] #hạng
    for i in range(k):
        cos = float(np.dot(truc_svd[:, i], pca.truc_chinh[:, i]))
        dau = 1.0 if cos >= 0 else -1.0
        hang.append({'Thành phần': i + 1, '|cos| giữa hai trục': abs(cos),
                     'lệch điểm chiếu lớn nhất': float(np.abs(diem_svd[:, i] - dau * diem_cov[:, i]).max())})
    return {'bang': hang, 'k': k, 'so_mau': len(X), 'thoi_gian_svd': thoi_gian_svd, 'thoi_gian_cov': thoi_gian_cov}