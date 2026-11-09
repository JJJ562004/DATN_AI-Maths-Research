import numpy as np

from src.core.du_lieu import PCA
from src.core.mo_hinh import LopDense, MoHinhTuanTu, CrossEntropyLoss
from src.script_from_scratch.calculus_modules.calculus import (softmax, daoham_softmax, MSELoss, tinh_gradient_theo_so_hoc)
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum
from src.script_from_scratch.linear_algebra_modules.linear_algebra import DaiSoTuyenTinh


def sai_so_gradient(mo_hinh, X, y):
    mo_hinh.tinh_gradient(X, y)
    sai_so_max = 0
    for lop in mo_hinh.cac_lop:
        for tham_so, grad in [(lop.W, lop.dW), (lop.b, lop.db)]:
            f = lambda _: mo_hinh.ham_mat_mat.chay_xuoi(mo_hinh.chay_xuoi(X), y)
            grad_so_hoc = tinh_gradient_theo_so_hoc(f, tham_so)
            sai_so = np.max(np.abs(grad_so_hoc - grad) / (np.abs(grad_so_hoc) + np.abs(grad) + 1e-8))
            sai_so_max = max(sai_so_max, sai_so)
    return sai_so_max


def kiem_tra_gradient():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 5))
    y_phan_loai = np.eye(3)[rng.integers(0, 3, 6)]
    y_hoi_quy = rng.standard_normal((6, 3))
    for kich_hoat in ['relu', 'tanh', 'sigmoid']:
        mo_hinh = MoHinhTuanTu(5)
        mo_hinh.them(LopDense(4, kich_hoat))
        mo_hinh.them(LopDense(3))
        mo_hinh.bien_dich(CrossEntropyLoss, SGDMomentum())
        sai_so = sai_so_gradient(mo_hinh, X, y_phan_loai)
        print(f'CrossEntropy + {kich_hoat}: sai so = {sai_so:.2e}')
        assert sai_so < 1e-5
    mo_hinh = MoHinhTuanTu(5)
    mo_hinh.them(LopDense(4, 'tanh'))
    mo_hinh.them(LopDense(3))
    mo_hinh.bien_dich(MSELoss, SGDMomentum())
    sai_so = sai_so_gradient(mo_hinh, X, y_hoi_quy)
    print(f'MSE + tanh: sai so = {sai_so:.2e}')
    assert sai_so < 1e-5


def kiem_tra_softmax_cross_entropy():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4, 3))
    y = np.eye(3)[[0, 2, 1, 2]]
    dL_dp = -y / softmax(z) / z.shape[0]
    grad_jacobian = np.einsum('ni,nij->nj', dL_dp, daoham_softmax(z))
    assert np.allclose(grad_jacobian, CrossEntropyLoss.chay_nguoc(z, y))
    print('Jacobian softmax khop voi (p - y) / N')


def kiem_tra_pca():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 8)) @ rng.standard_normal((8, 8))
    pca_tu_viet, _ = DaiSoTuyenTinh.giam_chieu_pca_voi_svd(X, 3)
    pca_moi = PCA(3).fit_transform(X)
    assert np.allclose(np.abs(pca_tu_viet), np.abs(pca_moi), atol=1e-8)
    print('PCA khop voi giam_chieu_pca_voi_svd')


if __name__ == '__main__':
    kiem_tra_softmax_cross_entropy()
    kiem_tra_gradient()
    kiem_tra_pca()
    print('Tat ca kiem tra dat')
