import os
import pickle
import sys

import numpy as np

from src.core.du_lieu_mnist import tai_mnist, tai_digits, chia_tap, one_hot, ChuanHoa
from src.core.mo_hinh_mnist import LopDense, MoHinhTuanTu, CrossEntropyLoss
from src.core.chi_so import do_chinh_xac, ma_tran_nham_lan, precision_recall_f1
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum

SO_LOP = 10
SO_THANH_PHAN_PCA = None  #100 để dùng PCA
DUONG_DAN_LUU = 'models/mo_hinh_mnist_da_luu.pkl'

def tao_mo_hinh(so_dau_vao, tocdohoc):
    mo_hinh = MoHinhTuanTu(so_dau_vao)
    mo_hinh.them(LopDense(128, 'relu'))
    mo_hinh.them(LopDense(64, 'relu'))
    mo_hinh.them(LopDense(SO_LOP))
    mo_hinh.bien_dich(CrossEntropyLoss, SGDMomentum(tocdohoc=tocdohoc, lucquantinh=0.9))
    return mo_hinh


def du_doan_anh(anh):
    with open(DUONG_DAN_LUU, 'rb') as f:
        bo_chuan_hoa, mo_hinh = pickle.load(f)
    x = bo_chuan_hoa.transform(np.asarray(anh, float).reshape(1, -1))
    xac_suat = mo_hinh.du_doan_xac_suat(x)[0]
    return int(np.argmax(xac_suat)), xac_suat


def chay(ten_du_lieu='mnist'):
    # 1. chia dữ liệu
    if ten_du_lieu == 'mnist':
        X_train, y_train, X_test, y_test = tai_mnist()
    else:
        X_train, y_train, X_test, y_test = tai_digits()
    X_tr, y_tr, X_tc, y_tc = chia_tap(X_train, y_train)
    print(f'huan luyen: {len(X_tr)}, tinh chinh: {len(X_tc)}, kiem thu: {len(X_test)}')

    # 2. xử lí dữ liệu
    bo_chuan_hoa = ChuanHoa(SO_THANH_PHAN_PCA)
    X_tr = bo_chuan_hoa.fit_transform(X_tr)
    X_tc = bo_chuan_hoa.transform(X_tc)
    X_te = bo_chuan_hoa.transform(X_test)
    y_tr1, y_tc1, y_te1 = one_hot(y_tr), one_hot(y_tc), one_hot(y_test)
    so_dau_vao = X_tr.shape[1]

    # 3. tinh chỉnh tốc độ học trên tập tinh chỉnh
    tot_nhat, tocdohoc_tot = 0, None
    for tocdohoc in [0.01, 0.05, 0.1]:
        mo_hinh = tao_mo_hinh(so_dau_vao, tocdohoc)
        mo_hinh.huan_luyen(X_tr, y_tr1, so_epoch=3, verbose=0)
        _, acc = mo_hinh.danh_gia(X_tc, y_tc1)
        print(f'tocdohoc = {tocdohoc}: acc tinh chinh = {acc:.4f}')
        if acc > tot_nhat:
            tot_nhat, tocdohoc_tot = acc, tocdohoc

    # 4. huấn luyện mô hình cuối
    mo_hinh = tao_mo_hinh(so_dau_vao, tocdohoc_tot)
    mo_hinh.tom_tat()
    mo_hinh.huan_luyen(X_tr, y_tr1, so_epoch=20, du_lieu_kiem_dinh=(X_tc, y_tc1))

    # 5. đánh giá trên tập kiểm thử
    loss, acc = mo_hinh.danh_gia(X_te, y_te1)
    print(f'\nTap kiem thu: loss = {loss:.4f}, accuracy = {acc:.4f}')
    y_dd = mo_hinh.du_doan(X_te)
    precision, recall, f1 = precision_recall_f1(y_test, y_dd, SO_LOP)
    print('Lop | Precision | Recall | F1')
    for lop in range(SO_LOP):
        print(f'{lop:3d} | {precision[lop]:.4f}    | {recall[lop]:.4f} | {f1[lop]:.4f}')
    print('Ma tran nham lan:')
    print(ma_tran_nham_lan(y_test, y_dd, SO_LOP))

    # 6. lưu mô hình và dự đoán thử
    os.makedirs(os.path.dirname(DUONG_DAN_LUU), exist_ok=True)
    with open(DUONG_DAN_LUU, 'wb') as f:
        pickle.dump((bo_chuan_hoa, mo_hinh), f)
    for i in range(5):
        nhan, xac_suat = du_doan_anh(X_test[i])
        print(f'anh {i}: du doan {nhan} ({xac_suat[nhan]:.2%}), nhan that {y_test[i]}')


if __name__ == '__main__':
    chay(sys.argv[1] if len(sys.argv) > 1 else 'mnist')
