import datetime
import pickle
import sys

import numpy as np
import pandas as pd

from src.core.du_lieu_thoi_tiet import (CAC_COT_MAC_DINH, THANH_PHO, chia_theo_thoi_gian, doc_csv, lam_sach,
                                        ten_hien_thi, tai_open_meteo, tao_du_lieu_mo_phong)
from src.core.mo_hinh_thoi_tiet import MoHinhThoiTiet, TEN_MO_HINH, bang_chi_so, du_doan_cac_mo_hinh

DUONG_DAN_LUU = 'models/mo_hinh_thoi_tiet.pkl'


def luu_mo_hinh(mo_hinh, du_lieu, thong_tin, duong_dan=DUONG_DAN_LUU):
    import os
    thu_muc = os.path.dirname(duong_dan)
    if thu_muc:
        os.makedirs(thu_muc, exist_ok=True)
    with open(duong_dan, 'wb') as f:
        pickle.dump({'mo_hinh': mo_hinh, 'du_lieu': du_lieu, 'thong_tin': thong_tin}, f)


def tai_mo_hinh(duong_dan=DUONG_DAN_LUU):
    with open(duong_dan, 'rb') as f:
        return pickle.load(f)


def du_doan_ngay(ngay, duong_dan=DUONG_DAN_LUU):
    goi = tai_mo_hinh(duong_dan)
    mo_hinh = goi['mo_hinh']
    ket_qua = mo_hinh.du_doan([ngay])[0]
    return {ten_hien_thi(cot): round(float(v), 1) for cot, v in zip(mo_hinh.cac_cot, ket_qua)}


def chay(nguon='open_meteo'):
    # 1. dữ liệu
    if nguon == 'mo_phong':
        df, noi_dung = tao_du_lieu_mo_phong(), 'Dữ liệu MÔ PHỎNG (không phải dữ liệu thật)'
    elif nguon.endswith('.csv'):
        df, noi_dung = doc_csv(nguon), f'File {nguon}'
    else:
        vi_do, kinh_do = THANH_PHO['Đà Nẵng']
        den_ngay = datetime.date.today() - datetime.timedelta(days=7)
        df, duong_dan = tai_open_meteo(vi_do, kinh_do, '2015-01-01', den_ngay)
        noi_dung = f'Open-Meteo, Đà Nẵng, lưu tại {duong_dan}'
    cac_cot = [c for c in CAC_COT_MAC_DINH if c in df.columns]
    df, so_dong_bo = lam_sach(df, cac_cot)
    df_tr, df_val, df_test = chia_theo_thoi_gian(df)
    print(f'{noi_dung}: {len(df)} ngày ({df.time.min().date()} đến {df.time.max().date()}), bỏ {so_dong_bo} ngày thiếu số liệu')
    print(f'huan luyen: {len(df_tr)}, tinh chinh: {len(df_val)}, kiem thu: {len(df_test)}')

    # 2. tinh chỉnh tốc độ học trên tập tinh chỉnh
    tot_nhat, tocdohoc_tot = np.inf, None
    for tocdohoc in [0.003, 0.01, 0.03]:
        mo_hinh = MoHinhThoiTiet(cac_cot, tocdohoc=tocdohoc)
        ls = mo_hinh.huan_luyen(df_tr, df_val, so_epoch=30)
        print(f'tocdohoc = {tocdohoc}: val_loss = {ls["val_loss"][-1]:.4f}')
        if ls['val_loss'][-1] < tot_nhat:
            tot_nhat, tocdohoc_tot = ls['val_loss'][-1], tocdohoc

    # 3. huấn luyện mô hình cuối
    mo_hinh = MoHinhThoiTiet(cac_cot, tocdohoc=tocdohoc_tot)
    ls = mo_hinh.huan_luyen(df_tr, df_val, so_epoch=150)
    print(f'loss huan luyen = {ls["loss"][-1]:.4f}, loss tinh chinh = {ls["val_loss"][-1]:.4f}')

    # 4. đánh giá trên tập kiểm thử và so với các mô hình cơ sở
    du_doan = du_doan_cac_mo_hinh(mo_hinh, df_tr, df_test['time'])
    print('\nRMSE tren tap kiem thu (cang thap cang tot):')
    bang = pd.DataFrame({TEN_MO_HINH[k]: bang_chi_so(df_test, v, cac_cot)['RMSE'] for k, v in du_doan.items()}).T
    bang.columns = [ten_hien_thi(c) for c in bang.columns]
    print(bang.round(2).to_string())
    print('\nMLP chi tiet:')
    chi_tiet = bang_chi_so(df_test, du_doan['mlp'], cac_cot)
    chi_tiet.index = [ten_hien_thi(c) for c in chi_tiet.index]
    print(chi_tiet.round(3).to_string())

    # 5. lưu và dự đoán thử
    luu_mo_hinh(mo_hinh, df, {'nguon': noi_dung, 'tu_ngay': str(df.time.min().date()),
                              'den_ngay': str(df.time.max().date()), 'tocdohoc': tocdohoc_tot})
    print(f'\nDa luu {DUONG_DAN_LUU}')
    hom_nay = datetime.date.today()
    for them in range(3):
        ngay = hom_nay + datetime.timedelta(days=them)
        print(ngay, du_doan_ngay(ngay))


if __name__ == '__main__':
    chay(sys.argv[1] if len(sys.argv) > 1 else 'open_meteo')
