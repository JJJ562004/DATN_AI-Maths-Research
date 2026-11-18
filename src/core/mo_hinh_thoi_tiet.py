import numpy as np
import pandas as pd

from src.core.chi_so import mae, r2, rmse
from src.core.du_lieu_thoi_tiet import dac_trung_ngay, la_cot_mua
from src.core.mo_hinh_mnist import HAM_KICH_HOAT, LopDense, MoHinhTuanTu
from src.script_from_scratch.calculus_modules.calculus import MSELoss
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum
from src.script_from_scratch.statistic_modules.statistic import ThongKeMoTa, UocLuongThamSoAI

TEN_MO_HINH = {
    'trung_binh': 'Trung bình tập huấn luyện',
    'khi_hau': 'Khí hậu theo ngày trong năm',
    'mle': 'Hồi quy tuyến tính (MLE)',
    'map': 'Hồi quy Ridge (MAP)',
    'mlp': 'Mạng nơ-ron (MLP)',
}


class ChuanHoaThoiTiet:
    # đặc trưng: z-score. Mục tiêu: log(1 + x) cho cột lượng mưa (rất lệch), rồi z-score
    def __init__(self, cac_cot, so_hoa_ba=3):
        self.cac_cot = list(cac_cot)
        self.so_hoa_ba = so_hoa_ba
        self.cot_log = [j for j, cot in enumerate(self.cac_cot) if la_cot_mua(cot)]

    def muc_tieu_sau_log(self, df):
        Y = df[self.cac_cot].to_numpy(float).copy()
        for j in self.cot_log:
            Y[:, j] = np.log1p(np.clip(Y[:, j], 0, None))
        return Y

    def fit_transform(self, df):
        X, self.ten_dac_trung = dac_trung_ngay(df['time'], self.so_hoa_ba)
        X, self.mu_x, self.sigma_x = ThongKeMoTa.chuan_hoa_z_score(X)
        Y, self.mu_y, self.sigma_y = ThongKeMoTa.chuan_hoa_z_score(self.muc_tieu_sau_log(df))
        return X, Y

    def bien_doi_x(self, ngay):
        X, _ = dac_trung_ngay(ngay, self.so_hoa_ba)
        return (X - self.mu_x) / self.sigma_x

    def bien_doi_y(self, df):
        return (self.muc_tieu_sau_log(df) - self.mu_y) / self.sigma_y

    def dao_y(self, Y_chuan):
        Y = Y_chuan * self.sigma_y + self.mu_y
        for j in self.cot_log:
            Y[:, j] = np.clip(np.expm1(Y[:, j]), 0, None)
        return Y


class MoHinhThoiTiet:
    # đầu vào: ngày trong năm -> đầu ra: nhiều đại lượng thời tiết cùng lúc (hồi quy nhiều đầu ra)
    def __init__(self, cac_cot, lop_an=(32, 16), kich_hoat='tanh', tocdohoc=0.01, momentum=0.9,
                 so_hoa_ba=3, seed=0):
        self.cac_cot = list(cac_cot)
        self.lop_an = list(lop_an)
        self.kich_hoat = kich_hoat
        self.tocdohoc = tocdohoc
        self.momentum = momentum
        self.so_hoa_ba = so_hoa_ba
        self.seed = seed
        self.chuan_hoa = ChuanHoaThoiTiet(self.cac_cot, so_hoa_ba)

    def huan_luyen(self, df_tr, df_val, so_epoch=100, kich_thuoc_batch=32, sau_moi_epoch=None, verbose=0):
        X_tr, Y_tr = self.chuan_hoa.fit_transform(df_tr)
        X_val = self.chuan_hoa.bien_doi_x(df_val['time'])
        Y_val = self.chuan_hoa.bien_doi_y(df_val)

        self.mang = MoHinhTuanTu(X_tr.shape[1], seed=self.seed)
        for so_no_ron in self.lop_an:
            self.mang.them(LopDense(so_no_ron, self.kich_hoat))
        self.mang.them(LopDense(len(self.cac_cot)))
        self.mang.bien_dich(MSELoss, SGDMomentum(tocdohoc=self.tocdohoc, lucquantinh=self.momentum))

        self.lich_su = self.mang.huan_luyen(X_tr, Y_tr, so_epoch=so_epoch, kich_thuoc_batch=kich_thuoc_batch,
                                            du_lieu_kiem_dinh=(X_val, Y_val), verbose=verbose,
                                            sau_moi_epoch=sau_moi_epoch)
        sai_so_val = df_val[self.cac_cot].to_numpy(float) - self.du_doan(df_val['time'])
        self.sai_so_chuan = sai_so_val.std(axis=0)
        return self.lich_su

    def du_doan(self, ngay):
        X = self.chuan_hoa.bien_doi_x(ngay)
        return self.chuan_hoa.dao_y(self.mang.chay_xuoi(X))

    def du_doan_chi_tiet(self, ngay):
        X_tho, ten_dac_trung = dac_trung_ngay(ngay, self.so_hoa_ba)
        X = (X_tho - self.chuan_hoa.mu_x) / self.chuan_hoa.sigma_x
        dau_ra_chuan = self.mang.chay_xuoi(X)
        cac_lop = [(lop.z.copy(), HAM_KICH_HOAT[lop.kich_hoat][0](lop.z)) for lop in self.mang.cac_lop]
        return {'dac_trung': X_tho, 'ten_dac_trung': ten_dac_trung, 'dac_trung_chuan': X, 'cac_lop': cac_lop,
                'dau_ra_chuan': dau_ra_chuan, 'dau_ra': self.chuan_hoa.dao_y(dau_ra_chuan)}


class KhiHau:
    # mô hình cơ sở: trung bình các năm huấn luyện của cùng ngày trong năm (làm mượt trong +-cua_so ngày)
    def __init__(self, cac_cot, cua_so=7):
        self.cac_cot = list(cac_cot)
        self.cua_so = cua_so

    def huan_luyen(self, df_tr):
        ngay_trong_nam = df_tr['time'].dt.dayofyear.clip(upper=365)
        bang = df_tr.groupby(ngay_trong_nam)[self.cac_cot].mean().reindex(range(1, 366))
        mang = bang.interpolate(limit_direction='both').to_numpy(float)
        dem = np.concatenate([mang[-self.cua_so:], mang, mang[:self.cua_so]])
        nhan = np.ones(2 * self.cua_so + 1) / (2 * self.cua_so + 1)
        self.bang = np.column_stack([np.convolve(dem[:, j], nhan, mode='valid') for j in range(mang.shape[1])])

    def du_doan(self, ngay):
        ngay = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(ngay)))
        return self.bang[np.minimum(ngay.dayofyear.to_numpy(), 365) - 1]


class HoiQuyTuyenTinh:
    # y = w^T x: dùng đúng công thức MLE / MAP có sẵn trong thư viện tự viết (statistic.py)
    def __init__(self, cac_cot, so_hoa_ba=3, he_so_lambda=0.0):
        self.cac_cot = list(cac_cot)
        self.so_hoa_ba = so_hoa_ba
        self.he_so_lambda = he_so_lambda

    def thiet_ke(self, ngay):
        X, _ = dac_trung_ngay(ngay, self.so_hoa_ba)
        return np.column_stack([np.ones(len(X)), X])

    def huan_luyen(self, df_tr):
        X = self.thiet_ke(df_tr['time'])
        trong_so = []
        for cot in self.cac_cot:
            y = df_tr[cot].to_numpy(float)
            if self.he_so_lambda > 0:
                w = UocLuongThamSoAI.uoc_luong_map_hoi_quy(X, y, self.he_so_lambda)
            else:
                w = UocLuongThamSoAI.uoc_luong_mle_hoi_quy(X, y)
            trong_so.append(np.asarray(w, float).ravel())
        self.trong_so = np.column_stack(trong_so)

    def du_doan(self, ngay):
        Y = self.thiet_ke(ngay) @ self.trong_so
        for j, cot in enumerate(self.cac_cot):
            if la_cot_mua(cot):
                Y[:, j] = np.clip(Y[:, j], 0, None)
        return Y


def du_doan_cac_mo_hinh(mo_hinh, df_tr, ngay):
    """Dự đoán cho các ngày bằng mô hình MLP và 4 mô hình cơ sở (huấn luyện trên df_tr)."""
    cac_cot = mo_hinh.cac_cot
    khi_hau = KhiHau(cac_cot)
    khi_hau.huan_luyen(df_tr)
    mle = HoiQuyTuyenTinh(cac_cot, mo_hinh.so_hoa_ba)
    mle.huan_luyen(df_tr)
    map_ = HoiQuyTuyenTinh(cac_cot, mo_hinh.so_hoa_ba, he_so_lambda=1.0)
    map_.huan_luyen(df_tr)
    so_ngay = len(np.atleast_1d(ngay))
    return {'trung_binh': np.tile(df_tr[cac_cot].mean().to_numpy(float), (so_ngay, 1)),
            'khi_hau': khi_hau.du_doan(ngay),
            'mle': mle.du_doan(ngay),
            'map': map_.du_doan(ngay),
            'mlp': mo_hinh.du_doan(ngay)}


def bang_chi_so(df_thuc, Y_du_doan, cac_cot):
    Y = df_thuc[cac_cot].to_numpy(float)
    return pd.DataFrame({'MAE': [mae(Y[:, j], Y_du_doan[:, j]) for j in range(len(cac_cot))],
                         'RMSE': [rmse(Y[:, j], Y_du_doan[:, j]) for j in range(len(cac_cot))],
                         'R2': [r2(Y[:, j], Y_du_doan[:, j]) for j in range(len(cac_cot))]}, index=cac_cot)
