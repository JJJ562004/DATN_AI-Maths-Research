import sys
from pathlib import Path

import numpy as np

from src.script_from_scratch.linear_algebra_modules.linear_algebra import DaiSoTuyenTinh as dstt_custom

class ThongKeMoTa:
    @staticmethod
    def trung_binh(du_lieu, truc=0):
        return np.sum(du_lieu, axis=truc) / du_lieu.shape[truc]
    
    @staticmethod
    def phuong_sai(du_lieu, hieu_chinh_bessel=True, truc=0):
        """
        Tính phương sai của dữ liệu
        du_lieu: mảng numpy
        hieu_chinh_bessel: nếu True, sử dụng hiệu chỉnh Bessel (n-1) mẫu số, giúp triệt tiêu sai số
        truc: trục tính toán
        """
        muy = ThongKeMoTa.trung_binh(du_lieu, truc=truc)
        do_lech = du_lieu - muy
        so_luong = du_lieu.shape[truc]
        mau_so = so_luong - 1 if hieu_chinh_bessel and so_luong > 1 else so_luong
        return np.sum(do_lech ** 2, axis=truc) / mau_so
    
    @staticmethod
    def do_lech_chuan(du_lieu, hieu_chinh_bessel=True, truc=0):
        """
        Tính độ lệch chuẩn của dữ liệu
        """
        return np.sqrt(ThongKeMoTa.phuong_sai(du_lieu, hieu_chinh_bessel=hieu_chinh_bessel, truc=truc))
    
    @staticmethod
    def hiep_phuong_sai(x, y, hieu_chinh_bessel=True):
        """Đo lường mối quan hệ tuyến tính giữa hai biến x và y bằng cách tính hiệp phương sai. 
        Nếu Cov(x, y) > 0, x và y có xu hướng tăng cùng nhau, 
        nếu Cov(x, y) < 0, x và y có xu hướng giảm cùng nhau, 
        nếu Cov(x, y) = 0, x và y không có mối quan hệ tuyến tính"""
        muy_x = ThongKeMoTa.trung_binh(x)
        muy_y = ThongKeMoTa.trung_binh(y)
        so_luong = len(x)
        mau_so = ((so_luong - 1) if hieu_chinh_bessel and so_luong > 1 else so_luong)
        return np.sum((x - muy_x) * (y - muy_y)) / mau_so

    @staticmethod
    def ma_tran_hiep_phuong_sai(X, hieu_chinh_bessel=True):
        """Tính ma trận hiệp phương sai của một ma trận dữ liệu X."""
        so_luong_mau = X.shape[0]
        X_da_tru_trung_binh = X - np.mean(X, axis=0)
        mau_so = ((so_luong_mau - 1) if hieu_chinh_bessel and so_luong_mau > 1 else so_luong_mau)
        return (dstt_custom.chuyen_vi_ma_tran(X_da_tru_trung_binh) @ X_da_tru_trung_binh) / mau_so
    
    @staticmethod
    def chuan_hoa_z_score(X, hieu_chinh_bessel=True):
        muy = np.mean(X, axis=0)
        sigma = np.std(X, axis=0, ddof=1 if hieu_chinh_bessel else 0)
        sigma[sigma==0] = 1e-8
        return (X - muy) / sigma, muy, sigma

class PhanPhoiGaussian:
    @staticmethod
    def mat_do_1d(x, mu, sigma):
        #Tính mật độ xác suất của một điểm dữ liệu x khi biết trung bình muy và độ lệch chuẩn sigma
        he_so = 1.0 / np.sqrt(2 * np.pi * (sigma ** 2))
        mu_so = np.exp(-((x-mu)**2) / (2 * (sigma**2)))
        return he_so * mu_so
    @staticmethod
    def mat_do_da_bien(X, mu, ma_tran_sigma):
        #khi dữ liệu có nhiều đặc trưng và có sự tương quan, sử dụng ma trận hiệp phương sai
        so_chieu = X.shape[1]
        X_lech = X-mu
        dinh_thuc = dstt_custom.dinh_thuc_ma_tran(ma_tran_sigma)
        nghich_dao_sigma = dstt_custom.nghich_dao_ma_tran(ma_tran_sigma)
        he_so = 1.0 / np.sqrt(((2*np.pi) ** so_chieu) * dinh_thuc)
        #khoảng cách mahalanobis đo lường khoảng cách từ điểm dữ liệu đến trung tâm muy nhưng bị bóp méo bởi ma trận hiệp phương sai để ưu tiên hướng dữ liệu phân tán mạnh
        khoang_cach_mahala = np.sum(dstt_custom.nhan_hai_ma_tran(X_lech, nghich_dao_sigma) * X_lech, axis=1) 
        return he_so * np.exp(-0.5*khoang_cach_mahala)
    
class UocLuongThamSoAI:
    @staticmethod 
    def sai_so_binh_phuong_trung_binh(y_thuc_te, y_du_doan):
        return np.mean((y_thuc_te - y_du_doan) ** 2)
    @staticmethod
    def uoc_luong_mle_hoi_quy(X, y):
        return dstt_custom.nghich_dao_ma_tran(dstt_custom.chuyen_vi_ma_tran(X) @ X) @ dstt_custom.chuyen_vi_ma_tran(X) @ y
    @staticmethod
    def uoc_luong_map_hoi_quy(X, y, he_so_lambda):
        so_dac_trung = X.shape[1]
        ma_tran_don_vi = np.eye(so_dac_trung)
        return (dstt_custom.nghich_dao_ma_tran(dstt_custom.chuyen_vi_ma_tran(X) @ X + he_so_lambda * ma_tran_don_vi) @ dstt_custom.chuyen_vi_ma_tran(X) @ y)
    
    @staticmethod
    def chia_k_fold(so_luong_mau, k_folds=5, xao_tron=True):
        chi_so = np.arange(so_luong_mau)
        if xao_tron:
            np.random.shuffle(chi_so)
        cac_fold = np.array_split(chi_so, k_folds)
        danh_sach_chia = []
        for i in range(k_folds):
            chi_so_kiem_thu = cac_fold[i]
            chi_so_huan_luyen = np.hstack(
                [cac_fold[j] for j in range(k_folds) if j != i]
            )
            danh_sach_chia.append((chi_so_huan_luyen, chi_so_kiem_thu))
        return danh_sach_chia