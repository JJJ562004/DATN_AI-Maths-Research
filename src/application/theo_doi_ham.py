import importlib
import inspect 
import sys

import pandas as pd
import streamlit as st

MODULES = [
    'src.script_from_scratch.calculus_modules.calculus',
    'src.script_from_scratch.calculus_modules.optimizers',
    'src.script_from_scratch.linear_algebra_modules.linear_algebra',
    'src.script_from_scratch.probability_modules.probability',
    'src.script_from_scratch.statistic_modules.statistic',
]

VAI_TRO = {
    'sigmoid': 'Hàm kích hoạt sigmoid',
    'daoham_sigmoid': 'Đạo hàm sigmoid (lan truyền ngược)',
    'relu': 'Hàm kích hoạt ReLU',
    'daoham_relu': 'Đạo hàm ReLU (lan truyền ngược)',
    'tanh': 'Hàm kích hoạt tanh',
    'daoham_tanh': 'Đạo hàm tanh (lan truyền ngược)',
    'softmax': 'Đổi logits thành xác suất',
    'daoham_softmax': 'Đạo hàm softmax',
    'MSELoss.chay_xuoi': 'Hàm mất mát MSE',
    'MSELoss.chay_nguoc': 'Gradient của MSE theo đầu ra',
    'tinh_gradient_theo_so_hoc': 'Gradient số học (kiểm tra gradient)',
    'DodocGradient.cap_nhat': 'Cập nhật trọng số bằng Gradient Descent',
    'SGD.cap_nhat': 'Cập nhật trọng số bằng SGD',
    'SGDMomentum.cap_nhat': 'Cập nhật trọng số có quán tính: v = γv + α∇L, W = W - v',
    'XacSuat.ma_tran_hiep_phuong_sai': 'Ma trận hiệp phương sai (tìm các trục chính của PCA)',
    'ThongKeMoTa.chuan_hoa_z_score': 'Chuẩn hoá z-score, trả về (Z, μ, σ)',
    'UocLuongThamSoAI.uoc_luong_mle_hoi_quy': 'Hồi quy tuyến tính theo MLE: w = (XᵀX)⁻¹Xᵀy',
    'UocLuongThamSoAI.uoc_luong_map_hoi_quy': 'Hồi quy Ridge theo MAP: w = (XᵀX + λI)⁻¹Xᵀy',
    'UocLuongThamSoAI.chia_k_fold': 'Chia k-fold',
    'DaiSoTuyenTinh.chuyen_vi_ma_tran': 'Chuyển vị ma trận',
    'DaiSoTuyenTinh.nhan_hai_ma_tran': 'Nhân hai ma trận',
    'DaiSoTuyenTinh.nghich_dao_ma_tran': 'Nghịch đảo ma trận (khử Gauss)',
    'DaiSoTuyenTinh.khu_gauss': 'Khử Gauss-Jordan',
    'DaiSoTuyenTinh.dinh_thuc_ma_tran': 'Định thức ma trận',
    'DaiSoTuyenTinh.hang_ma_tran': 'Hạng ma trận',
    'DaiSoTuyenTinh.svd_loai_bo': 'SVD rút gọn về hạng k',
    'DaiSoTuyenTinh.giam_chieu_pca_voi_svd': 'Giảm chiều PCA bằng SVD',
}

def nhan_tep(duong_dan):
    return duong_dan.replace('\\', '/').split('script_from_scratch/')[-1]

class TheoDoiHam:
    def __init__(self):
        self.dem = {}
        self.ma = {}
        self.cu = None
        self.dang_ghi = False
        
    def ghi(self, frame, su_kien, arg):
        if su_kien != 'call':
            return
        code = frame.f_code
        khoa = self.ma.get(code, 0)
        if khoa == 0:
            duong_dan = code.co_filename.replace('\\', '/')
            ten = getattr(code, 'co_qualname', code.co_name)
            if 'script_from_scratch/' in duong_dan and '<' not in ten and not ten.endswith('__init__'):
                khoa = (nhan_tep(duong_dan), ten)
            else:
                khoa = None
            self.ma[code] = khoa
        if khoa is not None:
            self.dem[khoa] = self.dem.get(khoa, 0) + 1
    
    def bat_dau(self):
        self.dem = {}
        if not self.dang_ghi:
            sys.settrace(self.ghi)
            self.dang_ghi = True
        sys.setprofile(self.ghi)
        
    def dung(self):
        if self.dang_ghi:
            sys.settrace(self.cu)
            sys.setprofile(None)
            self.dang_ghi = False
    
    def ket_thuc(self):
        self.dung()
        return [{'Tệp': tep, 'Hàm / lớp': ten, 'Số lần gọi': n, 'Vai trò': VAI_TRO.get(ten, '')}
                for (tep, ten), n in sorted(self.dem.items())]
        
def liet_ke_thu_vien():
    tat_ca = set()
    for ten_module in MODULES:
        mod = importlib.import_module(ten_module)
        tep = nhan_tep(mod.__file__)
        for ten, doi_tuong in vars(mod).items():
            if inspect.isfunction(doi_tuong) and doi_tuong.__module__ == mod.__name__:
                tat_ca.add((tep, ten))
            elif inspect.isclass(doi_tuong) and doi_tuong.__module__ == mod.__name__:
                for thuoc_tinh, gia_tri in vars(doi_tuong).items():
                    if thuoc_tinh.startswith('__'):
                        continue
                    if isinstance(gia_tri, (staticmethod, classmethod)) or inspect.isfunction(gia_tri):
                        tat_ca.add((tep, f'{ten}.{thuoc_tinh}'))
    return tat_ca
    
def hien_thi_ham_da_dung(bang, ghi_chu='', tieu_de='Hàm tự viết đã dùng', long_nhau=False):
    if bang is None:
        return
    if long_nhau:
        st.markdown(f'**{tieu_de}**')
        st.dataframe(pd.DataFrame(bang)) if bang else st.write('Không gọi hàm nào của thư viện tự viết.')
        return
    with st.expander(tieu_de):
        if bang:
            st.dataframe(pd.DataFrame(bang))
        else:
            st.write('Không gọi hàm nào của thư viện tự viết.')


def hien_thi_tong_hop(ham_theo_giai_doan, ten_giai_doan):
    gop = {}
    for ma, bang in ham_theo_giai_doan.items():
        for dong in bang or []:
            khoa = (dong['Tệp'], dong['Hàm / lớp'])
            muc = gop.setdefault(khoa, {'Số lần gọi': 0, 'Giai đoạn': [], 'Vai trò': dong['Vai trò']})
            muc['Số lần gọi'] += dong['Số lần gọi']
            muc['Giai đoạn'].append(ten_giai_doan.get(ma, ma))
    tat_ca = liet_ke_thu_vien()
    with st.expander(f'Chi tiết: thư viện tự viết đã dùng trong cả quy trình ({len(set(gop) & tat_ca)}/{len(tat_ca)} hàm)'):
        if not gop:
            st.write('Chưa ghi nhận hàm nào.')
            return
        st.dataframe(pd.DataFrame([{'Tệp': t, 'Hàm / lớp': h, 'Tổng số lần gọi': m['Số lần gọi'],
                                    'Dùng ở': ', '.join(m['Giai đoạn']), 'Vai trò': m['Vai trò']}
                                for (t, h), m in sorted(gop.items())]))
        chua_dung = sorted(tat_ca - set(gop))
        if chua_dung:
            st.write('Các hàm chưa được gọi:')
            st.dataframe(pd.DataFrame(chua_dung, columns=['Tệp', 'Hàm / lớp']))