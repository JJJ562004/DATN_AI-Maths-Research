import datetime
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

from src.application.giao_dien_chung import ViecNen, bat_dau_viec, hero, hien_thi_tien_trinh, nhom_thong_so,nut_dieu_khien, o_chon, o_chu, o_ngay, o_nhieu_chon, o_so, o_tich
from src.application.giao_dien_mo_hinh_mnist import ly_thuyet, thong_ke
from src.application.giai_thich import SO_BUOC_PHAT_LAI, chon_dong, giai_thich_epoch, hien_thi_buoc_cap_nhat, hien_thi_no_ron, hien_thi_thong_tin_mo_hinh, muc_chi_tiet, muc_giai_thich, muc_ket_qua
from src.application.luu_tai_mo_hinh import dong_goi, mo_goi_tai_len, mo_goi_tin_cay, tu_dong_tai_ve
from src.application.theo_doi_ham import TheoDoiHam, hien_thi_ham_da_dung, hien_thi_tong_hop
from src.core.du_lieu_thoi_tiet import CAC_COT_MAC_DINH, THANH_PHO, chia_theo_thoi_gian, doc_csv, lam_sach,ten_hien_thi, tai_open_meteo, tao_du_lieu_mo_phong
from src.core.mo_hinh_mnist import LopDense, MoHinhTuanTu
from src.core.mo_hinh_thoi_tiet import KhiHau, MoHinhThoiTiet, TEN_MO_HINH, bang_chi_so, du_doan_cac_mo_hinh
from src.script_from_scratch.calculus_modules.calculus import MSELoss
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum

DUONG_DAN_LUU = 'models/mo_hinh_thoi_tiet.pkl'
KHOA = 'kq_thoi_tiet'
TEN_GIAI_DOAN = {'b1': 'Giai đoạn 1', 'b2': 'Giai đoạn 2', 'b3': 'Giai đoạn 3', 'b4': 'Giai đoạn 4',
                 'b5': 'Giai đoạn 5', 'b6': 'Giai đoạn 6'}
NGUON = {'open_meteo': 'Open-Meteo (tải tự động, cần mạng)',
         'csv': 'Tải file CSV lên',
         'mo_phong': 'Dữ liệu mô phỏng (chỉ để thử giao diện, không phải dữ liệu thật)'}

# ----------------------------------------------------------------------------- hàm phụ trợ
def ngay_ngan(d):
    return f'{d.year}/{d.month}/{d.day}'
# ----------------------------------------------------------------------------- tab huấn luyện (mục C)
def luu_mo_hinh(mo_hinh, du_lieu, thong_tin, duong_dan=DUONG_DAN_LUU):
    import os
    thu_muc = os.path.dirname(duong_dan)
    if thu_muc:
        os.makedirs(thu_muc, exist_ok=True)
    with open(duong_dan, 'wb') as f:
        pickle.dump({'mo_hinh': mo_hinh, 'du_lieu': du_lieu, 'thong_tin': thong_tin}, f)


def tai_mo_hinh(duong_dan=DUONG_DAN_LUU):
    with open(duong_dan, 'rb') as f:
        return mo_goi_tin_cay(f.read())
    
def doc_cau_hinh():
    hom_nay = datetime.date.today()
    nhom_thong_so('Dữ liệu')
    nguon = o_chon('Nguồn dữ liệu', list(NGUON), 'tt_nguon', 'open_meteo', format_func=lambda k: NGUON[k])
    thanh_pho = o_chon('Địa điểm', list(THANH_PHO), 'tt_thanh_pho', list(THANH_PHO)[0])
    tu_ngay = o_ngay('Từ ngày', 'tt_tu_ngay', datetime.date(2015, 1, 1), min_value=datetime.date(1990, 1, 1),
                     max_value=hom_nay)
    den_ngay = o_ngay('Đến ngày', 'tt_den_ngay', hom_nay - datetime.timedelta(days=7),
                      min_value=datetime.date(1990, 1, 1), max_value=hom_nay)
    tep = None
    if nguon == 'csv':
        tep = st.file_uploader('File CSV (cột ngày tên time/date/ngay; các cột còn lại là số liệu thời tiết)',
                               type=['csv'], key='tt_csv')
    nhom_thong_so('Kiến trúc mạng')
    lop_an = o_chu('Các lớp ẩn, cách nhau bằng dấu phẩy', 'tt_lop_an', '32,16')
    kich_hoat = o_chon('Hàm kích hoạt của lớp ẩn', ['tanh', 'relu', 'sigmoid'], 'tt_kich_hoat', 'tanh')
    so_hoa_ba = o_so('Số bậc hoà ba (sin/cos) của đặc trưng ngày', 'tt_hoa_ba', 3, min_value=1, max_value=6, step=1)
    nhom_thong_so('Tinh chỉnh tốc độ học')
    ds_lr = o_nhieu_chon('Các tốc độ học để thử', [0.001, 0.003, 0.01, 0.03, 0.1], 'tt_lr', [0.003, 0.01, 0.03])
    epoch_tc = o_so('Số epoch cho mỗi lần thử', 'tt_epoch_tc', 20, min_value=1, max_value=100, step=1)
    nhom_thong_so('Huấn luyện cuối')
    epoch = o_so('Số epoch', 'tt_epoch', 100, min_value=1, max_value=500, step=10)
    batch = o_chon('Kích thước mini-batch', [16, 32, 64, 128], 'tt_batch', 32)
    momentum = o_so('Lực quán tính (momentum)', 'tt_momentum', 0.9, min_value=0.0, max_value=0.99, step=0.05)
    luu = o_tich('Tự tải mô hình về máy sau khi huấn luyện', 'tt_luu', True)
    # dung_som = o_tich('Dừng sớm: cuối huấn luyện khôi phục trọng số ở epoch có loss kiểm định thấp nhất', 'hl_dung_som', True)
    # kien_nhan = o_so('Dừng hẳn nếu từng ấy epoch liền không có loss kiểm định tốt hơn', 'hl_kien_nhan', 5, min_value=0, max_value=20, step=1)
    # he_so_l2 = o_so('Hệ số điều chuẩn L2 (0 để tắt)', 'hl_he_so_l2', 0.0, min_value=0.0, max_value=0.003, step=0.0001, format='%.4f')
        
    try:
        ds_lop_an = [int(s) for s in lop_an.split(',') if s.strip()]
        if not ds_lop_an or min(ds_lop_an) <= 0:
            raise ValueError
    except ValueError:
        st.error('Các lớp ẩn phải là số nguyên dương, ví dụ 32,16')
        return None
    if not ds_lr:
        st.error('Hãy chọn ít nhất một tốc độ học để tinh chỉnh')
        return None
    if nguon == 'open_meteo' and tu_ngay >= den_ngay:
        st.error('"Từ ngày" phải nhỏ hơn "Đến ngày"')
        return None
    return {'nguon': nguon, 'thanh_pho': thanh_pho, 'tu_ngay': tu_ngay, 'den_ngay': den_ngay, 'tep': tep,
            'lop_an': ds_lop_an, 'kich_hoat': kich_hoat, 'so_hoa_ba': int(so_hoa_ba), 'ds_lr': sorted(ds_lr),
            'epoch_tc': int(epoch_tc), 'epoch': int(epoch), 'batch': int(batch), 'momentum': float(momentum),
            'luu': luu}


def nap_du_lieu(cau_hinh):
    nguon = cau_hinh['nguon']
    if nguon == 'mo_phong':
        return tao_du_lieu_mo_phong(), 'Dữ liệu MÔ PHỎNG (không phải dữ liệu thật)'
    if nguon == 'csv':
        if cau_hinh['tep'] is None:
            raise ValueError('Chưa chọn file CSV')
        return doc_csv(cau_hinh['tep']), 'File CSV do người dùng tải lên'
    vi_do, kinh_do = THANH_PHO[cau_hinh['thanh_pho']]
    df, duong_dan = tai_open_meteo(vi_do, kinh_do, cau_hinh['tu_ngay'], cau_hinh['den_ngay'])
    return df, f"Open-Meteo, {cau_hinh['thanh_pho']} (đã lưu tại {duong_dan})"


def bang_epoch(lich_su):
    so_lop = len(lich_su['chuan_grad'][0])
    du_lieu = {'Epoch': list(range(1, len(lich_su['loss']) + 1)),
               'Loss huấn luyện': lich_su['loss'], 'Loss kiểm định': lich_su['val_loss'],
               'Thời gian (s)': lich_su['thoi_gian']}
    for j in range(so_lop):
        du_lieu[f'‖∇W{j + 1}‖'] = [g[j] for g in lich_su['chuan_grad']]
    for j in range(so_lop):
        du_lieu[f'‖W{j + 1}‖'] = [w[j] for w in lich_su['chuan_trong_so']]
    return pd.DataFrame(du_lieu)


def tao_mang_thoi_tiet(so_dau_vao, cau_hinh, so_dau_ra, tocdohoc):
    mang = MoHinhTuanTu(so_dau_vao, seed=0)
    for so_no_ron in cau_hinh['lop_an']:
        mang.them(LopDense(so_no_ron, cau_hinh['kich_hoat']))
    mang.them(LopDense(so_dau_ra))
    mang.bien_dich(MSELoss, SGDMomentum(tocdohoc=tocdohoc, lucquantinh=cau_hinh['momentum']))
    return mang


def giai_thich_dac_trung(kq):
    ch, b2 = kq['mo_hinh'].chuan_hoa, kq['b2']
    ngay = st.date_input('Ngày', value=datetime.date(2023, 7, 15), key='tt_gt_ngay')
    d = pd.Timestamp(ngay).dayofyear
    goc = 2 * np.pi * (d - 1) / 365.25
    st.latex(rf"\theta=\frac{{2\pi(d-1)}}{{365.25}}=\frac{{2\pi({d}-1)}}{{365.25}}={goc:.4f}")
    hang = []
    for k, ten in enumerate(b2['ten_dac_trung']):
        bac = k // 2 + 1
        tho = np.sin(bac * goc) if ten.startswith('sin') else np.cos(bac * goc)
        hang.append({'Đặc trưng': ten, 'Công thức': f'{ten[:3]}({bac}·θ)', 'Giá trị gốc': tho, 'μ': ch.mu_x[k],
                     'σ': ch.sigma_x[k], 'z = (x-μ)/σ': (tho - ch.mu_x[k]) / ch.sigma_x[k]})
    st.dataframe(pd.DataFrame(hang))


def giai_thich_muc_tieu(kq, dong):
    ch, b2 = kq['mo_hinh'].chuan_hoa, kq['b2']
    j = dong
    ten = ten_hien_thi(kq['cac_cot'][j])
    tb, sd = float(b2['bang_muc_tieu']['Trung bình gốc'][j]), float(b2['bang_muc_tieu']['Độ lệch chuẩn gốc'][j])
    st.markdown(f'**{ten}**: lấy giá trị thật y = {tb:.2f} (trung bình) làm ví dụ')
    if j in ch.cot_log:
        y1 = float(np.log1p(max(tb, 0)))
        st.latex(rf"y'=\ln(1+y)=\ln(1+{tb:.3f})={y1:.4f}")
    else:
        y1 = tb
        st.write('Cột này không lấy log, giữ nguyên y.')
    mu, sigma = float(ch.mu_y[j]), float(ch.sigma_y[j])
    st.latex(rf"z=\frac{{y'-\mu}}{{\sigma}}=\frac{{{y1:.4f}-{mu:.4f}}}{{{sigma:.4f}}}={(y1 - mu) / sigma:.4f}")


def giai_thich_chi_so(kq, dong):
    b5 = kq['b5']
    j = dong
    y, yd = b5['Y_test'][:, j], b5['du_doan']['mlp'][:, j]
    n = len(y)
    sse = float(((y - yd) ** 2).sum())
    sae = float(np.abs(y - yd).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    st.markdown(f'**{ten_hien_thi(kq["cac_cot"][j])}** trên {n} ngày kiểm thử')
    st.latex(rf"MAE=\frac{{\sum|y-\hat y|}}{{N}}=\frac{{{sae:.2f}}}{{{n}}}={sae / n:.4f}")
    st.latex(rf"RMSE=\sqrt{{\frac{{SSE}}{{N}}}}=\sqrt{{\frac{{{sse:.2f}}}{{{n}}}}}={np.sqrt(sse / n):.4f}")
    st.latex(rf"R^2=1-\frac{{SSE}}{{SST}}=1-\frac{{{sse:.2f}}}{{{sst:.2f}}}={1 - sse / max(sst, 1e-12):.4f}")


def giai_thich_ngay_te_nhat(kq, dong):
    b5 = kq['b5']
    hang = b5['te_nhat'].iloc[dong]
    ngay = pd.Timestamp(hang['Ngày'])
    mo_hinh = kq['mo_hinh']
    st.markdown(f'**Ngày {ngay.date()}**: mạng tính ra dự đoán như thế nào')
    hien_thi_chi_tiet(mo_hinh, ngay, 'tt_te_nhat')


def chay_quy_trinh(cau_hinh, viec=None):
    # viec: ViecNen nhận tiến độ; chạy đồng bộ khi không truyền (dùng cho kiểm thử)
    td = TheoDoiHam()
    try:
        return chay_cac_giai_doan(cau_hinh, td, viec or ViecNen('thoi_tiet'))
    finally:
        td.dung()


def chay_cac_giai_doan(cau_hinh, td, viec):
    kq = {'cau_hinh': cau_hinh, 'ham': {}}
    tien_do, trang_thai, live = viec.bao_tien_do, viec.bao_trang_thai, viec.bao_live
    dang_chay = {'mo_hinh': None, 'nhan': '', 'so_epoch': 1}
    tong_epoch = len(cau_hinh['ds_lr']) * cau_hinh['epoch_tc'] + cau_hinh['epoch']
    da_xong = [0]

    def cap_nhat(epoch, lich_su):
        da_xong[0] += 1
        tien_do.progress(min(da_xong[0] / tong_epoch, 1.0))
        m = dang_chay['mo_hinh']
        if m is not None and getattr(m, 'mang', None) is not None:
            live.cap_nhat(lich_su, m.mang.cac_lop, dang_chay['nhan'], dang_chay['so_epoch'])

    # ---- 1. dữ liệu
    td.bat_dau()
    trang_thai.info('Bước 1/6: nạp, làm sạch và chia dữ liệu theo thời gian...')
    df, noi_dung = nap_du_lieu(cau_hinh)
    cac_cot = [c for c in CAC_COT_MAC_DINH if c in df.columns]
    if not cac_cot:
        cac_cot = [c for c in df.columns if c != 'time' and pd.api.types.is_numeric_dtype(df[c])]
    if not cac_cot:
        raise ValueError('Không có cột số liệu nào ngoài cột ngày')
    df, so_dong_bo = lam_sach(df, cac_cot)
    if len(df) < 365:
        raise ValueError(f'Chỉ có {len(df)} ngày dữ liệu, cần ít nhất 365 ngày (1 năm) để học chu kỳ mùa')
    df_tr, df_val, df_test = chia_theo_thoi_gian(df)
    kq['df'], kq['df_tr'], kq['cac_cot'], kq['noi_dung'] = df, df_tr, cac_cot, noi_dung
    kq['b1'] = {
        'so_dong_bo': so_dong_bo,
        'bang_tap': pd.DataFrame({'Tập': ['Huấn luyện', 'Tinh chỉnh', 'Kiểm thử'],
                                  'Số ngày': [len(df_tr), len(df_val), len(df_test)],
                                  'Từ ngày': [str(d.time.min().date()) for d in (df_tr, df_val, df_test)],
                                  'Đến ngày': [str(d.time.max().date()) for d in (df_tr, df_val, df_test)],
                                  'Dùng để': ['Học trọng số', 'Chọn siêu tham số, theo dõi quá khớp',
                                              'Đánh giá cuối cùng (chỉ dùng một lần)']}),
        'thong_ke': df[cac_cot].describe().T.rename(index=ten_hien_thi),
    }

    kq['ham']['b1'] = td.ket_thuc()

    # ---- 2. xử lí dữ liệu (chuẩn hoá chỉ học trên tập huấn luyện)
    td.bat_dau()
    trang_thai.info('Bước 2/6: tạo đặc trưng từ ngày và chuẩn hoá...')
    thu = MoHinhThoiTiet(cac_cot, so_hoa_ba=cau_hinh['so_hoa_ba'])
    X_tr, Y_tr = thu.chuan_hoa.fit_transform(df_tr)
    ch = thu.chuan_hoa
    ten_dt = ch.ten_dac_trung
    mot_nam = pd.date_range('2023-01-01', '2023-12-31')
    X_nam = ch.bien_doi_x(mot_nam)
    Y_tho = df_tr[cac_cot].to_numpy(float)
    Y_log = ch.muc_tieu_sau_log(df_tr)
    kich = min(cau_hinh['batch'], len(X_tr))
    so_buoc = max(1, min(SO_BUOC_PHAT_LAI, len(X_tr) // kich))
    thu_tu_dau = np.random.default_rng(0).permutation(len(X_tr))[:so_buoc * kich]
    kq['phat_lai'] = {'X': X_tr[thu_tu_dau], 'y': Y_tr[thu_tu_dau], 'kich_thuoc': kich, 'so_buoc': so_buoc,
                      'so_dau_vao': X_tr.shape[1]}
    kq['b2'] = {
        'ten_dac_trung': ten_dt,
        'bang_dac_trung': pd.DataFrame([thong_ke('Đặc trưng sau z-score', X_tr)]),
        'bang_muc_tieu': pd.DataFrame({
            'Đại lượng': [ten_hien_thi(c) for c in cac_cot],
            'Trung bình gốc': Y_tho.mean(axis=0), 'Độ lệch chuẩn gốc': Y_tho.std(axis=0),
            'Có log(1+x)': ['Có' if j in ch.cot_log else 'Không' for j in range(len(cac_cot))],
            'μ dùng chuẩn hoá': ch.mu_y, 'σ dùng chuẩn hoá': ch.sigma_y,
            'Trung bình sau chuẩn hoá': Y_tr.mean(axis=0), 'Độ lệch chuẩn sau chuẩn hoá': Y_tr.std(axis=0)}),
        'bang_mu_sigma_x': pd.DataFrame({'Đặc trưng': ten_dt, 'μ': ch.mu_x, 'σ': ch.sigma_x}),
        'dac_trung_nam': pd.DataFrame(X_nam, columns=ten_dt, index=range(1, len(mot_nam) + 1)),
        'lech_truoc': [float(pd.Series(Y_tho[:, j]).skew()) for j in range(len(cac_cot))],
        'lech_sau': [float(pd.Series(Y_log[:, j]).skew()) for j in range(len(cac_cot))],
    }

    kq['ham']['b2'] = td.ket_thuc()

    # ---- 3. tinh chỉnh tốc độ học
    td.bat_dau()
    trang_thai.info('Bước 3/6: tinh chỉnh tốc độ học trên tập tinh chỉnh...')
    hang, duong_cong = [], {}
    for lr in cau_hinh['ds_lr']:
        m = MoHinhThoiTiet(cac_cot, tuple(cau_hinh['lop_an']), cau_hinh['kich_hoat'], lr,
                           cau_hinh['momentum'], cau_hinh['so_hoa_ba'])
        dang_chay.update(mo_hinh=m, nhan=f'Tinh chỉnh lr={lr}', so_epoch=cau_hinh['epoch_tc'])
        ls = m.huan_luyen(df_tr, df_val, cau_hinh['epoch_tc'], cau_hinh['batch'], cap_nhat)
        duong_cong[f'lr={lr}'] = ls['val_loss']
        hang.append({'Tốc độ học': lr, 'Loss huấn luyện cuối': ls['loss'][-1],
                     'Loss kiểm định cuối': ls['val_loss'][-1],
                     'Loss kiểm định nhỏ nhất': min(ls['val_loss'])})
    bang_tc = pd.DataFrame(hang)
    lr_tot = float(bang_tc.loc[bang_tc['Loss kiểm định cuối'].idxmin(), 'Tốc độ học'])
    kq['b3'] = {'bang': bang_tc, 'duong_cong': pd.DataFrame(duong_cong, index=range(1, cau_hinh['epoch_tc'] + 1)),
                'lr_tot': lr_tot}

    kq['ham']['b3'] = td.ket_thuc()

    # ---- 4. huấn luyện
    td.bat_dau()
    trang_thai.info(f'Bước 4/6: huấn luyện mô hình cuối với tốc độ học {lr_tot}...')
    mo_hinh = MoHinhThoiTiet(cac_cot, tuple(cau_hinh['lop_an']), cau_hinh['kich_hoat'], lr_tot,
                             cau_hinh['momentum'], cau_hinh['so_hoa_ba'])
    dang_chay.update(mo_hinh=mo_hinh, nhan='Huấn luyện cuối', so_epoch=cau_hinh['epoch'])
    ls = mo_hinh.huan_luyen(df_tr, df_val, cau_hinh['epoch'], cau_hinh['batch'], cap_nhat)
    live.xoa()
    dang_chay['mo_hinh'] = None
    mang = mo_hinh.mang
    mang.tinh_gradient(X_tr[:cau_hinh['batch']], Y_tr[:cau_hinh['batch']])
    thamso, grads = mang.lay_tham_so()
    grad_cuoi = pd.DataFrame([{'Tham số': t, 'Kích thước': str(thamso[t].shape),
                               '‖giá trị‖': float(np.linalg.norm(thamso[t])),
                               '‖gradient‖': float(np.linalg.norm(grads[t])),
                               'Gradient nhỏ nhất': float(grads[t].min()),
                               'Gradient lớn nhất': float(grads[t].max())} for t in thamso])
    so_tham_so = sum(lop.W.size + lop.b.size for lop in mang.cac_lop)
    kq['b4'] = {'bang_epoch': bang_epoch(ls), 'grad_cuoi': grad_cuoi, 'so_tham_so': so_tham_so,
                'cau_truc': ' → '.join(['Đầu vào ' + str(X_tr.shape[1])] +
                                       [f'Dense({lop.so_no_ron}, {lop.kich_hoat})' for lop in mang.cac_lop])}

    kq['ham']['b4'] = td.ket_thuc()

    # ---- 5. đánh giá trên tập kiểm thử
    td.bat_dau()
    trang_thai.info('Bước 5/6: đánh giá trên tập kiểm thử và so sánh với các mô hình cơ sở...')
    du_doan = du_doan_cac_mo_hinh(mo_hinh, df_tr, df_test['time'])
    Y_test = df_test[cac_cot].to_numpy(float)
    rmse_bang = pd.DataFrame({TEN_MO_HINH[k]: bang_chi_so(df_test, v, cac_cot)['RMSE']
                              for k, v in du_doan.items()}).T
    rmse_bang.columns = [ten_hien_thi(c) for c in cac_cot]
    chi_tiet = bang_chi_so(df_test, du_doan['mlp'], cac_cot)
    chi_tiet.index = [ten_hien_thi(c) for c in cac_cot]
    chuan = rmse_bang.loc[TEN_MO_HINH['trung_binh']]
    sai_so = np.abs(Y_test - du_doan['mlp'])
    theo_thang = pd.DataFrame(sai_so, columns=[ten_hien_thi(c) for c in cac_cot],
                              index=df_test['time'].dt.month.to_numpy()).groupby(level=0).mean()
    sai_chuan = np.abs(Y_test - du_doan['mlp']) / np.maximum(Y_tho.std(axis=0), 1e-9)
    thu_tu_te = np.argsort(-sai_chuan.mean(axis=1))[:10]
    te_nhat = pd.DataFrame({'Ngày': [str(df_test['time'].iloc[i].date()) for i in thu_tu_te],
                            'Sai số trung bình (theo σ)': sai_chuan.mean(axis=1)[thu_tu_te]})
    kq['b5'] = {'te_nhat': te_nhat, 'chi_tiet': chi_tiet, 'rmse_bang': rmse_bang, 'rmse_chuan_hoa': rmse_bang / chuan,
                'du_doan': du_doan, 'ngay_test': df_test['time'].to_numpy(), 'Y_test': Y_test,
                'sai_so_theo_thang': theo_thang}
    kq['mo_hinh'], kq['lich_su'] = mo_hinh, ls

    kq['ham']['b5'] = td.ket_thuc()

    # ---- 6. triển khai
    td.bat_dau()
    trang_thai.info('Bước 6/6: lưu mô hình và kiểm tra nạp lại...')
    b6 = {'da_luu': False}
    if cau_hinh['luu']:
        thong_tin = {'nguon': noi_dung, 'tu_ngay': str(df.time.min().date()),
                     'den_ngay': str(df.time.max().date()), 'tocdohoc': lr_tot}
        tep_bytes = dong_goi({'mo_hinh': mo_hinh, 'du_lieu': df, 'thong_tin': thong_tin})
        lai = mo_goi_tin_cay(tep_bytes)['mo_hinh']
        ngay_thu = df_test['time'].iloc[:200]
        b6 = {'da_luu': True, 'tep': tep_bytes, 'ma': time.time(), 'kich_thuoc_kb': len(tep_bytes) / 1024,
              'sai_lech_lon_nhat': float(np.abs(lai.du_doan(ngay_thu) - mo_hinh.du_doan(ngay_thu)).max())}
    kq['b6'] = b6
    kq['ham']['b6'] = td.ket_thuc()
    tien_do.progress(1.0)
    trang_thai.success('Hoàn tất huấn luyện')
    return kq


def hien_thi_ket_qua(kq):
    cau_hinh, cac_cot = kq['cau_hinh'], kq['cac_cot']
    ten_cot = [ten_hien_thi(c) for c in cac_cot]
    b1, b2, b3, b4, b5, b6 = kq['b1'], kq['b2'], kq['b3'], kq['b4'], kq['b5'], kq['b6']
    ham = kq.get('ham', {})
    df = kq['df']

    cac_tab = st.tabs(['1 · Dữ liệu', '2 · Xử lí', '3 · Huấn luyện thử và tinh chỉnh', '4 · Huấn luyện bản cuối', '5 · Đánh giá', '6 · Triển khai'])
    with cac_tab[0]:
        muc_ket_qua(f"dữ liệu {len(df)} ngày chia thành 3 tập")
        if cau_hinh['nguon'] == 'mo_phong':
            st.warning('Dữ liệu mô phỏng, chỉ để thử giao diện.')
        st.dataframe(b1['bang_tap'])
        with muc_chi_tiet('thống kê mô tả từng đại lượng'):
            st.dataframe(b1['thong_ke'])
        with muc_chi_tiet('biểu đồ theo ngày và theo tháng'):
            chon = st.selectbox('Đại lượng để vẽ', cac_cot, key='tt_ve_cot', format_func=ten_hien_thi)
            cot1, cot2 = st.columns(2)
            with cot1:
                st.write('Chuỗi theo ngày, mỗi tập một màu')
                ve = pd.DataFrame({'Huấn luyện': np.nan, 'Tinh chỉnh': np.nan, 'Kiểm thử': np.nan}, index=df['time'])
                n_tr, n_val = int(b1['bang_tap']['Số ngày'][0]), int(b1['bang_tap']['Số ngày'][1])
                gia_tri = df[chon].to_numpy(float)
                ve.iloc[:n_tr, 0] = gia_tri[:n_tr]
                ve.iloc[n_tr:n_tr + n_val, 1] = gia_tri[n_tr:n_tr + n_val]
                ve.iloc[n_tr + n_val:, 2] = gia_tri[n_tr + n_val:]
                st.line_chart(ve)
            with cot2:
                st.write('Trung bình theo tháng')
                theo_thang = df.groupby(df['time'].dt.month)[chon].mean().to_frame(ten_hien_thi(chon))
                st.bar_chart(theo_thang, horizontal=True)
        ly_thuyet('Chuỗi thời gian chia theo thứ tự ngày để tập kiểm thử luôn nằm sau tập huấn luyện. '
                  'Mô hình tối thiểu hoá rủi ro thực nghiệm với hàm mất mát bình phương.',
                  r"R_{emp}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\big(y_n-f(x_n,\theta)\big)^2")
        hien_thi_ham_da_dung(ham.get('b1'))

    with cac_tab[1]:
        muc_ket_qua('đặc trưng của ngày và đại lượng cần dự đoán sau xử lí')
        st.line_chart(b2['dac_trung_nam'])
        st.dataframe(b2['bang_mu_sigma_x'])
        with muc_giai_thich('ngày được đổi thành đặc trưng sin/cos như thế nào'):
            giai_thich_dac_trung(kq)
        with muc_giai_thich('đại lượng cần dự đoán được chuẩn hoá như thế nào (bấm vào một dòng)'):
            dong_mt = chon_dong(b2['bang_muc_tieu'], 'tt_chon_muc_tieu', 'Bấm vào một đại lượng.')
            if dong_mt is not None:
                giai_thich_muc_tieu(kq, dong_mt)
        with muc_chi_tiet('độ lệch (skewness) trước và sau log'):
            st.dataframe(pd.DataFrame({'Trước log': b2['lech_truoc'], 'Sau log': b2['lech_sau']}, index=ten_cot))
        ly_thuyet('Ngày 31/12 và 01/01 gần nhau nên được đổi thành sin và cos. Lượng mưa lấy log(1+x) vì lệch phải. '
                  'μ và σ chỉ tính trên tập huấn luyện.',
                  r"z=\frac{x-\mu}{\sigma}", r"y'=\ln(1+y)")
        hien_thi_ham_da_dung(ham.get('b2'))

    with cac_tab[2]:
        muc_ket_qua(f"chọn tốc độ học {b3['lr_tot']} (loss kiểm định cuối nhỏ nhất)")
        st.line_chart(b3['duong_cong'])
        with muc_giai_thich('bước cập nhật trọng số đầu tiên với một tốc độ học (bấm vào một dòng)'):
            dong_lr = chon_dong(b3['bang'], 'tt_chon_lr', 'Bấm vào một tốc độ học.')
            if dong_lr is not None:
                lr_xem = float(b3['bang']['Tốc độ học'].iloc[dong_lr])
                pl = kq['phat_lai']
                hien_thi_buoc_cap_nhat(pl, lambda: tao_mang_thoi_tiet(pl['so_dau_vao'], cau_hinh, len(cac_cot), lr_xem), 'tt_pl3')
        hien_thi_ham_da_dung(ham.get('b3'))

    with cac_tab[3]:
        be = b4['bang_epoch'].set_index('Epoch')
        muc_ket_qua(f"loss theo epoch (mạng {b4['cau_truc']}, {b4['so_tham_so']} tham số)")
        st.line_chart(be[['Loss huấn luyện', 'Loss kiểm định']])
        with muc_chi_tiet('bảng từng epoch (bấm vào một dòng để xem chi tiết epoch đó)'):
            dong_ep = chon_dong(b4['bang_epoch'], 'tt_chon_epoch', 'Bấm vào một epoch.')
            if dong_ep is not None:
                giai_thich_epoch(b4['bang_epoch'], dong_ep)
        with muc_chi_tiet('chuẩn gradient, chuẩn trọng số, gradient cuối'):
            cot1, cot2 = st.columns(2)
            with cot1:
                st.write('Chuẩn gradient từng lớp')
                st.line_chart(be[[c for c in be.columns if c.startswith('‖∇')]])
            with cot2:
                st.write('Chuẩn trọng số từng lớp')
                st.line_chart(be[[c for c in be.columns if c.startswith('‖W')]])
            st.write('Gradient của mini-batch đầu tiên sau khi huấn luyện xong')
            st.dataframe(b4['grad_cuoi'])
        pl = kq['phat_lai']
        with muc_giai_thich('trọng số được cập nhật như thế nào'):
            hien_thi_buoc_cap_nhat(pl, lambda: tao_mang_thoi_tiet(pl['so_dau_vao'], cau_hinh, len(cac_cot), b3['lr_tot']), 'tt_pl4')
        ly_thuyet('Gradient tính bằng lan truyền ngược, trọng số cập nhật bằng SGD có quán tính.',
                  r"\theta_{t+1}=\theta_t+v_{t+1},\quad v_{t+1}=\beta v_t-\eta\nabla_\theta L")
        hien_thi_ham_da_dung(ham.get('b4'))

    with cac_tab[4]:
        muc_ket_qua('chỉ số trên tập kiểm thử')
        st.dataframe(b5['chi_tiet'])
        st.write('RMSE chia cho RMSE của mô hình trung bình')
        st.bar_chart(b5['rmse_chuan_hoa'], horizontal=True)
        with muc_giai_thich('cách tính MAE, RMSE, R² của một đại lượng'):
            dong_cs = chon_dong(b5['chi_tiet'], 'tt_chon_chi_so', 'Bấm vào một đại lượng.')
            if dong_cs is not None:
                giai_thich_chi_so(kq, dong_cs)
        with muc_chi_tiet('RMSE của các mô hình'):
            st.dataframe(b5['rmse_bang'])
        with muc_chi_tiet('thực tế và dự đoán, phân bố sai số, sai số theo tháng'):
            chon5 = st.selectbox('Đại lượng', cac_cot, key='tt_ve_cot5', format_func=ten_hien_thi)
            j = cac_cot.index(chon5)
            cot1, cot2 = st.columns(2)
            with cot1:
                st.write('Thực tế và dự đoán')
                st.line_chart(pd.DataFrame({'Thực tế': b5['Y_test'][:, j], 'Mạng nơ-ron': b5['du_doan']['mlp'][:, j],
                                            'Khí hậu': b5['du_doan']['khi_hau'][:, j]}, index=b5['ngay_test']))
            with cot2:
                st.write('Phân bố sai số (thực tế - dự đoán)')
                sai = b5['Y_test'][:, j] - b5['du_doan']['mlp'][:, j]
                dem, bien = np.histogram(sai, bins=20)
                st.bar_chart(pd.DataFrame({'Số ngày': dem}, index=[f'{(bien[i] + bien[i + 1]) / 2:.1f}' for i in range(20)]), horizontal=True)
            st.write('Sai số tuyệt đối trung bình theo tháng')
            st.bar_chart(b5['sai_so_theo_thang'][[ten_hien_thi(chon5)]], horizontal=True)
        with muc_chi_tiet('10 ngày dự đoán sai nhiều nhất (bấm vào một dòng để xem mạng tính thế nào)'):
            dong_te = chon_dong(b5['te_nhat'], 'tt_chon_te', 'Bấm vào một ngày.')
            if dong_te is not None:
                giai_thich_ngay_te_nhat(kq, dong_te)
        ly_thuyet('MAE, RMSE và R² đo sai số trên tập kiểm thử.',
                  r"RMSE=\sqrt{\frac{1}{N}\sum_n(y_n-\hat y_n)^2},\quad R^2=1-\frac{\sum_n(y_n-\hat y_n)^2}{\sum_n(y_n-\bar y)^2}")
        hien_thi_ham_da_dung(ham.get('b5'))

    with cac_tab[5]:
        muc_ket_qua('lưu và tải lại mô hình')
        if b6['da_luu']:
            st.success(f"Đã tạo file mô hình ({b6['kich_thuoc_kb']:.1f} KB) và tự tải về máy. Nạp lại và dự đoán "
                       f"200 ngày kiểm thử: sai lệch lớn nhất so với mô hình trong bộ nhớ = {b6['sai_lech_lon_nhat']:.2e}")
            st.download_button('Tải lại file mô hình', b6['tep'], 'mo_hinh_thoi_tiet.pkl', key='tt_tai_mo_hinh')
        else:
            st.warning('Chưa tạo file mô hình (đã bỏ chọn ô tải về).')
        hien_thi_ham_da_dung(ham.get('b6'))

    hien_thi_tong_hop(ham, TEN_GIAI_DOAN)


def hien_thi_huan_luyen_thoi_tiet():
    hero('Huấn luyện mô hình dự đoán đại lượng thời tiết',
         """Bài toán hồi quy dự đoán các đại lượng thời tiết (nhiệt độ, lượng mưa, gió) theo ngày trong năm với mô hình hồi quy dùng mạng nơ-ron """,
         ['Hồi quy nhiều đầu ra', 'Đặc trưng sin/cos', '6 giai đoạn'])
    with st.sidebar:
        cau_hinh = doc_cau_hinh()
        st.divider()
        chay = nut_dieu_khien('viec_thoi_tiet', 'tt_bat_dau', cau_hinh is not None, '▶ Bắt đầu huấn luyện')
    if cau_hinh is not None and chay:
        bat_dau_viec('viec_thoi_tiet', 'thời tiết', lambda viec: chay_quy_trinh(cau_hinh, viec))
    hien_thi_tien_trinh('viec_thoi_tiet')
    kq = st.session_state.get(KHOA)
    if kq is None:
        st.info('Tùy chỉnh cấu hình siêu tham số ở thanh bên và huấn luyện.')
        return
    if kq['b6']['da_luu']:
        tu_dong_tai_ve('da_tai_thoi_tiet', kq['b6']['ma'], kq['b6']['tep'], 'mo_hinh_thoi_tiet.pkl')
    hien_thi_ket_qua(kq)


# ----------------------------------------------------------------------------- tab dự đoán (mục C)
def lay_mo_hinh():
    # trả về (mô hình, dữ liệu, dữ liệu huấn luyện, nguồn mô hình, nguồn dữ liệu)
    tep = st.session_state.get('dd_tt_mo_hinh_tai_len')
    if tep is not None:
        try:
            goi = mo_goi_tai_len(tep.getvalue())
            df = goi['du_lieu']
            return (goi['mo_hinh'], df, chia_theo_thoi_gian(df)[0], f'mô hình bạn tải lên ({tep.name})',
                    goi.get('thong_tin', {}).get('nguon', '—'))
        except Exception as loi:
            st.error(f'File {tep.name} không phải mô hình hợp lệ của dự án ({loi}).')
    kq = st.session_state.get(KHOA)
    if kq is not None:
        return kq['mo_hinh'], kq['df'], kq['df_tr'], 'mô hình vừa huấn luyện ở trang Huấn luyện', kq['noi_dung']
    try:
        goi = tai_mo_hinh()
    except FileNotFoundError:
        return None, None, None, None, None
    except Exception as loi:
        st.error(f'Không đọc được {DUONG_DAN_LUU} ({loi}). Hãy huấn luyện lại hoặc tải file mô hình lên.')
        return None, None, None, None, None
    df = goi['du_lieu']
    return (goi['mo_hinh'], df, chia_theo_thoi_gian(df)[0], f'mô hình mặc định ({DUONG_DAN_LUU})',
            goi.get('thong_tin', {}).get('nguon', '—'))


def hien_thi_chi_tiet(mo_hinh, ngay, khoa='dd_ct'):
    td = TheoDoiHam()
    try:
        td.bat_dau()
        ct = mo_hinh.du_doan_chi_tiet([ngay])
        ham = td.ket_thuc()
    finally:
        td.dung()
    st.markdown('**Bước 1.** Ngày → đặc trưng tuần hoàn → z-score')
    st.dataframe(pd.DataFrame({'Đặc trưng': ct['ten_dac_trung'], 'Giá trị gốc': ct['dac_trung'][0],
                               'Sau z-score': ct['dac_trung_chuan'][0]}))
    st.markdown('**Bước 2.** Qua từng lớp của mạng nơ-ron')
    hang = []
    for i, (z, a) in enumerate(ct['cac_lop'], start=1):
        hang.append({'Lớp': i, 'Số nơ-ron': z.shape[1], 'z nhỏ nhất': float(z.min()), 'z lớn nhất': float(z.max()),
                     'a nhỏ nhất': float(a.min()), 'a lớn nhất': float(a.max()), 'a trung bình': float(a.mean())})
    st.dataframe(pd.DataFrame(hang))
    chi_so_lop = int(st.selectbox('Chọn một lớp để xem từng nơ-ron tính ra giá trị như thế nào',
                                  list(range(len(mo_hinh.mang.cac_lop))), key=f'{khoa}_lop',
                                  format_func=lambda i: f'Lớp {i + 1}'))
    hien_thi_no_ron(mo_hinh.mang.cac_lop[chi_so_lop], f'{khoa}_no_ron_{chi_so_lop}', f'lớp {chi_so_lop + 1}')
    st.markdown('**Bước 3.** Đầu ra chuẩn hoá đã đổi về đơn vị gốc')
    st.dataframe(pd.DataFrame({'Đại lượng': [ten_hien_thi(c) for c in mo_hinh.cac_cot],
                               'Đầu ra chuẩn hoá': ct['dau_ra_chuan'][0], 'Giá trị cuối': ct['dau_ra'][0]}))
    hien_thi_ham_da_dung(ham, long_nhau=True)


def hien_thi_du_doan_thoi_tiet():
    st.header('Dự đoán đại lượng thời tiết theo ngày')
    with st.expander('Dùng file mô hình khác (tùy chọn)'):
        st.file_uploader('File .pkl tải về sau khi huấn luyện', type=['pkl'], key='dd_tt_mo_hinh_tai_len')
    mo_hinh, df, df_tr, nguon, nguon_du_lieu = lay_mo_hinh()
    if mo_hinh is None:
        st.info('Chưa có mô hình. Hãy huấn luyện trước hoặc tải file mô hình lên.')
        return
    nguon_du_lieu = nguon_du_lieu.split(' (đã lưu tại')[0]
    bo_toi_uu = getattr(mo_hinh.mang, 'bo_toi_uu', None)
    thong_so = {'Số đại lượng đầu ra': len(mo_hinh.cac_cot),
                'Dữ liệu huấn luyện': f'{ngay_ngan(df.time.min())} - {ngay_ngan(df.time.max())}',
                'Bậc hoà ba (sin/cos)': getattr(mo_hinh, 'so_hoa_ba', '—'),
                'Tốc độ học': getattr(bo_toi_uu, 'tocdohoc', '—'),
                'Momentum': getattr(bo_toi_uu, 'lucquantinh', '—'),
                'Nguồn dữ liệu': nguon_du_lieu}
    hien_thi_thong_tin_mo_hinh(nguon, mo_hinh.mang.cac_lop, thong_so, DUONG_DAN_LUU if nguon.startswith('mô hình mặc định') else None)
    
    # st.warning('Mô hình chỉ biết ngày trong năm nên kết quả là thời tiết điển hình của mùa vào ngày đó, '
    #            'không phải dự báo cho một ngày cụ thể. Lượng mưa và gió đặc biệt không chắc chắn.')

    hom_nay = datetime.date.today()
    cot1, cot2 = st.columns(2)
    with cot1:
        che_do = st.radio('Cách chọn', ['Một ngày', 'Nhiều ngày liên tiếp'], key='dd_che_do')
        ngay = st.date_input('Chọn ngày trên lịch', value=hom_nay, min_value=datetime.date(1990, 1, 1),
                             max_value=datetime.date(2100, 12, 31), key='dd_ngay')
    with cot2:
        so_ngay = 1
        if che_do == 'Nhiều ngày liên tiếp':
            so_ngay = int(st.number_input('Số ngày', min_value=2, max_value=31, value=7, step=1, key='dd_so_ngay'))
    cac_ngay = pd.date_range(pd.Timestamp(ngay), periods=so_ngay)
    cac_cot = mo_hinh.cac_cot
    ten_cot = [ten_hien_thi(c) for c in cac_cot]

    td = TheoDoiHam()
    try:
        td.bat_dau()
        Y = mo_hinh.du_doan(cac_ngay)
        ham_du_doan = td.ket_thuc()
    finally:
        td.dung()
    khi_hau = KhiHau(cac_cot)
    khi_hau.huan_luyen(df_tr)
    Y_kh = khi_hau.du_doan(cac_ngay)

    if so_ngay == 1:
        muc_ket_qua(f'dự đoán cho ngày {cac_ngay[0].date()}')
        cot = st.columns(len(cac_cot))
        for j, c in enumerate(cot):
            c.metric(ten_cot[j], f'{Y[0, j]:.1f}', f'khí hậu: {Y_kh[0, j]:.1f}', delta_color='off')
    thap = Y - 1.96 * mo_hinh.sai_so_chuan
    cao = Y + 1.96 * mo_hinh.sai_so_chuan
    for j, c in enumerate(cac_cot):
        if 'precip' in c.lower() or 'rain' in c.lower():
            thap[:, j] = np.clip(thap[:, j], 0, None)
    bang = pd.DataFrame(index=cac_ngay.strftime('%Y-%m-%d'))
    for j, ten in enumerate(ten_cot):
        bang[ten] = Y[:, j].round(1)
        bang[f'{ten} (khoảng ước lượng)'] = [f'{a:.1f} đến {b:.1f}' for a, b in zip(thap[:, j], cao[:, j])]
    st.dataframe(bang)
    hien_thi_ham_da_dung(ham_du_doan)

    if so_ngay > 1:
        chon = st.selectbox('Đại lượng để vẽ', cac_cot, key='dd_ve_cot', format_func=ten_hien_thi)
        j = cac_cot.index(chon)
        st.line_chart(pd.DataFrame({'Mạng nơ-ron': Y[:, j], 'Khí hậu': Y_kh[:, j],
                                    'Cận dưới 95%': thap[:, j], 'Cận trên 95%': cao[:, j]}, index=cac_ngay))

    # so sánh với số liệu thật nếu ngày nằm trong dữ liệu
    co_that = df[df['time'].isin(cac_ngay)]
    if len(co_that):
        st.markdown('**So sánh với số liệu thật** (ngày này có trong dữ liệu)')
        so_sanh = co_that.set_index('time')[cac_cot].copy()
        so_sanh.columns = ten_cot
        du_doan_lai = pd.DataFrame(mo_hinh.du_doan(co_that['time']), index=co_that['time'].to_numpy(),
                                   columns=[f'{t} (dự đoán)' for t in ten_cot])
        st.dataframe(pd.concat([so_sanh, du_doan_lai.set_index(so_sanh.index)], axis=1).round(1))

    # cùng ngày các năm trước
    # ngay0 = cac_ngay[0]
    # cung_ngay = df[(df['time'].dt.month == ngay0.month) & (df['time'].dt.day == ngay0.day)]
    # if len(cung_ngay):
    #     st.markdown(f'**Cùng ngày {ngay0.day:02d}/{ngay0.month:02d} của các năm trước**')
    #     bang_nam = cung_ngay.set_index(cung_ngay['time'].dt.year)[cac_cot].copy()
    #     bang_nam.columns = ten_cot
    #     st.dataframe(bang_nam)

    with muc_giai_thich('mạng tính ra dự đoán của ngày đầu tiên như thế nào'):
        hien_thi_chi_tiet(mo_hinh, cac_ngay[0])