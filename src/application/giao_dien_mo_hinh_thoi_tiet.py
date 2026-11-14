import datetime

import numpy as np
import pandas as pd
import streamlit as st

from src.application.giao_dien_mo_hinh_mnist import ly_thuyet, thong_ke
from src.application.main_thoi_tiet import DUONG_DAN_LUU, luu_mo_hinh, tai_mo_hinh
from src.core.du_lieu_thoi_tiet import (CAC_COT_MAC_DINH, THANH_PHO, chia_theo_thoi_gian, doc_csv, lam_sach,
                                        ten_hien_thi, tai_open_meteo, tao_du_lieu_mo_phong)
from src.core.mo_hinh_thoi_tiet import (KhiHau, MoHinhThoiTiet, TEN_MO_HINH, bang_chi_so, du_doan_cac_mo_hinh)

KHOA = 'kq_thoi_tiet'
NGUON = {'open_meteo': 'Open-Meteo (tải tự động, cần mạng)',
         'csv': 'Tải file CSV lên',
         'mo_phong': 'Dữ liệu mô phỏng (chỉ để thử giao diện, không phải dữ liệu thật)'}


# ----------------------------------------------------------------------------- tab 9: huấn luyện
def doc_cau_hinh():
    hom_nay = datetime.date.today()
    cot1, cot2, cot3 = st.columns(3)
    with cot1:
        nguon = st.selectbox('Nguồn dữ liệu', list(NGUON), key='tt_nguon', format_func=lambda k: NGUON[k])
        thanh_pho = st.selectbox('Địa điểm', list(THANH_PHO), key='tt_thanh_pho')
        tu_ngay = st.date_input('Từ ngày', value=datetime.date(2015, 1, 1), min_value=datetime.date(1990, 1, 1),
                                max_value=hom_nay, key='tt_tu_ngay')
        den_ngay = st.date_input('Đến ngày', value=hom_nay - datetime.timedelta(days=7),
                                 min_value=datetime.date(1990, 1, 1), max_value=hom_nay, key='tt_den_ngay')
    with cot2:
        lop_an = st.text_input('Các lớp ẩn, cách nhau bằng dấu phẩy', value='32,16', key='tt_lop_an')
        kich_hoat = st.selectbox('Hàm kích hoạt của lớp ẩn', ['tanh', 'relu', 'sigmoid'], key='tt_kich_hoat')
        so_hoa_ba = st.number_input('Số bậc hoà ba (sin/cos) của đặc trưng ngày', min_value=1, max_value=6,
                                    value=3, step=1, key='tt_hoa_ba')
        ds_lr = st.multiselect('Các tốc độ học để tinh chỉnh', [0.001, 0.003, 0.01, 0.03, 0.1],
                               default=[0.003, 0.01, 0.03], key='tt_lr')
    with cot3:
        epoch_tc = st.number_input('Số epoch cho mỗi lần tinh chỉnh', min_value=1, max_value=100,
                                   value=20, step=1, key='tt_epoch_tc')
        epoch = st.number_input('Số epoch huấn luyện cuối', min_value=1, max_value=500,
                                value=100, step=10, key='tt_epoch')
        batch = st.selectbox('Kích thước mini-batch', [16, 32, 64, 128], index=1, key='tt_batch')
        momentum = st.number_input('Lực quán tính (momentum)', min_value=0.0, max_value=0.99,
                                   value=0.9, step=0.05, key='tt_momentum')
    tep = None
    if nguon == 'csv':
        tep = st.file_uploader('File CSV (cột ngày tên time/date/ngay; các cột còn lại là số liệu thời tiết)',
                               type=['csv'], key='tt_csv')
    luu = st.checkbox('Lưu mô hình vào file sau khi huấn luyện', value=True, key='tt_luu')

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


def chay_quy_trinh(cau_hinh):
    kq = {'cau_hinh': cau_hinh}
    tien_do = st.progress(0)
    trang_thai = st.empty()
    tong_epoch = len(cau_hinh['ds_lr']) * cau_hinh['epoch_tc'] + cau_hinh['epoch']
    da_xong = [0]

    def cap_nhat(epoch, lich_su):
        da_xong[0] += 1
        tien_do.progress(min(da_xong[0] / tong_epoch, 1.0))

    # ---- 1. dữ liệu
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

    # ---- 2. xử lí dữ liệu (chuẩn hoá chỉ học trên tập huấn luyện)
    trang_thai.info('Bước 2/6: tạo đặc trưng từ ngày và chuẩn hoá...')
    thu = MoHinhThoiTiet(cac_cot, so_hoa_ba=cau_hinh['so_hoa_ba'])
    X_tr, Y_tr = thu.chuan_hoa.fit_transform(df_tr)
    ch = thu.chuan_hoa
    ten_dt = ch.ten_dac_trung
    mot_nam = pd.date_range('2023-01-01', '2023-12-31')
    X_nam = ch.bien_doi_x(mot_nam)
    Y_tho = df_tr[cac_cot].to_numpy(float)
    Y_log = ch.muc_tieu_sau_log(df_tr)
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

    # ---- 3. tinh chỉnh tốc độ học
    trang_thai.info('Bước 3/6: tinh chỉnh tốc độ học trên tập tinh chỉnh...')
    hang, duong_cong = [], {}
    for lr in cau_hinh['ds_lr']:
        m = MoHinhThoiTiet(cac_cot, tuple(cau_hinh['lop_an']), cau_hinh['kich_hoat'], lr,
                           cau_hinh['momentum'], cau_hinh['so_hoa_ba'])
        ls = m.huan_luyen(df_tr, df_val, cau_hinh['epoch_tc'], cau_hinh['batch'], cap_nhat)
        duong_cong[f'lr={lr}'] = ls['val_loss']
        hang.append({'Tốc độ học': lr, 'Loss huấn luyện cuối': ls['loss'][-1],
                     'Loss kiểm định cuối': ls['val_loss'][-1],
                     'Loss kiểm định nhỏ nhất': min(ls['val_loss'])})
    bang_tc = pd.DataFrame(hang)
    lr_tot = float(bang_tc.loc[bang_tc['Loss kiểm định cuối'].idxmin(), 'Tốc độ học'])
    kq['b3'] = {'bang': bang_tc, 'duong_cong': pd.DataFrame(duong_cong, index=range(1, cau_hinh['epoch_tc'] + 1)),
                'lr_tot': lr_tot}

    # ---- 4. huấn luyện
    trang_thai.info(f'Bước 4/6: huấn luyện mô hình cuối với tốc độ học {lr_tot}...')
    mo_hinh = MoHinhThoiTiet(cac_cot, tuple(cau_hinh['lop_an']), cau_hinh['kich_hoat'], lr_tot,
                             cau_hinh['momentum'], cau_hinh['so_hoa_ba'])
    ls = mo_hinh.huan_luyen(df_tr, df_val, cau_hinh['epoch'], cau_hinh['batch'], cap_nhat)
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

    # ---- 5. đánh giá trên tập kiểm thử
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
    kq['b5'] = {'chi_tiet': chi_tiet, 'rmse_bang': rmse_bang, 'rmse_chuan_hoa': rmse_bang / chuan,
                'du_doan': du_doan, 'ngay_test': df_test['time'].to_numpy(), 'Y_test': Y_test,
                'sai_so_theo_thang': theo_thang}
    kq['mo_hinh'], kq['lich_su'] = mo_hinh, ls

    # ---- 6. triển khai
    trang_thai.info('Bước 6/6: lưu mô hình và kiểm tra nạp lại...')
    b6 = {'da_luu': False}
    if cau_hinh['luu']:
        thong_tin = {'nguon': noi_dung, 'tu_ngay': str(df.time.min().date()),
                     'den_ngay': str(df.time.max().date()), 'tocdohoc': lr_tot}
        luu_mo_hinh(mo_hinh, df, thong_tin)
        lai = tai_mo_hinh()['mo_hinh']
        ngay_thu = df_test['time'].iloc[:200]
        b6 = {'da_luu': True, 'duong_dan': DUONG_DAN_LUU,
              'sai_lech_lon_nhat': float(np.abs(lai.du_doan(ngay_thu) - mo_hinh.du_doan(ngay_thu)).max())}
    kq['b6'] = b6
    tien_do.progress(1.0)
    trang_thai.success('Hoàn tất huấn luyện')
    return kq


def hien_thi_ket_qua(kq):
    cau_hinh, cac_cot = kq['cau_hinh'], kq['cac_cot']
    ten_cot = [ten_hien_thi(c) for c in cac_cot]
    b1, b2, b3, b4, b5, b6 = kq['b1'], kq['b2'], kq['b3'], kq['b4'], kq['b5'], kq['b6']
    df = kq['df']

    st.subheader('Giai đoạn 1: Dữ liệu đầu vào và chia thành 3 tập')
    st.write(f"Nguồn: {kq['noi_dung']}. Tổng {len(df)} ngày, đã bỏ {b1['so_dong_bo']} ngày thiếu số liệu.")
    if cau_hinh['nguon'] == 'mo_phong':
        st.warning('Đây là dữ liệu mô phỏng chỉ để thử giao diện, kết quả không phản ánh thời tiết thật.')
    st.dataframe(b1['bang_tap'])
    st.write('Thống kê mô tả của từng đại lượng')
    st.dataframe(b1['thong_ke'])
    chon = st.selectbox('Đại lượng để vẽ', cac_cot, key='tt_ve_cot', format_func=ten_hien_thi)
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Chuỗi theo ngày, tô riêng từng tập (chia theo thứ tự thời gian, không xáo trộn)')
        ve = pd.DataFrame({'Huấn luyện': np.nan, 'Tinh chỉnh': np.nan, 'Kiểm thử': np.nan}, index=df['time'])
        n_tr, n_val = int(b1['bang_tap']['Số ngày'][0]), int(b1['bang_tap']['Số ngày'][1])
        gia_tri = df[chon].to_numpy(float)
        ve.iloc[:n_tr, 0] = gia_tri[:n_tr]
        ve.iloc[n_tr:n_tr + n_val, 1] = gia_tri[n_tr:n_tr + n_val]
        ve.iloc[n_tr + n_val:, 2] = gia_tri[n_tr + n_val:]
        st.line_chart(ve)
    with cot2:
        st.write('Trung bình theo tháng trong năm')
        theo_thang = df.groupby(df['time'].dt.month)[chon].mean().to_frame(ten_hien_thi(chon))
        st.bar_chart(theo_thang)
    ly_thuyet('Dữ liệu chuỗi thời gian phải chia theo thứ tự ngày để tập kiểm thử luôn nằm sau tập huấn luyện, '
              'giống tình huống dự đoán thật. Mô hình tối thiểu hoá rủi ro thực nghiệm với hàm mất mát bình phương.',
              r"R_{emp}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\big(y_n-f(x_n,\theta)\big)^2")
    st.divider()

    st.subheader('Giai đoạn 2: Xử lí dữ liệu')
    st.write('Ngày được đổi thành đặc trưng tuần hoàn để ngày 31/12 và 01/01 gần nhau: '
             'sin và cos của góc 2π(ngày trong năm)/365.25 với các bậc hoà ba k = 1, 2, 3...')
    st.write('Các đặc trưng trong một năm (trục hoành là ngày thứ mấy trong năm, đã z-score)')
    st.line_chart(b2['dac_trung_nam'])
    st.dataframe(b2['bang_mu_sigma_x'])
    st.write('Đại lượng cần dự đoán: lượng mưa được lấy log(1+x) vì rất lệch phải, sau đó z-score cho mọi cột')
    st.dataframe(b2['bang_muc_tieu'])
    st.write('Độ lệch (skewness) của từng đại lượng trước và sau log')
    st.dataframe(pd.DataFrame({'Trước log': b2['lech_truoc'], 'Sau log': b2['lech_sau']}, index=ten_cot))
    ly_thuyet('μ và σ chỉ tính trên tập huấn luyện rồi áp dụng cho tập tinh chỉnh, kiểm thử và ngày người dùng nhập '
              '(tránh rò rỉ dữ liệu).', r"z=\frac{x-\mu}{\sigma}", r"y'=\ln(1+y)")
    st.divider()

    st.subheader('Giai đoạn 3: Tinh chỉnh tốc độ học')
    st.dataframe(b3['bang'])
    st.line_chart(b3['duong_cong'])
    st.success(f"Chọn tốc độ học {b3['lr_tot']} (loss kiểm định cuối nhỏ nhất)")
    st.divider()

    st.subheader('Giai đoạn 4: Huấn luyện')
    st.write(f"Cấu trúc: {b4['cau_truc']} ({b4['so_tham_so']} tham số)")
    st.write('Bảng theo từng epoch: loss, thời gian, chuẩn gradient và chuẩn trọng số của từng lớp')
    st.dataframe(b4['bang_epoch'])
    be = b4['bang_epoch'].set_index('Epoch')
    cot1, cot2, cot3 = st.columns(3)
    with cot1:
        st.write('Loss (MSE trên dữ liệu đã chuẩn hoá)')
        st.line_chart(be[['Loss huấn luyện', 'Loss kiểm định']])
    with cot2:
        st.write('Chuẩn gradient của từng lớp')
        st.line_chart(be[[c for c in be.columns if c.startswith('‖∇')]])
    with cot3:
        st.write('Chuẩn trọng số của từng lớp')
        st.line_chart(be[[c for c in be.columns if c.startswith('‖W')]])
    st.write('Gradient của mini-batch đầu tiên sau khi huấn luyện xong')
    st.dataframe(b4['grad_cuoi'])
    ly_thuyet('Gradient tính bằng lan truyền ngược, trọng số cập nhật bằng SGD có quán tính.',
              r"\theta_{t+1}=\theta_t+v_{t+1},\quad v_{t+1}=\beta v_t-\eta\nabla_\theta L")
    st.divider()

    st.subheader('Giai đoạn 5: Đánh giá trên tập kiểm thử')
    st.write('Chỉ số của mạng nơ-ron (đơn vị gốc của từng đại lượng)')
    st.dataframe(b5['chi_tiet'])
    st.write('RMSE của các mô hình (càng thấp càng tốt)')
    st.dataframe(b5['rmse_bang'])
    st.write('RMSE chia cho RMSE của mô hình "trung bình" (dưới 1 là tốt hơn việc luôn đoán trung bình)')
    st.bar_chart(b5['rmse_chuan_hoa'])
    chon5 = st.selectbox('Đại lượng để xem chi tiết', cac_cot, key='tt_ve_cot5', format_func=ten_hien_thi)
    j = cac_cot.index(chon5)
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Thực tế và dự đoán trên tập kiểm thử')
        st.line_chart(pd.DataFrame({'Thực tế': b5['Y_test'][:, j], 'Mạng nơ-ron': b5['du_doan']['mlp'][:, j],
                                    'Khí hậu': b5['du_doan']['khi_hau'][:, j]}, index=b5['ngay_test']))
    with cot2:
        st.write('Phân bố sai số (thực tế - dự đoán) của mạng nơ-ron')
        sai = b5['Y_test'][:, j] - b5['du_doan']['mlp'][:, j]
        dem, bien = np.histogram(sai, bins=20)
        st.bar_chart(pd.DataFrame({'Số ngày': dem}, index=[f'{(bien[i] + bien[i + 1]) / 2:.1f}' for i in range(20)]))
    st.write('Sai số tuyệt đối trung bình theo tháng')
    st.bar_chart(b5['sai_so_theo_thang'][[ten_hien_thi(chon5)]])
    st.info('Mô hình chỉ biết ngày, nên chỉ học được thời tiết điển hình của mùa. Nhiệt độ có chu kỳ năm rõ nên '
            'dự đoán khá tốt, còn lượng mưa và gió phụ thuộc diễn biến từng ngày nên R² gần 0 là bình thường.')
    ly_thuyet('MAE, RMSE và R² đo sai số trên tập kiểm thử.',
              r"RMSE=\sqrt{\frac{1}{N}\sum_n(y_n-\hat y_n)^2},\quad R^2=1-\frac{\sum_n(y_n-\hat y_n)^2}{\sum_n(y_n-\bar y)^2}")
    st.divider()

    st.subheader('Giai đoạn 6: Triển khai')
    if b6['da_luu']:
        st.success(f"Đã lưu mô hình vào {b6['duong_dan']}")
        st.write(f"Nạp lại file và dự đoán 200 ngày kiểm thử: sai lệch lớn nhất so với mô hình trong bộ nhớ = "
                 f"{b6['sai_lech_lon_nhat']:.2e}")
    else:
        st.warning('Chưa lưu mô hình (bạn đã bỏ chọn ô lưu). Tab dự đoán vẫn dùng được mô hình vừa huấn luyện.')


def hien_thi_huan_luyen_thoi_tiet():
    st.header('Huấn luyện mô hình dự đoán thời tiết (bài toán hồi quy)')
    st.caption('Đầu vào là ngày, đầu ra là nhiều đại lượng thời tiết cùng lúc. Mỗi giai đoạn có bảng và đồ thị riêng.')
    cau_hinh = doc_cau_hinh()
    if cau_hinh is not None and st.button('Bắt đầu huấn luyện', type='primary', key='tt_bat_dau'):
        try:
            st.session_state[KHOA] = chay_quy_trinh(cau_hinh)
        except ValueError as loi:
            st.error(str(loi))
    kq = st.session_state.get(KHOA)
    if kq is None:
        st.info('Chọn nguồn dữ liệu rồi bấm "Bắt đầu huấn luyện". Dữ liệu Open-Meteo được lưu thành CSV '
                'trong thư mục du_lieu/ nên lần sau không phải tải lại.')
        return
    hien_thi_ket_qua(kq)


# ----------------------------------------------------------------------------- tab 10: dự đoán
def lay_mo_hinh():
    kq = st.session_state.get(KHOA)
    if kq is not None:
        return kq['mo_hinh'], kq['df'], kq['df_tr'], 'mô hình vừa huấn luyện ở tab 9'
    try:
        goi = tai_mo_hinh()
    except FileNotFoundError:
        return None, None, None, None
    except Exception as loi:
        st.error(f'Không đọc được {DUONG_DAN_LUU} ({loi}). Hãy huấn luyện lại ở tab 9.')
        return None, None, None, None
    df = goi['du_lieu']
    return goi['mo_hinh'], df, chia_theo_thoi_gian(df)[0], f'mô hình đã lưu trong {DUONG_DAN_LUU}'


def hien_thi_chi_tiet(mo_hinh, ngay):
    ct = mo_hinh.du_doan_chi_tiet([ngay])
    st.write('Bước 1: ngày → đặc trưng tuần hoàn → chuẩn hoá z-score')
    st.dataframe(pd.DataFrame({'Đặc trưng': ct['ten_dac_trung'], 'Giá trị gốc': ct['dac_trung'][0],
                               'Sau z-score': ct['dac_trung_chuan'][0]}))
    st.write('Bước 2: qua từng lớp của mạng nơ-ron')
    hang = []
    for i, (z, a) in enumerate(ct['cac_lop'], start=1):
        hang.append({'Lớp': i, 'Số nơ-ron': z.shape[1], 'z nhỏ nhất': float(z.min()), 'z lớn nhất': float(z.max()),
                     'a nhỏ nhất': float(a.min()), 'a lớn nhất': float(a.max()), 'a trung bình': float(a.mean())})
    st.dataframe(pd.DataFrame(hang))
    st.write('Bước 3: đầu ra chuẩn hoá → đổi về đơn vị gốc (đảo z-score, rồi đảo log với lượng mưa)')
    st.dataframe(pd.DataFrame({'Đại lượng': [ten_hien_thi(c) for c in mo_hinh.cac_cot],
                               'Đầu ra chuẩn hoá': ct['dau_ra_chuan'][0], 'Giá trị cuối': ct['dau_ra'][0]}))


def hien_thi_du_doan_thoi_tiet():
    st.header('Dự đoán thời tiết theo ngày')
    mo_hinh, df, df_tr, nguon = lay_mo_hinh()
    if mo_hinh is None:
        st.info('Chưa có mô hình. Hãy huấn luyện ở tab 9 (hoặc chạy python -m src.application.main_thoi_tiet).')
        return
    st.caption(f'Đang dùng {nguon}. Dữ liệu huấn luyện: {df.time.min().date()} đến {df.time.max().date()}.')
    st.warning('Mô hình chỉ biết ngày trong năm nên kết quả là thời tiết điển hình của mùa vào ngày đó, '
               'không phải dự báo cho một ngày cụ thể. Lượng mưa và gió đặc biệt không chắc chắn.')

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

    Y = mo_hinh.du_doan(cac_ngay)
    khi_hau = KhiHau(cac_cot)
    khi_hau.huan_luyen(df_tr)
    Y_kh = khi_hau.du_doan(cac_ngay)

    if so_ngay == 1:
        st.subheader(f'Dự đoán cho ngày {cac_ngay[0].date()}')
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
        bang[f'{ten} (khoảng 95%)'] = [f'{a:.1f} đến {b:.1f}' for a, b in zip(thap[:, j], cao[:, j])]
    st.dataframe(bang)
    st.caption('Khoảng 95% = dự đoán ± 1,96 × độ lệch chuẩn sai số trên tập tinh chỉnh (gần đúng, xem như sai số chuẩn).')

    if so_ngay > 1:
        chon = st.selectbox('Đại lượng để vẽ', cac_cot, key='dd_ve_cot', format_func=ten_hien_thi)
        j = cac_cot.index(chon)
        st.line_chart(pd.DataFrame({'Mạng nơ-ron': Y[:, j], 'Khí hậu': Y_kh[:, j],
                                    'Cận dưới 95%': thap[:, j], 'Cận trên 95%': cao[:, j]}, index=cac_ngay))

    # so sánh với số liệu thật nếu ngày nằm trong dữ liệu
    co_that = df[df['time'].isin(cac_ngay)]
    if len(co_that):
        st.write('Ngày này có trong dữ liệu quá khứ, so sánh với số liệu thật')
        so_sanh = co_that.set_index('time')[cac_cot].copy()
        so_sanh.columns = ten_cot
        du_doan_lai = pd.DataFrame(mo_hinh.du_doan(co_that['time']), index=co_that['time'].to_numpy(),
                                   columns=[f'{t} (dự đoán)' for t in ten_cot])
        st.dataframe(pd.concat([so_sanh, du_doan_lai.set_index(so_sanh.index)], axis=1).round(1))

    # cùng ngày các năm trước
    ngay0 = cac_ngay[0]
    cung_ngay = df[(df['time'].dt.month == ngay0.month) & (df['time'].dt.day == ngay0.day)]
    if len(cung_ngay):
        st.write(f'Cùng ngày {ngay0.day:02d}/{ngay0.month:02d} của các năm trong dữ liệu')
        bang_nam = cung_ngay.set_index(cung_ngay['time'].dt.year)[cac_cot].copy()
        bang_nam.columns = ten_cot
        st.dataframe(bang_nam)

    with st.expander('Chi tiết từng bước tính cho ngày đầu tiên'):
        hien_thi_chi_tiet(mo_hinh, cac_ngay[0])
