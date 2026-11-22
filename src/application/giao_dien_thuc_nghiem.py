import datetime

import streamlit as st

from src.application.giao_dien_chung import (bat_dau_viec, hero, hien_thi_tien_trinh, nhom_thong_so, nut_dieu_khien,
                                              o_chon, o_chu, o_ngay, o_nhieu_chon, o_so, o_tich)
from src.application.giao_dien_mo_hinh_mnist import nap_du_lieu as nap_mnist
from src.application.giao_dien_mo_hinh_thoi_tiet import NGUON, nap_du_lieu as nap_thoi_tiet
from src.core.du_lieu_thoi_tiet import CAC_COT_MAC_DINH, THANH_PHO, chia_theo_thoi_gian, lam_sach
from src.core.thuc_nghiem import (TEN_TV, bang_dai, chay_thuc_nghiem, chuan_bi_mnist, chuan_bi_thoi_tiet,
                                  quet_toc_do_hoc, tong_hop, ve_hinh_png)

KHOA_MNIST = 'kq_tn_mnist'
KHOA_TT = 'kq_tn_thoi_tiet'
TOC_DO_HOC_QUET = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def doc_cau_hinh(tien_to, kich_hoat, lop_an, lr, epoch):
    nhom_thong_so('Kiến trúc mạng')
    chuoi_lop = o_chu('Các lớp ẩn, cách nhau bằng dấu phẩy', f'{tien_to}_lop_an', lop_an)
    kich_hoat = o_chon('Hàm kích hoạt', ['relu', 'tanh', 'sigmoid'], f'{tien_to}_kich_hoat', kich_hoat)
    nhom_thong_so('Huấn luyện')
    tocdohoc = o_so('Tốc độ học', f'{tien_to}_lr', lr, min_value=0.0001, max_value=2.0, step=0.005, format='%.4f')
    momentum = o_so('Lực quán tính (momentum)', f'{tien_to}_momentum', 0.9, min_value=0.0, max_value=0.99, step=0.05)
    so_epoch = o_so('Số epoch', f'{tien_to}_epoch', epoch, min_value=1, max_value=300, step=1)
    batch = o_chon('Kích thước mini-batch', [16, 32, 64, 128], f'{tien_to}_batch', 32)
    try:
        ds = [int(s) for s in chuoi_lop.split(',') if s.strip()]
        if not ds or min(ds) <= 0:
            raise ValueError
    except ValueError:
        st.error('Các lớp ẩn phải là số nguyên dương, ví dụ 64 hoặc 32,16')
        return None
    return {'lop_an': tuple(ds), 'kich_hoat': kich_hoat, 'tocdohoc': float(tocdohoc), 'momentum': float(momentum),
            'epoch': int(so_epoch), 'batch': int(batch)}


def doc_tuy_chon_thu_vien(tien_to):
    # thư viện tiêu chuẩn dùng để đối chứng và cách chạy
    nhom_thong_so('So sánh với thư viện tiêu chuẩn')
    mac_dinh = ['scikit-learn'] + ['PyTorch']
    lua_chon = o_nhieu_chon('Thư viện tiêu chuẩn để so sánh', ['scikit-learn', 'PyTorch'], f'{tien_to}_thu_vien', mac_dinh)
    so_seed = int(o_so('Số lần chạy (mỗi lần một seed khác nhau)', f'{tien_to}_so_seed', 3, min_value=1, max_value=10, step=1))
    dong_bo = o_tich('PyTorch dùng cùng khởi tạo và cùng thứ tự mini-batch với mô hình tự viết', f'{tien_to}_dong_bo', True,
                     help='Bật: nếu thư viện tự viết đúng thì đường hội tụ của hai bên phải trùng nhau (kiểm chứng tính đúng). '
                          'Tắt: mỗi bên tự khởi tạo ngẫu nhiên, dùng để so sánh độ chính xác độc lập.')
    quet = o_tich('Quét thêm nhiều tốc độ học (chạy lâu hơn)', f'{tien_to}_quet', False,
                  help='Huấn luyện lại với tốc độ học 0.001 đến 1.0 để xem độ ổn định hội tụ.')
    thu_vien = []
    if 'scikit-learn' in lua_chon:
        thu_vien.append('sklearn')
    if 'PyTorch' in lua_chon:
        thu_vien.append('torch')
    return thu_vien, so_seed, dong_bo, quet


# ----------------------------------------------------------------------------- hiển thị kết quả
def hien_thi_ket_qua(kieu, ket, tien_to):
    kq, thong_tin = ket['tong_hop'], ket['thong_tin']
    cls = kieu == 'phan_loai'
    st.write(thong_tin)
    tab_hoi_tu, tab_chinh_xac, tab_toc_do, tab_quet, tab_xuat = st.tabs(
        ['1. Độ hội tụ', '2. Độ chính xác', '3. Tốc độ huấn luyện', '4. Độ nhạy tốc độ học', '5. Xuất đồ thị / dữ liệu'])

    with tab_hoi_tu:
        st.write('Loss huấn luyện qua từng epoch (trung bình các lần chạy)')
        st.line_chart(kq['loss'])
        st.write('Loss kiểm định qua từng epoch')
        st.line_chart(kq['val_loss'])
        if cls:
            st.write('Độ chính xác kiểm định qua từng epoch')
            st.line_chart(kq['val_acc'])
        st.write('Chỉ số hội tụ')
        st.dataframe(kq['bang_hoi_tu'])
        st.caption('"Epoch đạt 95% mức giảm loss" = epoch đầu tiên loss huấn luyện đã giảm được 95% tổng mức giảm '
                   'từ epoch 1 đến epoch cuối; càng nhỏ nghĩa là hội tụ càng nhanh. "Lệch loss lớn nhất so với tự viết" '
                   'là chênh lệch lớn nhất giữa hai đường loss huấn luyện; với PyTorch cùng khởi tạo thì giá trị này '
                   'phải gần 0 (sai số làm tròn số thực).')

    with tab_chinh_xac:
        st.dataframe(kq['bang_cuoi'])
        if cls:
            st.bar_chart(kq['bang_cuoi'].set_index('Thư viện')[['Độ chính xác kiểm thử (tb)']])
        else:
            st.write('RMSE trên tập kiểm thử theo từng đại lượng (đơn vị gốc, càng thấp càng tốt)')
            st.dataframe(kq['rmse'])
            st.write('MAE')
            st.dataframe(kq['mae'])
            st.write('R²')
            st.dataframe(kq['r2'])
        st.write('Nhận xét tự động từ số liệu')
        for cau in kq['nhan_xet']:
            st.write('- ' + cau)
        st.caption('Nhận xét chỉ mô tả số liệu của lần chạy này. Hai mô hình khởi tạo trọng số khác nhau (scikit-learn dùng '
                   'Glorot) nên chênh lệch nhỏ giữa các lần chạy là bình thường; chạy nhiều seed để thấy mức dao động.')

    with tab_toc_do:
        st.dataframe(kq['bang_cuoi'][['Thư viện', 'Thời gian huấn luyện (s, tb)']])
        st.caption('Thời gian đo cả vòng huấn luyện kèm tính loss kiểm định sau mỗi epoch, cùng cách đo cho mọi thư viện. '
                   'Phụ thuộc máy và kích thước dữ liệu nên chỉ dùng để so sánh tương đối.')

    with tab_quet:
        quet = ket.get('quet')
        if quet is None:
            st.info('Bật "Quét thêm nhiều tốc độ học" ở thanh bên rồi chạy lại để có phần này.')
        else:
            st.write('Loss kiểm định cuối cùng theo tốc độ học (ô trống = mô hình phân kỳ)')
            st.dataframe(quet['val_loss'])
            st.line_chart(quet['val_loss'])
            st.write('Độ chính xác kiểm thử theo tốc độ học' if cls else 'RMSE chuẩn hoá kiểm thử theo tốc độ học')
            st.dataframe(quet['kiem_thu'])

    with tab_xuat:
        png = ve_hinh_png(kq, kieu, thong_tin)
        if png is None:
            st.info('Cài matplotlib (pip install matplotlib) để xuất hình PNG cho báo cáo.')
        else:
            st.image(png)
            st.download_button('Tải hình PNG', data=png, file_name=f'hoi_tu_{tien_to}.png', mime='image/png',
                               key=f'{tien_to}_tai_png')
        st.download_button('Tải CSV: mọi lần chạy theo từng epoch', data=bang_dai(ket['ket_qua']).to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'cac_lan_chay_{tien_to}.csv', mime='text/csv', key=f'{tien_to}_tai_csv_chay')
        st.download_button('Tải CSV: bảng độ chính xác', data=kq['bang_cuoi'].to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'do_chinh_xac_{tien_to}.csv', mime='text/csv', key=f'{tien_to}_tai_csv_cx')
        st.download_button('Tải CSV: bảng độ hội tụ', data=kq['bang_hoi_tu'].to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'do_hoi_tu_{tien_to}.csv', mime='text/csv', key=f'{tien_to}_tai_csv_ht')


def chay_nen(viec, kieu, d, cau_hinh, thu_vien, so_seed, dong_bo, quet, thong_tin):
    # chạy trong luồng nền; trả về kết quả (trang sẽ nhận qua thu_ket_qua_viec_nen)
    viec.bao_trang_thai.info('Đang huấn luyện lần lượt từng thư viện...')

    def cap_nhat(ty_le, cong=0.0, he_so=1.0):
        x = min(1.0, cong + ty_le * he_so)
        viec.bao_tien_do.progress(x)
        viec.bao_trang_thai.info(f'Đang chạy thực nghiệm: {100 * x:.0f}%')

    cac_seed = list(range(so_seed))
    ket_qua = chay_thuc_nghiem(kieu, d, cau_hinh, cac_seed, thu_vien, dong_bo,
                               tien_do=lambda x: cap_nhat(x, 0.0, 0.8 if quet else 1.0))
    ket = {'ket_qua': ket_qua, 'tong_hop': tong_hop(kieu, ket_qua, d), 'thong_tin': thong_tin}
    if quet:
        viec.bao_trang_thai.info('Đang quét nhiều tốc độ học...')
        ket['quet'] = quet_toc_do_hoc(kieu, d, cau_hinh, TOC_DO_HOC_QUET, thu_vien, 0, dong_bo,
                                      tien_do=lambda x: cap_nhat(x, 0.8, 0.2))
    return ket


def viec_mnist(viec, du_lieu, so_anh, cau_hinh, thu_vien, so_seed, dong_bo, quet):
    viec.bao_trang_thai.info('Đang nạp dữ liệu...')
    X, y, X_te, y_te = nap_mnist(du_lieu)
    d = chuan_bi_mnist(X, y, X_te, y_te, so_anh)
    thong_tin = mo_ta(cau_hinh, thu_vien, so_seed, dong_bo,
                      f"MNIST ({du_lieu}): {len(d['Xtr'])} ảnh huấn luyện, {len(d['Xva'])} kiểm định, {len(d['Xte'])} kiểm thử")
    return chay_nen(viec, 'phan_loai', d, cau_hinh, thu_vien, so_seed, dong_bo, quet, thong_tin)


def viec_thoi_tiet(viec, tham_so_du_lieu, cau_hinh, thu_vien, so_seed, dong_bo, quet):
    viec.bao_trang_thai.info('Đang nạp dữ liệu...')
    df, noi_dung = nap_thoi_tiet(tham_so_du_lieu)
    cac_cot = [c for c in CAC_COT_MAC_DINH if c in df.columns]
    if not cac_cot:
        raise ValueError('Không có cột số liệu thời tiết quen thuộc trong dữ liệu')
    df, _ = lam_sach(df, cac_cot)
    if len(df) < 365:
        raise ValueError(f'Chỉ có {len(df)} ngày dữ liệu, cần ít nhất 365 ngày')
    tr, va, te = chia_theo_thoi_gian(df)
    d = chuan_bi_thoi_tiet(tr, va, te, cac_cot)
    thong_tin = mo_ta(cau_hinh, thu_vien, so_seed, dong_bo,
                      f'{noi_dung}: {len(tr)} ngày huấn luyện, {len(va)} kiểm định, {len(te)} kiểm thử')
    return chay_nen(viec, 'hoi_quy', d, cau_hinh, thu_vien, so_seed, dong_bo, quet, thong_tin)


def mo_ta(cau_hinh, thu_vien, so_seed, dong_bo, phan_dau):
    ten = ', '.join(TEN_TV[t] for t in ['tu_viet'] + thu_vien)
    return (f"{phan_dau}. Cấu hình: lớp ẩn {list(cau_hinh['lop_an'])}, {cau_hinh['kich_hoat']}, tốc độ học {cau_hinh['tocdohoc']}, "
            f"momentum {cau_hinh['momentum']}, {cau_hinh['epoch']} epoch, batch {cau_hinh['batch']}. So sánh: {ten}; {so_seed} lần chạy"
            + ('; PyTorch cùng khởi tạo và thứ tự batch.' if dong_bo and 'torch' in thu_vien else '.'))


# ----------------------------------------------------------------------------- MNIST
def hien_thi_thuc_nghiem_mnist():
    hero('Thực nghiệm MNIST: thư viện tự viết so với thư viện tiêu chuẩn',
         'Cùng dữ liệu đã chuẩn hoá, cùng kiến trúc, tốc độ học, momentum, batch và số epoch; huấn luyện lại từ đầu bằng từng '
         'thư viện rồi so sánh đường hội tụ và độ chính xác. Tham số nằm ở thanh bên trái.',
         ['Độ hội tụ', 'Độ chính xác', 'Xuất đồ thị'])
    with st.sidebar:
        nhom_thong_so('Dữ liệu')
        du_lieu = o_chon('Bộ dữ liệu', ['digits', 'mnist'], 'tn_mn_du_lieu', 'digits',
                         format_func=lambda t: 'Digits 8x8 (nhanh, có sẵn)' if t == 'digits' else 'MNIST 28x28 (cần tải về)')
        so_anh = int(o_so('Số ảnh huấn luyện tối đa', 'tn_mn_so_anh', 2000, min_value=200, max_value=60000, step=500))
        cau_hinh = doc_cau_hinh('tn_mn', 'relu', '64', 0.05, 20)
        thu_vien, so_seed, dong_bo, quet = doc_tuy_chon_thu_vien('tn_mn')
        st.divider()
        chay = nut_dieu_khien('viec_tn_mnist', 'tn_mn_chay', cau_hinh is not None, '▶ Chạy thực nghiệm')
    if cau_hinh is not None and chay:
        bat_dau_viec('viec_tn_mnist', 'thực nghiệm MNIST',
                     lambda viec: viec_mnist(viec, du_lieu, so_anh, cau_hinh, thu_vien, so_seed, dong_bo, quet))
    hien_thi_tien_trinh('viec_tn_mnist')
    ket = st.session_state.get(KHOA_MNIST)
    if ket is None:
        st.info('Chọn cấu hình ở thanh bên rồi bấm "Chạy thực nghiệm".')
        return
    hien_thi_ket_qua('phan_loai', ket, 'mnist')


# ----------------------------------------------------------------------------- thời tiết
def hien_thi_thuc_nghiem_thoi_tiet():
    hero('Thực nghiệm thời tiết: thư viện tự viết so với thư viện tiêu chuẩn',
         'Hồi quy nhiều đầu ra (ngày trong năm → nhiệt độ, lượng mưa, gió). Cùng dữ liệu đã chuẩn hoá, cùng cấu hình; huấn luyện '
         'lại từ đầu bằng từng thư viện rồi so sánh đường hội tụ và sai số.',
         ['Độ hội tụ', 'RMSE / MAE / R²', 'Xuất đồ thị'])
    hom_nay = datetime.date.today()
    with st.sidebar:
        nhom_thong_so('Dữ liệu')
        nguon = o_chon('Nguồn dữ liệu', list(NGUON), 'tn_tt_nguon', 'open_meteo', format_func=lambda k: NGUON[k])
        thanh_pho = o_chon('Địa điểm (chỉ dùng cho Open-Meteo)', list(THANH_PHO), 'tn_tt_thanh_pho', list(THANH_PHO)[0])
        tu_ngay = o_ngay('Từ ngày', 'tn_tt_tu_ngay', datetime.date(2015, 1, 1), min_value=datetime.date(1990, 1, 1),
                         max_value=hom_nay)
        den_ngay = o_ngay('Đến ngày', 'tn_tt_den_ngay', hom_nay - datetime.timedelta(days=7),
                          min_value=datetime.date(1990, 1, 1), max_value=hom_nay)
        tep = st.file_uploader('File CSV', type=['csv'], key='tn_tt_csv') if nguon == 'csv' else None
        cau_hinh = doc_cau_hinh('tn_tt', 'tanh', '32,16', 0.01, 60)
        thu_vien, so_seed, dong_bo, quet = doc_tuy_chon_thu_vien('tn_tt')
        st.divider()
        chay = nut_dieu_khien('viec_tn_thoi_tiet', 'tn_tt_chay', cau_hinh is not None, '▶ Chạy thực nghiệm')
    if cau_hinh is not None and chay:
        du_lieu_tt = {'nguon': nguon, 'thanh_pho': thanh_pho, 'tu_ngay': tu_ngay, 'den_ngay': den_ngay, 'tep': tep}
        bat_dau_viec('viec_tn_thoi_tiet', 'thực nghiệm thời tiết',
                     lambda viec: viec_thoi_tiet(viec, du_lieu_tt, cau_hinh, thu_vien, so_seed, dong_bo, quet))
    hien_thi_tien_trinh('viec_tn_thoi_tiet')
    ket = st.session_state.get(KHOA_TT)
    if ket is None:
        st.info('Chọn nguồn dữ liệu và cấu hình ở thanh bên rồi bấm "Chạy thực nghiệm".')
        return
    if 'MÔ PHỎNG' in ket['thong_tin']:
        st.warning('Dữ liệu mô phỏng chỉ để thử giao diện; số liệu thực nghiệm cho báo cáo hãy dùng dữ liệu Open-Meteo hoặc CSV thật.')
    hien_thi_ket_qua('hoi_quy', ket, 'thoi_tiet')
