import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

from src.application.main_mnist import DUONG_DAN_LUU
from src.core.chi_so_mnist import ma_tran_nham_lan, precision_recall_f1
from src.core.du_lieu_mnist import ChuanHoa, chia_tap, one_hot, tai_digits, tai_mnist
from core.mo_hinh import HAM_KICH_HOAT, CrossEntropyLoss, LopDense, MoHinhTuanTu
from src.core.xu_ly_anh import xu_ly_anh_nguoi_dung
from src.script_from_scratch.calculus_modules.calculus import softmax
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum

SO_LOP = 10


# ----------------------------------------------------------------------------- hàm hỗ trợ hiển thị
def anh_hien_thi(vector, canh):
    a = np.asarray(vector, float).reshape(canh, canh)
    a = (a - a.min()) / (a.max() - a.min() + 1e-12) * 255
    ti_le = max(1, 112 // canh)
    return np.kron(a, np.ones((ti_le, ti_le))).astype(np.uint8)


def hien_thi_luoi(danh_sach, so_cot=6):
    # danh_sach: [(anh, chu_thich), ...]
    for i in range(0, len(danh_sach), so_cot):
        cot = st.columns(so_cot)
        for c, (anh, nhan) in zip(cot, danh_sach[i:i + so_cot]):
            c.image(anh, caption=nhan, width=100)


def thong_ke(ten, a):
    return {'Bước': ten, 'Kích thước': str(a.shape), 'Nhỏ nhất': float(a.min()), 'Lớn nhất': float(a.max()),
            'Trung bình': float(a.mean()), 'Độ lệch chuẩn': float(a.std())}


def bang_nham_lan_html(cm):
    so_lop = len(cm)
    sai_lon_nhat = max(1, cm[~np.eye(so_lop, dtype=bool)].max())
    html = ['<table style="border-collapse:collapse;text-align:center;font-size:13px">']
    html.append('<tr><th style="padding:4px 8px">Thật \\ Đoán</th>'
                + ''.join(f'<th style="padding:4px 8px">{j}</th>' for j in range(so_lop)) + '</tr>')
    for i in range(so_lop):
        dong = f'<tr><th style="padding:4px 8px">{i}</th>'
        tong = max(1, cm[i].sum())
        for j in range(so_lop):
            if i == j:
                mau = f'rgba(46,160,67,{0.15 + 0.85 * cm[i, j] / tong:.2f})'
            elif cm[i, j] > 0:
                mau = f'rgba(220,50,47,{0.15 + 0.85 * cm[i, j] / sai_lon_nhat:.2f})'
            else:
                mau = 'transparent'
            dong += (f'<td style="padding:4px 8px;border:1px solid rgba(128,128,128,0.3);'
                     f'background:{mau}">{cm[i, j]}</td>')
        html.append(dong + '</tr>')
    html.append('</table>')
    return ''.join(html)


def ly_thuyet(mo_ta, *cong_thuc):
    with st.expander('Cơ sở lý thuyết (theo file tổng hợp)'):
        st.markdown(mo_ta)
        for ct in cong_thuc:
            st.latex(ct)


# ----------------------------------------------------------------------------- xây mô hình
@st.cache_resource(show_spinner=False)
def nap_du_lieu(ten):
    if ten == 'mnist':
        return tai_mnist()
    return tai_digits()


def tao_mo_hinh(so_dau_vao, cau_hinh, tocdohoc):
    mo_hinh = MoHinhTuanTu(so_dau_vao)
    for so_no_ron in cau_hinh['lop_an']:
        mo_hinh.them(LopDense(so_no_ron, cau_hinh['kich_hoat']))
    mo_hinh.them(LopDense(SO_LOP))
    mo_hinh.bien_dich(CrossEntropyLoss, SGDMomentum(tocdohoc=tocdohoc, lucquantinh=cau_hinh['momentum']))
    return mo_hinh


def bang_epoch(lich_su):
    so_lop = len(lich_su['chuan_grad'][0])
    du_lieu = {'Epoch': list(range(1, len(lich_su['loss']) + 1)),
               'Loss huấn luyện': lich_su['loss'],
               'Loss kiểm định': lich_su['val_loss'],
               'Acc kiểm định': lich_su['val_acc'],
               'Thời gian (s)': lich_su['thoi_gian']}
    for j in range(so_lop):
        du_lieu[f'‖∇W{j + 1}‖'] = [g[j] for g in lich_su['chuan_grad']]
    for j in range(so_lop):
        du_lieu[f'‖W{j + 1}‖'] = [w[j] for w in lich_su['chuan_trong_so']]
    return pd.DataFrame(du_lieu)


# ----------------------------------------------------------------------------- tab 7: huấn luyện
def doc_cau_hinh():
    cot1, cot2, cot3 = st.columns(3)
    with cot1:
        du_lieu = st.selectbox('Bộ dữ liệu', ['digits', 'mnist'], key='hl_du_lieu',
                               format_func=lambda t: 'Digits 8x8 (nhanh, có sẵn)' if t == 'digits'
                               else 'MNIST 28x28 (cần tải về)')
        so_pca = st.number_input('Số thành phần PCA (0 = không dùng)', min_value=0, max_value=784,
                                 value=0, step=10, key='hl_pca')
        lop_an = st.text_input('Các lớp ẩn, cách nhau bằng dấu phẩy', value='128,64', key='hl_lop_an')
    with cot2:
        kich_hoat = st.selectbox('Hàm kích hoạt của lớp ẩn', ['relu', 'tanh', 'sigmoid'], key='hl_kich_hoat')
        ds_lr = st.multiselect('Các tốc độ học để tinh chỉnh', [0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
                               default=[0.005, 0.01, 0.05, 0.1], key='hl_lr')
        epoch_tc = st.number_input('Số epoch cho mỗi lần tinh chỉnh', min_value=1, max_value=20,
                                   value=3, step=1, key='hl_epoch_tc')
    with cot3:
        epoch = st.number_input('Số epoch huấn luyện cuối', min_value=1, max_value=200,
                                value=20, step=1, key='hl_epoch')
        batch = st.selectbox('Kích thước mini-batch', [16, 32, 64, 128, 256], index=2, key='hl_batch')
        momentum = st.number_input('Lực quán tính (momentum)', min_value=0.0, max_value=0.99,
                                   value=0.9, step=0.05, key='hl_momentum')
    luu = st.checkbox('Lưu mô hình vào file sau khi huấn luyện', value=True, key='hl_luu')

    try:
        ds_lop_an = [int(s) for s in lop_an.split(',') if s.strip()]
        if not ds_lop_an or min(ds_lop_an) <= 0:
            raise ValueError
    except ValueError:
        st.error('Các lớp ẩn phải là số nguyên dương, ví dụ 128,64')
        return None
    if not ds_lr:
        st.error('Hãy chọn ít nhất một tốc độ học để tinh chỉnh')
        return None
    return {'du_lieu': du_lieu, 'pca': int(so_pca), 'lop_an': ds_lop_an, 'kich_hoat': kich_hoat,
            'ds_lr': sorted(ds_lr), 'epoch_tc': int(epoch_tc), 'epoch': int(epoch), 'batch': int(batch),
            'momentum': float(momentum), 'luu': luu}


def chay_quy_trinh(cau_hinh):
    kq = {'cau_hinh': cau_hinh}
    tien_do = st.progress(0)
    trang_thai = st.empty()
    tong_epoch = len(cau_hinh['ds_lr']) * cau_hinh['epoch_tc'] + cau_hinh['epoch']
    da_xong = [0]

    def cap_nhat_tien_do(epoch, lich_su):
        da_xong[0] += 1
        tien_do.progress(min(da_xong[0] / tong_epoch, 1.0))

    # ---- 1. dữ liệu
    trang_thai.info('Bước 1/6: nạp và chia dữ liệu (lần đầu với MNIST cần tải về nên sẽ lâu hơn)...')
    X_train, y_train, X_test, y_test = nap_du_lieu(cau_hinh['du_lieu'])
    X_tr, y_tr, X_tc, y_tc = chia_tap(X_train, y_train)
    so_dac_trung = X_tr.shape[1]
    canh = int(round(np.sqrt(so_dac_trung)))
    kq['b1'] = {
        'canh': canh,
        'bang_tap': pd.DataFrame({'Tập': ['Huấn luyện', 'Tinh chỉnh', 'Kiểm thử'],
                                  'Số mẫu': [len(X_tr), len(X_tc), len(X_test)],
                                  'Số điểm ảnh': [so_dac_trung] * 3,
                                  'Dùng để': ['Học trọng số', 'Chọn siêu tham số, theo dõi quá khớp',
                                              'Đánh giá cuối cùng (chỉ dùng một lần)']}),
        'phan_bo': pd.DataFrame({'Huấn luyện': np.bincount(y_tr, minlength=SO_LOP),
                                 'Tinh chỉnh': np.bincount(y_tc, minlength=SO_LOP),
                                 'Kiểm thử': np.bincount(y_test, minlength=SO_LOP)},
                                index=[str(i) for i in range(SO_LOP)]),
        'anh_mau': [(anh_hien_thi(X_tr[np.where(y_tr == c)[0][0]], canh), f'Số {c}') for c in range(SO_LOP)],
    }

    # ---- 2. xử lí dữ liệu
    trang_thai.info('Bước 2/6: chuẩn hoá dữ liệu (min-max, z-score, PCA nếu chọn)...')
    bo = ChuanHoa(cau_hinh['pca'] or None)
    X_tr_s = bo.fit_transform(X_tr)
    X_tc_s = bo.transform(X_tc)
    X_te_s = bo.transform(X_test)
    y_tr1, y_tc1, y_te1 = one_hot(y_tr), one_hot(y_tc), one_hot(y_test)
    so_dau_vao = X_tr_s.shape[1]

    mau = X_tr[:5000]
    mm = (mau - bo.x_min) / (bo.x_max - bo.x_min)
    z = (mm - bo.mu) / bo.sigma
    hang_thong_ke = [thong_ke('Dữ liệu gốc', mau), thong_ke('Sau min-max', mm), thong_ke('Sau z-score', z)]
    mm_vd = mm[0]
    z_vd = z[0]
    anh_vi_du = [(anh_hien_thi(mau[0], canh), 'Ảnh gốc'),
                 (anh_hien_thi(mm_vd, canh), 'Sau min-max'),
                 (anh_hien_thi(z_vd, canh), 'Sau z-score (đã kéo giãn để hiển thị)')]
    b2 = {'anh_mu_sigma': [(anh_hien_thi(bo.mu, canh), 'Trung bình μ của từng điểm ảnh'),
                           (anh_hien_thi(bo.sigma, canh), 'σ dùng để chia (σ quá nhỏ được đặt = 1)')],
          'pca_tich_luy': None}
    if bo.so_thanh_phan_pca:
        k = bo.pca.truc_chinh.shape[1]
        hang_thong_ke.append(thong_ke(f'Sau PCA (giữ {k} thành phần)', bo.pca.transform(z)))
        ma_hoa = bo.pca.transform(z_vd.reshape(1, -1))
        tai_tao = ma_hoa @ bo.pca.truc_chinh.T + bo.pca.trung_binh
        tai_tao = (tai_tao[0] * bo.sigma + bo.mu) * (bo.x_max - bo.x_min) + bo.x_min
        anh_vi_du.append((anh_hien_thi(tai_tao, canh), f'Tái tạo từ {k} thành phần PCA'))
        tich_luy = np.cumsum(bo.pca.ti_le_phuong_sai)
        so_ve = min(len(tich_luy), max(200, 2 * k))
        b2['pca_tich_luy'] = pd.DataFrame({'Tỉ lệ phương sai tích luỹ': tich_luy[:so_ve]},
                                          index=list(range(1, so_ve + 1)))
        b2['pca_giu_lai'] = float(tich_luy[k - 1])
        b2['pca_k'] = k
    b2['bang_thong_ke'] = pd.DataFrame(hang_thong_ke)
    b2['anh_vi_du'] = anh_vi_du
    kq['b2'] = b2

    # ---- 3. tinh chỉnh tốc độ học
    hang_tc, val_acc_tc, loss_tc = [], {}, {}
    tot_nhat, lr_tot = -1.0, cau_hinh['ds_lr'][0]
    for lr in cau_hinh['ds_lr']:
        trang_thai.info(f'Bước 3/6: tinh chỉnh, đang thử tốc độ học {lr}...')
        mo_hinh = tao_mo_hinh(so_dau_vao, cau_hinh, lr)
        bat_dau = time.time()
        ls = mo_hinh.huan_luyen(X_tr_s, y_tr1, so_epoch=cau_hinh['epoch_tc'], kich_thuoc_batch=cau_hinh['batch'],
                                du_lieu_kiem_dinh=(X_tc_s, y_tc1), verbose=0, sau_moi_epoch=cap_nhat_tien_do)
        phan_ky = (not np.isfinite(ls['loss'][-1])) or ls['val_acc'][-1] < 0.2
        hang_tc.append({'Tốc độ học': lr, 'Loss huấn luyện (epoch cuối)': ls['loss'][-1],
                        'Loss tinh chỉnh': ls['val_loss'][-1], 'Acc tinh chỉnh': float(ls['val_acc'][-1]),
                        'Thời gian (s)': time.time() - bat_dau,
                        'Nhận xét': 'phân kỳ, không học được' if phan_ky else ''})
        val_acc_tc[f'lr={lr}'] = ls['val_acc']
        loss_tc[f'lr={lr}'] = ls['loss']
        if ls['val_acc'][-1] > tot_nhat:
            tot_nhat, lr_tot = float(ls['val_acc'][-1]), lr
    chi_so_epoch = list(range(1, cau_hinh['epoch_tc'] + 1))
    kq['b3'] = {'bang': pd.DataFrame(hang_tc), 'val_acc': pd.DataFrame(val_acc_tc, index=chi_so_epoch),
                'loss': pd.DataFrame(loss_tc, index=chi_so_epoch), 'lr_tot': lr_tot, 'acc_tot': tot_nhat}

    # ---- 4. huấn luyện mô hình cuối
    trang_thai.info(f'Bước 4/6: huấn luyện mô hình cuối với tốc độ học {lr_tot}...')
    bang_live = st.empty()
    do_thi_live = st.empty()

    def cap_nhat_cuoi(epoch, ls):
        df = bang_epoch(ls)
        bang_live.dataframe(df)
        do_thi_live.line_chart(df.set_index('Epoch')[['Loss huấn luyện', 'Loss kiểm định']])
        cap_nhat_tien_do(epoch, ls)

    mo_hinh = tao_mo_hinh(so_dau_vao, cau_hinh, lr_tot)
    ls = mo_hinh.huan_luyen(X_tr_s, y_tr1, so_epoch=cau_hinh['epoch'], kich_thuoc_batch=cau_hinh['batch'],
                            du_lieu_kiem_dinh=(X_tc_s, y_tc1), verbose=0, sau_moi_epoch=cap_nhat_cuoi)
    bang_live.empty()
    do_thi_live.empty()
    mo_hinh.tinh_gradient(X_tr_s[:cau_hinh['batch']], y_tr1[:cau_hinh['batch']])
    kq['b4'] = {
        'lich_su': ls, 'bang_epoch': bang_epoch(ls), 'lr': lr_tot,
        'cac_lop': pd.DataFrame([{'Lớp': i + 1, 'Loại': f'Dense({lop.so_no_ron})',
                                  'Kích hoạt': lop.kich_hoat or 'tuyến tính (logits)',
                                  'Kích thước W': str(lop.W.shape), 'Số tham số': int(lop.W.size + lop.b.size)}
                                 for i, lop in enumerate(mo_hinh.cac_lop)]),
        'grad_cuoi': pd.DataFrame([{'Lớp': i + 1, 'Kích thước W': str(lop.W.shape),
                                    '‖∇W‖': float(np.linalg.norm(lop.dW)), 'max |∇W|': float(np.abs(lop.dW).max()),
                                    '‖∇b‖': float(np.linalg.norm(lop.db)),
                                    'Tỉ lệ ∇W bằng 0': float(np.mean(lop.dW == 0))}
                                   for i, lop in enumerate(mo_hinh.cac_lop)]),
    }

    # ---- 5. đánh giá trên tập kiểm thử
    trang_thai.info('Bước 5/6: đánh giá trên tập kiểm thử...')
    logits = mo_hinh.chay_xuoi(X_te_s)
    xac_suat = softmax(logits)
    y_dd = np.argmax(logits, axis=1)
    precision, recall, f1 = precision_recall_f1(y_test, y_dd, SO_LOP)
    cm = ma_tran_nham_lan(y_test, y_dd, SO_LOP)
    dung = y_dd == y_test
    do_tin_cay = xac_suat.max(axis=1)
    moc = np.linspace(0, 1, 11)
    nhan_moc = [f'{moc[i]:.1f}-{moc[i + 1]:.1f}' for i in range(10)]
    sai_nhieu = [(int(cm[i, j]), i, j) for i in range(SO_LOP) for j in range(SO_LOP) if i != j and cm[i, j] > 0]
    sai_nhieu.sort(reverse=True)
    chi_so_loi = np.where(~dung)[0][:12]
    kq['b5'] = {
        'loss': float(CrossEntropyLoss.chay_xuoi(logits, y_te1)), 'acc': float(dung.mean()),
        'macro': (float(precision.mean()), float(recall.mean()), float(f1.mean())),
        'bang_lop': pd.DataFrame({'Precision': precision, 'Recall': recall, 'F1': f1, 'Số mẫu': cm.sum(axis=1)},
                                 index=[str(i) for i in range(SO_LOP)]),
        'cm': cm,
        'cap_nham': pd.DataFrame([{'Chữ số thật': i, 'Bị đoán thành': j, 'Số ảnh': n} for n, i, j in sai_nhieu[:10]]),
        'do_tin_cay': pd.DataFrame({'Đoán đúng': np.histogram(do_tin_cay[dung], moc)[0],
                                    'Đoán sai': np.histogram(do_tin_cay[~dung], moc)[0]}, index=nhan_moc),
        'anh_loi': [(anh_hien_thi(X_test[i], canh),
                     f'thật {y_test[i]} → đoán {y_dd[i]} ({do_tin_cay[i]:.0%})') for i in chi_so_loi],
        'so_loi': int((~dung).sum()),
    }

    # ---- 6. triển khai
    trang_thai.info('Bước 6/6: lưu mô hình và kiểm tra tải lại...')
    kq['mo_hinh'] = mo_hinh
    kq['bo_chuan_hoa'] = bo
    kq['mau_kiem_thu'] = (X_test[:200].copy(), y_test[:200].copy())
    b6 = {'da_luu': False}
    if cau_hinh['luu']:
        thu_muc = os.path.dirname(DUONG_DAN_LUU)
        if thu_muc:
            os.makedirs(thu_muc, exist_ok=True)
        with open(DUONG_DAN_LUU, 'wb') as f:
            pickle.dump((bo, mo_hinh), f)
        with open(DUONG_DAN_LUU, 'rb') as f:
            bo_tai, mo_hinh_tai = pickle.load(f)
        y_dd_tai = mo_hinh_tai.du_doan(bo_tai.transform(X_test[:200]))
        b6 = {'da_luu': True, 'duong_dan': DUONG_DAN_LUU,
              'kich_thuoc_kb': os.path.getsize(DUONG_DAN_LUU) / 1024,
              'ti_le_khop': float(np.mean(y_dd_tai == y_dd[:200]))}
    xac_suat_5 = xac_suat[:5]
    b6['mau'] = [(anh_hien_thi(X_test[i], canh),
                  f'thật {y_test[i]} → đoán {y_dd[i]} ({xac_suat_5[i].max():.0%})') for i in range(5)]
    kq['b6'] = b6

    tien_do.empty()
    trang_thai.empty()
    return kq


def hien_thi_ket_qua(kq):
    cau_hinh = kq['cau_hinh']
    b1, b2, b3, b4, b5, b6 = kq['b1'], kq['b2'], kq['b3'], kq['b4'], kq['b5'], kq['b6']

    # ---- giai đoạn 1
    st.subheader('Giai đoạn 1: Tập dữ liệu đầu vào chia thành 3 tập')
    st.dataframe(b1['bang_tap'])
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Số ảnh của từng chữ số trong mỗi tập')
        st.bar_chart(b1['phan_bo'])
    with cot2:
        st.write('Mỗi chữ số một ảnh mẫu (tập huấn luyện)')
        hien_thi_luoi(b1['anh_mau'], so_cot=5)
    ly_thuyet('Mô hình được học bằng cách tối thiểu hoá rủi ro thực nghiệm trên tập huấn luyện. '
              'Tập tinh chỉnh (validation) để chọn siêu tham số và phát hiện quá khớp, '
              'tập kiểm thử chỉ dùng một lần ở cuối để đo khả năng tổng quát hoá.',
              r"R_{emp}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\ell\big(y_n,f(x_n,\theta)\big)")
    st.divider()

    # ---- giai đoạn 2
    st.subheader('Giai đoạn 2: Xử lí dữ liệu')
    st.write('Thống kê trên 5000 ảnh huấn luyện đầu tiên qua từng bước biến đổi')
    st.dataframe(b2['bang_thong_ke'])
    st.write('Một ảnh qua từng bước (ảnh được kéo giãn về 0-255 chỉ để hiển thị)')
    hien_thi_luoi(b2['anh_vi_du'], so_cot=4)
    hien_thi_luoi(b2['anh_mu_sigma'], so_cot=4)
    if b2['pca_tich_luy'] is not None:
        st.metric(f"PCA giữ {b2['pca_k']} thành phần", f"{b2['pca_giu_lai']:.2%} tổng phương sai")
        st.line_chart(b2['pca_tich_luy'])
    ly_thuyet('Các tham số (x_min, x_max, μ, σ, các trục chính của PCA) chỉ được học từ tập huấn luyện rồi '
              'dùng lại cho tập tinh chỉnh, tập kiểm thử và ảnh người dùng. '
              'PCA chiếu dữ liệu đã chuẩn hoá lên M vector riêng ứng với M trị riêng lớn nhất của ma trận hiệp phương sai (z* = Bᵀx*).',
              r"x^{*}=\frac{x-x_{\min}}{x_{\max}-x_{\min}}",
              r"x^{*}=\frac{x-\hat{\mu}}{\hat{\sigma}}",
              r"z^{*}=B^{\top}x^{*}")
    st.divider()

    # ---- giai đoạn 3
    st.subheader('Giai đoạn 3: Tinh chỉnh tốc độ học')
    st.dataframe(b3['bang'])
    st.success(f"Chọn tốc độ học {b3['lr_tot']} (độ chính xác tập tinh chỉnh {b3['acc_tot']:.4f})")
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Độ chính xác tập tinh chỉnh qua từng epoch')
        st.line_chart(b3['val_acc'])
    with cot2:
        st.write('Loss huấn luyện qua từng epoch')
        st.line_chart(b3['loss'])
    ly_thuyet('Bước học γ quá nhỏ thì hội tụ chậm, quá lớn thì bước vượt qua điểm tối ưu và có thể phân kỳ.',
              r"W\leftarrow W-\alpha\,\nabla_W L")
    st.divider()

    # ---- giai đoạn 4
    st.subheader('Giai đoạn 4: Huấn luyện mô hình cuối')
    st.write('Cấu trúc mạng')
    st.dataframe(b4['cac_lop'])
    st.write(f"Bảng theo từng epoch (tốc độ học {b4['lr']}): loss, độ chính xác, chuẩn gradient ‖∇W‖ "
             f"và chuẩn trọng số ‖W‖ của từng lớp")
    df = b4['bang_epoch']
    st.dataframe(df)
    chi_muc = df.set_index('Epoch')
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Loss huấn luyện và loss kiểm định')
        st.line_chart(chi_muc[['Loss huấn luyện', 'Loss kiểm định']])
        st.write('Chuẩn gradient ‖∇W‖ của từng lớp (trung bình các mini-batch trong epoch)')
        st.line_chart(chi_muc[[c for c in df.columns if c.startswith('‖∇W')]])
    with cot2:
        st.write('Độ chính xác tập kiểm định')
        st.line_chart(chi_muc[['Acc kiểm định']])
        st.write('Chuẩn trọng số ‖W‖ của từng lớp')
        st.line_chart(chi_muc[[c for c in df.columns if c.startswith('‖W')]])
    st.write('Gradient của một mini-batch sau khi huấn luyện xong, theo từng lớp')
    st.dataframe(b4['grad_cuoi'])
    st.caption('Loss huấn luyện giảm nhưng loss kiểm định tăng trở lại là dấu hiệu quá khớp (overfitting).')
    ly_thuyet('Lan truyền xuôi tính loss. Lan truyền ngược áp dụng quy tắc chuỗi từ đầu ra về đầu vào, '
              'tái sử dụng đạo hàm trung gian của tầng sau. Trọng số được cập nhật bằng Gradient Descent có quán tính '
              'trên từng mini-batch (SGD).',
              r"y=(f_K\circ f_{K-1}\circ\cdots\circ f_1)(x),\qquad a_l=\sigma(a_{l-1}W_l+b_l)",
              r"\frac{\partial L}{\partial W_l}=a_{l-1}^{\top}\delta_l,\qquad \delta_{l-1}=(\delta_l W_l^{\top})\odot\sigma'(z_{l-1})",
              r"v\leftarrow\gamma v+\alpha\nabla_W L,\qquad W\leftarrow W-v")
    st.divider()

    # ---- giai đoạn 5
    st.subheader('Giai đoạn 5: Đánh giá trên tập kiểm thử')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Accuracy', f"{b5['acc']:.4f}")
    c2.metric('Loss (cross-entropy)', f"{b5['loss']:.4f}")
    c3.metric('F1 trung bình', f"{b5['macro'][2]:.4f}")
    c4.metric('Số ảnh đoán sai', b5['so_loi'])
    st.write('Precision, Recall, F1 theo từng chữ số')
    st.dataframe(b5['bang_lop'])
    st.bar_chart(b5['bang_lop'][['Precision', 'Recall', 'F1']])
    st.write('Ma trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán; xanh = đoán đúng, đỏ = bị nhầm)')
    st.markdown(bang_nham_lan_html(b5['cm']), unsafe_allow_html=True)
    cot1, cot2 = st.columns(2)
    with cot1:
        st.write('Các cặp chữ số bị nhầm nhiều nhất')
        st.dataframe(b5['cap_nham'])
    with cot2:
        st.write('Độ tin cậy của mô hình khi đoán đúng và đoán sai')
        st.bar_chart(b5['do_tin_cay'])
    if b5['anh_loi']:
        st.write('Một số ảnh bị đoán sai')
        hien_thi_luoi(b5['anh_loi'], so_cot=6)
    ly_thuyet('Với hàm kích hoạt softmax ở đầu ra, mạng ước lượng xác suất có điều kiện P(Y=k | X=x). '
              'Cross-entropy là hàm mất mát cho bài toán phân loại.',
              r"p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad L=-\frac{1}{N}\sum_{n}\sum_{k}y_{nk}\log p_{nk},\qquad \frac{\partial L}{\partial z}=\frac{p-y}{N}",
              r"\text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}")
    st.divider()

    # ---- giai đoạn 6
    st.subheader('Giai đoạn 6: Triển khai mô hình')
    if b6['da_luu']:
        st.success(f"Đã lưu bộ chuẩn hoá và mô hình vào {b6['duong_dan']} ({b6['kich_thuoc_kb']:.1f} KB). "
                   f"Tải lại từ file và dự đoán 200 ảnh kiểm thử đầu tiên khớp {b6['ti_le_khop']:.0%} với mô hình trong bộ nhớ.")
    else:
        st.info('Chưa lưu mô hình ra file (đang bỏ chọn ô lưu). Mô hình vẫn dùng được ở tab dự đoán trong phiên này.')
    st.write('Dự đoán thử 5 ảnh đầu tiên của tập kiểm thử')
    hien_thi_luoi(b6['mau'], so_cot=5)
    st.info('Sang tab "8. Dự đoán ảnh" để tải ảnh của bạn lên và xem mô hình dự đoán.')


def hien_thi_huan_luyen_mnist():
    st.header('Huấn luyện mô hình theo từng giai đoạn')
    st.caption('Mỗi giai đoạn trong sơ đồ (chia dữ liệu, xử lí, tinh chỉnh, huấn luyện, đánh giá, triển khai) '
               'đều xuất bảng số liệu và đồ thị riêng. Kết quả được giữ lại trong phiên làm việc.')
    cau_hinh = doc_cau_hinh()
    if cau_hinh is not None and st.button('Bắt đầu huấn luyện', type='primary', key='hl_bat_dau'):
        st.session_state['kq_huan_luyen'] = chay_quy_trinh(cau_hinh)
    kq = st.session_state.get('kq_huan_luyen')
    if kq is None:
        st.info('Chọn cấu hình rồi bấm "Bắt đầu huấn luyện". Bộ digits chạy trong vài giây, MNIST cần vài phút.')
        return
    hien_thi_ket_qua(kq)


# ----------------------------------------------------------------------------- tab 8: dự đoán
def lay_mo_hinh():
    kq = st.session_state.get('kq_huan_luyen')
    if kq is not None:
        return kq['bo_chuan_hoa'], kq['mo_hinh'], 'mô hình vừa huấn luyện ở tab 7'
    if os.path.exists(DUONG_DAN_LUU):
        try:
            with open(DUONG_DAN_LUU, 'rb') as f:
                bo, mo_hinh = pickle.load(f)
            return bo, mo_hinh, f'mô hình đã lưu trong {DUONG_DAN_LUU}'
        except Exception as loi:
            st.error(f'Không đọc được {DUONG_DAN_LUU} ({loi}). File có thể được lưu bằng cấu trúc thư mục cũ, '
                     f'hãy huấn luyện lại ở tab 7.')
    return None, None, None


def du_doan_vector(bo, mo_hinh, vector):
    x = bo.transform(np.asarray(vector, float).reshape(1, -1))
    logits = mo_hinh.chay_xuoi(x)
    return x, logits[0], softmax(logits)[0]


def cac_buoc_chuan_hoa(bo, vector):
    buoc = [('Vector đầu vào (thang giá trị của dữ liệu huấn luyện)', vector)]
    mm = (vector - bo.x_min) / (bo.x_max - bo.x_min)
    buoc.append(('Sau min-max', mm))
    z = (mm - bo.mu) / bo.sigma
    buoc.append(('Sau z-score', z))
    if bo.so_thanh_phan_pca:
        buoc.append((f'Sau PCA (giữ {bo.pca.truc_chinh.shape[1]} thành phần)', bo.pca.transform(z)))
    return buoc


def hien_thi_chi_tiet(bo, mo_hinh, canh, vector, ket_qua_anh, nhan_that):
    vector = np.asarray(vector, float).reshape(1, -1)

    st.subheader('Giai đoạn 1: Tiền xử lí ảnh')
    if ket_qua_anh is not None:
        dao = 'có' if ket_qua_anh['dao_mau'] else 'không'
        hien_thi_luoi([(ket_qua_anh['goc'], f"Ảnh gốc {ket_qua_anh['goc'].shape[1]}x{ket_qua_anh['goc'].shape[0]}"),
                       (np.clip(ket_qua_anh['xam'], 0, 255).astype(np.uint8), 'Ảnh xám'),
                       (np.clip(ket_qua_anh['sach'], 0, 255).astype(np.uint8), f'Đảo màu: {dao}, bỏ nền'),
                       (np.clip(ket_qua_anh['chu_so'], 0, 255).astype(np.uint8), 'Cắt sát chữ số'),
                       (anh_hien_thi(ket_qua_anh['khung'], canh), f'Đưa về {canh}x{canh}, căn giữa')], so_cot=5)
    else:
        st.write('Ảnh mẫu lấy trực tiếp từ tập kiểm thử nên bỏ qua bước tiền xử lí ảnh.')
        hien_thi_luoi([(anh_hien_thi(vector, canh), f'Ảnh {canh}x{canh}')], so_cot=5)

    st.subheader('Giai đoạn 2: Chuẩn hoá bằng tham số học từ tập huấn luyện')
    cac_buoc = cac_buoc_chuan_hoa(bo, vector)
    st.dataframe(pd.DataFrame([thong_ke(ten, a) for ten, a in cac_buoc]))
    if not bo.so_thanh_phan_pca:
        hien_thi_luoi([(anh_hien_thi(a, canh), ten) for ten, a in cac_buoc], so_cot=4)

    x, logits, xac_suat = du_doan_vector(bo, mo_hinh, vector)

    st.subheader('Giai đoạn 3: Lan truyền xuôi qua từng lớp')
    hang = []
    for i, lop in enumerate(mo_hinh.cac_lop, start=1):
        z = lop.z
        a = HAM_KICH_HOAT[lop.kich_hoat][0](z)
        dong = {'Lớp': i, 'Loại': f'Dense({lop.so_no_ron})', 'Kích hoạt': lop.kich_hoat or 'tuyến tính (logits)',
                'z nhỏ nhất': float(z.min()), 'z trung bình': float(z.mean()), 'z lớn nhất': float(z.max()),
                'Tỉ lệ nơ-ron có a > 0': float((a > 0).mean()) if lop.kich_hoat == 'relu' else None}
        hang.append(dong)
    st.dataframe(pd.DataFrame(hang))
    for i, lop in enumerate(mo_hinh.cac_lop, start=1):
        a = HAM_KICH_HOAT[lop.kich_hoat][0](lop.z)[0]
        ten = f'Lớp {i}: đầu ra a của {len(a)} nơ-ron' if lop.kich_hoat else f'Lớp {i}: logits z của 10 chữ số'
        with st.expander(ten, expanded=(lop.kich_hoat is None)):
            st.bar_chart(pd.DataFrame({'giá trị': a}, index=[str(j) for j in range(len(a))]))

    st.subheader('Giai đoạn 4: Softmax và kết quả dự đoán')
    du_doan = int(np.argmax(xac_suat))
    thu_tu = np.argsort(xac_suat)[::-1]
    c1, c2 = st.columns(2)
    c1.metric('Chữ số dự đoán', du_doan)
    c2.metric('Độ tin cậy', f'{xac_suat[du_doan]:.2%}')
    bang = pd.DataFrame({'Logit z': logits, 'Xác suất p': xac_suat}, index=[str(k) for k in range(SO_LOP)])
    cot1, cot2 = st.columns(2)
    with cot1:
        st.dataframe(bang)
    with cot2:
        st.bar_chart(bang[['Xác suất p']])
    st.write('Ba khả năng cao nhất')
    st.dataframe(pd.DataFrame({'Hạng': [1, 2, 3], 'Chữ số': [int(k) for k in thu_tu[:3]],
                               'Xác suất': [float(xac_suat[k]) for k in thu_tu[:3]]}))

    if not bo.so_thanh_phan_pca:
        d_logit = np.eye(SO_LOP)[du_doan].reshape(1, -1)
        for lop in reversed(mo_hinh.cac_lop):
            d_logit = lop.chay_nguoc(d_logit)
        st.write('Điểm ảnh nào ảnh hưởng nhiều nhất đến dự đoán: |∂z_dự_đoán / ∂x| tính bằng lan truyền ngược')
        hien_thi_luoi([(anh_hien_thi(np.abs(d_logit[0]), canh), 'Độ nhạy theo điểm ảnh (sáng = ảnh hưởng nhiều)')],
                      so_cot=4)

    if nhan_that is not None:
        st.subheader('Giai đoạn 5: Đánh giá so với nhãn thật')
        p_that = float(xac_suat[nhan_that])
        hang_ap_dung = int(np.where(thu_tu == nhan_that)[0][0]) + 1
        st.dataframe(pd.DataFrame([{'Nhãn thật': nhan_that, 'Dự đoán': du_doan,
                                    'Kết quả': 'ĐÚNG' if nhan_that == du_doan else 'SAI',
                                    'Xác suất của nhãn thật': p_that,
                                    'Loss cross-entropy = -log p': float(-np.log(p_that + 1e-12)),
                                    'Hạng của nhãn thật': hang_ap_dung}]))
    ly_thuyet('Ảnh đi qua chuỗi hàm hợp f_K ∘ … ∘ f_1. Lớp cuối cho logits z, softmax đổi logits thành xác suất. '
              'Cross-entropy của một ảnh với nhãn thật y là -log p_y.',
              r"a_l=\sigma(a_{l-1}W_l+b_l),\qquad p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}",
              r"\ell=-\log p_{y}")


def hien_thi_du_doan_mnist():
    st.header('Dự đoán chữ số viết tay từ ảnh của bạn')
    bo, mo_hinh, nguon = lay_mo_hinh()
    if mo_hinh is None:
        st.warning('Chưa có mô hình. Hãy huấn luyện ở tab 7 (hoặc chạy main.py để tạo file mô hình) trước.')
        return
    so_dac_trung = bo.mu.shape[0]
    canh = int(round(np.sqrt(so_dac_trung)))
    if canh * canh != so_dac_trung:
        st.error('Mô hình này không nhận ảnh vuông nên trang này chưa hỗ trợ.')
        return
    st.success(f'Đang dùng {nguon}. Mô hình nhận ảnh {canh}x{canh} điểm ảnh, '
               f'chữ trắng trên nền đen (ảnh chữ đen nền trắng sẽ được tự đảo màu).')

    cot1, cot2 = st.columns(2)
    with cot1:
        tep_tai = st.file_uploader('Tải một hoặc nhiều ảnh chữ số', type=['png', 'jpg', 'jpeg', 'bmp', 'webp'],
                                   accept_multiple_files=True, key='dd_tep')
    with cot2:
        che_do_dao = st.radio('Đảo màu', ['Tự động', 'Không đảo', 'Đảo'], key='dd_dao')
    dao = {'Tự động': None, 'Không đảo': False, 'Đảo': True}[che_do_dao]

    danh_sach, loi_tep = [], []
    for tep in tep_tai or []:
        try:
            ket_qua = xu_ly_anh_nguoi_dung(tep, canh, bo.x_min, bo.x_max, dao)
            danh_sach.append({'ten': tep.name, 'anh': ket_qua, 'vector': ket_qua['vector'], 'nhan': None})
        except Exception as loi:
            loi_tep.append(f'{tep.name}: {loi}')
    for thong_bao in loi_tep:
        st.warning(thong_bao)

    kq_huan_luyen = st.session_state.get('kq_huan_luyen')
    if not danh_sach and kq_huan_luyen is not None and kq_huan_luyen['b1']['canh'] == canh:
        X_mau, y_mau = kq_huan_luyen['mau_kiem_thu']
        if st.checkbox('Chưa có ảnh? Dùng thử một ảnh mẫu từ tập kiểm thử', key='dd_dung_mau'):
            vi_tri = st.slider('Chỉ số ảnh mẫu', min_value=0, max_value=len(X_mau) - 1, value=0, key='dd_vi_tri')
            danh_sach.append({'ten': f'Ảnh mẫu #{vi_tri}', 'anh': None, 'vector': X_mau[vi_tri],
                              'nhan': int(y_mau[vi_tri])})

    if not danh_sach:
        st.info('Hãy tải ảnh lên để xem mô hình dự đoán và từng giai đoạn tính toán.')
        return

    st.subheader('Kết quả dự đoán')
    hang = []
    for muc in danh_sach:
        _, _, xac_suat = du_doan_vector(bo, mo_hinh, muc['vector'])
        thu_tu = np.argsort(xac_suat)[::-1]
        hang.append({'Ảnh': muc['ten'], 'Dự đoán': int(thu_tu[0]), 'Độ tin cậy': float(xac_suat[thu_tu[0]]),
                     'Khả năng thứ hai': int(thu_tu[1]), 'Xác suất thứ hai': float(xac_suat[thu_tu[1]])})
    st.dataframe(pd.DataFrame(hang))

    chon = 0
    if len(danh_sach) > 1:
        chon = st.selectbox('Xem chi tiết từng giai đoạn của ảnh', list(range(len(danh_sach))),
                            format_func=lambda i: danh_sach[i]['ten'], key='dd_chon')
    muc = danh_sach[chon]
    nhan_that = muc['nhan']
    if nhan_that is None:
        lua_chon = st.selectbox('Nhãn thật của ảnh (nếu bạn biết, để đánh giá)', ['Không biết'] + list(range(SO_LOP)),
                                key=f'dd_nhan_{chon}')
        nhan_that = None if lua_chon == 'Không biết' else int(lua_chon)
    hien_thi_chi_tiet(bo, mo_hinh, canh, muc['vector'], muc['anh'], nhan_that)
