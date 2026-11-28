import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

from src.application.giao_dien_chung import ViecNen, bat_dau_viec, hero, hien_thi_tien_trinh, nhom_thong_so,nut_dieu_khien, o_chon, o_chu, o_nhieu_chon, o_so, o_tich, the_kpi
from src.application.giai_thich import SO_BUOC_PHAT_LAI, bang_softmax, chon_dong, giai_thich_epoch,hien_thi_buoc_cap_nhat, hien_thi_no_ron, hien_thi_thong_tin_mo_hinh
from src.application.theo_doi_ham import TheoDoiHam, hien_thi_ham_da_dung, hien_thi_tong_hop
from src.core.chi_so import ma_tran_nham_lan, precision_recall_f1
from src.core.du_lieu_mnist import ChuanHoa, chia_tap, one_hot, tai_digits, tai_mnist
from src.core.mo_hinh_mnist import HAM_KICH_HOAT, CrossEntropyLoss, LopDense, MoHinhTuanTu
from src.core.so_sanh_pca import so_sanh_pca_svd
from src.core.xu_ly_anh import xu_ly_anh_nguoi_dung
from src.script_from_scratch.calculus_modules.calculus import softmax
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum

DUONG_DAN_LUU = 'models/mo_hinh_mnist_da_luu.pkl'
SO_LOP = 10
TEN_GIAI_DOAN = {'b1': 'Giai đoạn 1', 'b2': 'Giai đoạn 2', 'b3': 'Giai đoạn 3', 'b4': 'Giai đoạn 4',
                 'b5': 'Giai đoạn 5', 'b6': 'Giai đoạn 6'}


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


def lay_gia_tri(a, vi_tri):
    a = np.asarray(a, float).reshape(-1)
    return float(a[vi_tri]) if a.size > 1 else float(a[0])


def giai_thich_diem_anh(kq):
    bo, canh, vi_du = kq['bo_chuan_hoa'], kq['b1']['canh'], kq['b2']['vi_du_goc']
    st.markdown('**Chọn một điểm ảnh để xem nó được chuẩn hoá như thế nào** (ảnh gốc đầu tiên của tập mẫu)')
    cot1, cot2 = st.columns(2)
    with cot1:
        hang = int(st.slider('Hàng của điểm ảnh', 0, canh - 1, canh // 2, key='hl_gt_hang'))
    with cot2:
        cot = int(st.slider('Cột của điểm ảnh', 0, canh - 1, canh // 2, key='hl_gt_cot'))
    p = hang * canh + cot
    x = float(vi_du[p])
    x_min, x_max = lay_gia_tri(bo.x_min, p), lay_gia_tri(bo.x_max, p)
    mu, sigma = lay_gia_tri(bo.mu, p), lay_gia_tri(bo.sigma, p)
    mm = (x - x_min) / (x_max - x_min) if x_max > x_min else 0.0
    z = (mm - mu) / sigma
    st.latex(rf"x^{{*}}=\frac{{x-x_{{\min}}}}{{x_{{\max}}-x_{{\min}}}}=\frac{{{x:.4f}-{x_min:.4f}}}{{{x_max:.4f}-{x_min:.4f}}}={mm:.4f}")
    st.latex(rf"z=\frac{{x^{{*}}-\mu}}{{\sigma}}=\frac{{{mm:.4f}-{mu:.4f}}}{{{sigma:.4f}}}={z:.4f}")
    st.caption(f'Điểm ảnh số {p} (hàng {hang}, cột {cot}). μ và σ của điểm ảnh này do ThongKeMoTa.chuan_hoa_z_score '
               f'(statistic.py) tính trên tập huấn luyện; min-max là code của dự án.')


def giai_thich_chi_so_lop(cm, c):
    tp = int(cm[c, c])
    fp = int(cm[:, c].sum() - tp)
    fn = int(cm[c].sum() - tp)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    st.markdown(f'**Chữ số {c}**: TP = {tp} (ảnh số {c} đoán đúng), FP = {fp} (ảnh số khác bị đoán thành {c}), '
                f'FN = {fn} (ảnh số {c} bị đoán thành số khác)')
    st.latex(rf"\text{{Precision}}=\frac{{TP}}{{TP+FP}}=\frac{{{tp}}}{{{tp}+{fp}}}={precision:.4f}")
    st.latex(rf"\text{{Recall}}=\frac{{TP}}{{TP+FN}}=\frac{{{tp}}}{{{tp}+{fn}}}={recall:.4f}")
    st.latex(rf"F_1=\frac{{2PR}}{{P+R}}=\frac{{2\cdot{precision:.4f}\cdot{recall:.4f}}}{{{precision:.4f}+{recall:.4f}}}={f1:.4f}")


def giai_thich_cap_nham(kq, dong):
    b5 = kq['b5']
    hang = b5['cap_nham'].iloc[dong]
    that, doan = int(hang['Chữ số thật']), int(hang['Bị đoán thành'])
    X_test = nap_du_lieu(kq['cau_hinh']['du_lieu'])[2]
    chi_so = np.where((b5['y_test'] == that) & (b5['y_dd'] == doan))[0]
    canh = kq['b1']['canh']
    st.markdown(f'**Các ảnh số {that} bị đoán thành {doan}** ({len(chi_so)} ảnh, hiển thị tối đa 12)')
    hien_thi_luoi([(anh_hien_thi(X_test[i], canh), f'#{i}: p({doan}) = {softmax(b5["logits"][i])[doan]:.0%}')
                   for i in chi_so[:12]], so_cot=6)
    i_chon = int(st.selectbox('Chọn một ảnh để xem softmax tính ra xác suất như thế nào', [int(i) for i in chi_so[:12]],
                              key='hl_gt_anh', format_func=lambda i: f'Ảnh #{i}'))
    bang = bang_softmax(b5['logits'][i_chon])
    st.dataframe(bang)
    p_that = float(bang['Xác suất p_k'][that])
    st.latex(rf"p_k=\frac{{e^{{z_k-\max z}}}}{{\sum_j e^{{z_j-\max z}}}},\qquad L=-\log p_{{{that}}}=-\log({p_that:.6f})={-np.log(p_that + 1e-12):.4f}")
    st.caption('softmax là hàm tự viết trong calculus.py; CrossEntropyLoss gọi nó rồi lấy -log xác suất của nhãn thật.')


# ----------------------------------------------------------------------------- tab huấn luyện (mục B)
def doc_cau_hinh():
    nhom_thong_so('Dữ liệu')
    du_lieu = o_chon('Bộ dữ liệu', ['digits', 'mnist'], 'hl_du_lieu', 'digits',
                     format_func=lambda t: 'Digits 8x8 (nhanh, có sẵn)' if t == 'digits' else 'MNIST 28x28 (cần tải về)')
    so_pca = o_so('Số thành phần PCA (0 = không dùng)', 'hl_pca', 0, min_value=0, max_value=784, step=10)
    nhom_thong_so('Kiến trúc mạng')
    lop_an = o_chu('Các lớp ẩn, cách nhau bằng dấu phẩy', 'hl_lop_an', '128,64')
    kich_hoat = o_chon('Hàm kích hoạt của lớp ẩn', ['relu', 'tanh', 'sigmoid'], 'hl_kich_hoat', 'relu')
    nhom_thong_so('Tinh chỉnh tốc độ học')
    ds_lr = o_nhieu_chon('Các tốc độ học để thử', [0.001, 0.005, 0.01, 0.02, 0.05, 0.1], 'hl_lr', [0.005, 0.01, 0.05, 0.1])
    epoch_tc = o_so('Số epoch cho mỗi lần thử', 'hl_epoch_tc', 3, min_value=1, max_value=20, step=1)
    nhom_thong_so('Huấn luyện cuối')
    epoch = o_so('Số epoch', 'hl_epoch', 20, min_value=1, max_value=200, step=1)
    batch = o_chon('Kích thước mini-batch', [16, 32, 64, 128, 256], 'hl_batch', 64)
    momentum = o_so('Lực quán tính (momentum)', 'hl_momentum', 0.9, min_value=0.0, max_value=0.99, step=0.05)
    luu = o_tich('Lưu mô hình vào file sau khi huấn luyện', 'hl_luu', True)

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


def chay_quy_trinh(cau_hinh, viec=None):
    # viec: ViecNen nhận tiến độ; chạy đồng bộ khi không truyền (dùng cho kiểm thử)
    td = TheoDoiHam()
    try:
        return chay_cac_giai_doan(cau_hinh, td, viec or ViecNen('mnist'))
    finally:
        td.dung()


def chay_cac_giai_doan(cau_hinh, td, viec):
    kq = {'cau_hinh': cau_hinh, 'ham': {}}
    tien_do, trang_thai, live = viec.bao_tien_do, viec.bao_trang_thai, viec.bao_live
    dang_chay = {'mo_hinh': None, 'nhan': '', 'so_epoch': 1}
    tong_epoch = len(cau_hinh['ds_lr']) * cau_hinh['epoch_tc'] + cau_hinh['epoch']
    da_xong = [0]

    def cap_nhat_tien_do(epoch, lich_su):
        da_xong[0] += 1
        tien_do.progress(min(da_xong[0] / tong_epoch, 1.0))
        if dang_chay['mo_hinh'] is not None:
            live.cap_nhat(lich_su, dang_chay['mo_hinh'].cac_lop, dang_chay['nhan'], dang_chay['so_epoch'])

    # ---- 1. dữ liệu
    td.bat_dau()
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

    kq['ham']['b1'] = td.ket_thuc()

    # ---- 2. xử lí dữ liệu
    td.bat_dau()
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
          'pca_tich_luy': None, 'so_sanh_svd': None}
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
        b2['so_sanh_svd'] = so_sanh_pca_svd(z, k)
        b2['pca_k'] = k
    b2['bang_thong_ke'] = pd.DataFrame(hang_thong_ke)
    b2['anh_vi_du'] = anh_vi_du
    b2['vi_du_goc'] = mau[0]
    kq['b2'] = b2
    kich = min(cau_hinh['batch'], len(X_tr_s))
    so_buoc = max(1, min(SO_BUOC_PHAT_LAI, len(X_tr_s) // kich))
    thu_tu_dau = np.random.default_rng(0).permutation(len(X_tr_s))[:so_buoc * kich]
    kq['phat_lai'] = {'X': X_tr_s[thu_tu_dau], 'y': y_tr1[thu_tu_dau], 'kich_thuoc': kich, 'so_buoc': so_buoc,
                      'so_dau_vao': so_dau_vao}

    kq['ham']['b2'] = td.ket_thuc()

    # ---- 3. tinh chỉnh tốc độ học
    td.bat_dau()
    hang_tc, val_acc_tc, loss_tc = [], {}, {}
    tot_nhat, lr_tot = -1.0, cau_hinh['ds_lr'][0]
    for lr in cau_hinh['ds_lr']:
        trang_thai.info(f'Bước 3/6: tinh chỉnh, đang thử tốc độ học {lr}...')
        mo_hinh = tao_mo_hinh(so_dau_vao, cau_hinh, lr)
        dang_chay.update(mo_hinh=mo_hinh, nhan=f'Tinh chỉnh lr={lr}', so_epoch=cau_hinh['epoch_tc'])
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

    kq['ham']['b3'] = td.ket_thuc()

    # ---- 4. huấn luyện mô hình cuối
    td.bat_dau()
    trang_thai.info(f'Bước 4/6: huấn luyện mô hình cuối với tốc độ học {lr_tot}...')
    mo_hinh = tao_mo_hinh(so_dau_vao, cau_hinh, lr_tot)
    dang_chay.update(mo_hinh=mo_hinh, nhan='Huấn luyện cuối', so_epoch=cau_hinh['epoch'])
    ls = mo_hinh.huan_luyen(X_tr_s, y_tr1, so_epoch=cau_hinh['epoch'], kich_thuoc_batch=cau_hinh['batch'],
                            du_lieu_kiem_dinh=(X_tc_s, y_tc1), verbose=0, sau_moi_epoch=cap_nhat_tien_do)
    live.xoa()
    dang_chay['mo_hinh'] = None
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

    kq['ham']['b4'] = td.ket_thuc()

    # ---- 5. đánh giá trên tập kiểm thử
    td.bat_dau()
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
        'y_test': y_test, 'y_dd': y_dd, 'logits': logits,
    }

    kq['ham']['b5'] = td.ket_thuc()

    # ---- 6. triển khai
    td.bat_dau()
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

    kq['ham']['b6'] = td.ket_thuc()

    tien_do.empty()
    trang_thai.empty()
    return kq


def hien_thi_ket_qua(kq):
    cau_hinh = kq['cau_hinh']
    b1, b2, b3, b4, b5, b6 = kq['b1'], kq['b2'], kq['b3'], kq['b4'], kq['b5'], kq['b6']
    ham = kq.get('ham', {})

    # ---- giai đoạn 1
    cac_tab = st.tabs(['1 · Dữ liệu', '2 · Xử lí', '3 · Tinh chỉnh', '4 · Huấn luyện', '5 · Đánh giá', '6 · Triển khai'])
    with cac_tab[0]:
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
        hien_thi_ham_da_dung(ham.get('b1'), 'Chia tập (chia_tap) và mã hoá one-hot (one_hot) là code của dự án trong du_lieu_mnist.py.')

    with cac_tab[1]:
        st.subheader('Giai đoạn 2: Xử lí dữ liệu')
        st.write('Thống kê trên 5000 ảnh huấn luyện đầu tiên qua từng bước biến đổi')
        st.dataframe(b2['bang_thong_ke'])
        st.write('Một ảnh qua từng bước (ảnh được kéo giãn về 0-255 chỉ để hiển thị)')
        hien_thi_luoi(b2['anh_vi_du'], so_cot=4)
        hien_thi_luoi(b2['anh_mu_sigma'], so_cot=4)
        if b2['pca_tich_luy'] is not None:
            st.metric(f"PCA giữ {b2['pca_k']} thành phần", f"{b2['pca_giu_lai']:.2%} tổng phương sai")
            st.line_chart(b2['pca_tich_luy'])
        if b2['so_sanh_svd'] is not None:
            ss = b2['so_sanh_svd']
            st.write(f"PCA bằng SVD (hàm giam_chieu_pca_voi_svd tự viết) so với PCA bằng hiệp phương sai, "
                     f"trên {ss['so_mau']} ảnh đầu và {ss['k']} thành phần đầu")
            st.dataframe(pd.DataFrame(ss['bang']))
            st.caption(f"Thời gian: SVD tự viết {ss['thoi_gian_svd']:.2f}s, hiệp phương sai {ss['thoi_gian_cov']:.3f}s. "
                       '|cos| = 1 nghĩa là hai cách cho cùng một trục chính (khác nhau nhiều nhất là dấu).')
        giai_thich_diem_anh(kq)
        ly_thuyet('Các tham số (x_min, x_max, μ, σ, các trục chính của PCA) chỉ được học từ tập huấn luyện rồi '
                  'dùng lại cho tập tinh chỉnh, tập kiểm thử và ảnh người dùng. '
                  'PCA chiếu dữ liệu đã chuẩn hoá lên M vector riêng ứng với M trị riêng lớn nhất của ma trận hiệp phương sai (z* = Bᵀx*).',
                  r"x^{*}=\frac{x-x_{\min}}{x_{\max}-x_{\min}}",
                  r"x^{*}=\frac{x-\hat{\mu}}{\hat{\sigma}}",
                  r"z^{*}=B^{\top}x^{*}")
        hien_thi_ham_da_dung(ham.get('b2'), 'Min-max là code của dự án; z-score gọi ThongKeMoTa.chuan_hoa_z_score; PCA gọi XacSuat.ma_tran_hiep_phuong_sai '
                             'rồi dùng np.linalg.eigh của NumPy để tìm trị riêng. Khi bật PCA, phần so sánh bằng SVD gọi '
                             'DaiSoTuyenTinh.giam_chieu_pca_voi_svd (kéo theo svd_loai_bo, chuyển vị và nhân ma trận).')

    with cac_tab[2]:
        st.subheader('Giai đoạn 3: Tinh chỉnh tốc độ học')
        dong_lr = chon_dong(b3['bang'], 'hl_chon_lr', 'Bấm vào một tốc độ học để xem bước cập nhật trọng số đầu tiên với tốc độ đó.')
        if dong_lr is not None and 'phat_lai' in kq:
            lr_xem = float(b3['bang']['Tốc độ học'].iloc[dong_lr])
            pl = kq['phat_lai']
            st.markdown(f'**Các bước cập nhật trọng số đầu tiên với tốc độ học α = {lr_xem}**')
            hien_thi_buoc_cap_nhat(pl, lambda: tao_mo_hinh(pl['so_dau_vao'], cau_hinh, lr_xem), 'hl_pl3')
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
        hien_thi_ham_da_dung(ham.get('b3'), 'Mỗi lần thử một tốc độ học tạo một SGDMomentum mới; lan truyền xuôi và ngược gọi hàm kích hoạt và đạo hàm của chúng; softmax nằm trong CrossEntropyLoss.')

    with cac_tab[3]:
        st.subheader('Giai đoạn 4: Huấn luyện mô hình cuối')
        st.write('Cấu trúc mạng')
        st.dataframe(b4['cac_lop'])
        st.write(f"Bảng theo từng epoch (tốc độ học {b4['lr']}): loss, độ chính xác, chuẩn gradient ‖∇W‖ "
                 f"và chuẩn trọng số ‖W‖ của từng lớp")
        df = b4['bang_epoch']
        dong_ep = chon_dong(df, 'hl_chon_epoch', 'Bấm vào một epoch để xem chi tiết.')
        if dong_ep is not None:
            giai_thich_epoch(df, dong_ep)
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
        if 'phat_lai' in kq:
            pl = kq['phat_lai']
            st.markdown('**Trọng số được cập nhật như thế nào**')
            st.caption('Phát lại đúng các bước cập nhật đầu tiên của epoch 1 (cùng khởi tạo, cùng thứ tự mini-batch) '
                       'để thấy từng con số tạo ra trọng số mới.')
            hien_thi_buoc_cap_nhat(pl, lambda: tao_mo_hinh(pl['so_dau_vao'], cau_hinh, b4['lr']), 'hl_pl4')
        st.write('Gradient của một mini-batch sau khi huấn luyện xong, theo từng lớp')
        st.dataframe(b4['grad_cuoi'])
        st.caption('Loss huấn luyện giảm nhưng loss kiểm định tăng trở lại là dấu hiệu quá khớp (overfitting).')
        ly_thuyet('Lan truyền xuôi tính loss. Lan truyền ngược áp dụng quy tắc chuỗi từ đầu ra về đầu vào, '
                  'tái sử dụng đạo hàm trung gian của tầng sau. Trọng số được cập nhật bằng Gradient Descent có quán tính '
                  'trên từng mini-batch (SGD).',
                  r"y=(f_K\circ f_{K-1}\circ\cdots\circ f_1)(x),\qquad a_l=\sigma(a_{l-1}W_l+b_l)",
                  r"\frac{\partial L}{\partial W_l}=a_{l-1}^{\top}\delta_l,\qquad \delta_{l-1}=(\delta_l W_l^{\top})\odot\sigma'(z_{l-1})",
                  r"v\leftarrow\gamma v+\alpha\nabla_W L,\qquad W\leftarrow W-v")
        hien_thi_ham_da_dung(ham.get('b4'), 'Chuẩn gradient và chuẩn trọng số tính bằng np.linalg.norm của NumPy, không dùng chuan_l2 của thư viện.')

    with cac_tab[4]:
        st.subheader('Giai đoạn 5: Đánh giá trên tập kiểm thử')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Accuracy', f"{b5['acc']:.4f}")
        c2.metric('Loss (cross-entropy)', f"{b5['loss']:.4f}")
        c3.metric('F1 trung bình', f"{b5['macro'][2]:.4f}")
        c4.metric('Số ảnh đoán sai', b5['so_loi'])
        st.write('Precision, Recall, F1 theo từng chữ số')
        dong_lop = chon_dong(b5['bang_lop'], 'hl_chon_lop', 'Bấm vào một chữ số để xem cách tính Precision, Recall, F1.')
        if dong_lop is not None:
            giai_thich_chi_so_lop(b5['cm'], dong_lop)
        st.bar_chart(b5['bang_lop'][['Precision', 'Recall', 'F1']])
        st.write('Ma trận nhầm lẫn (hàng: nhãn thật, cột: dự đoán; xanh = đoán đúng, đỏ = bị nhầm)')
        st.markdown(bang_nham_lan_html(b5['cm']), unsafe_allow_html=True)
        cot1, cot2 = st.columns(2)
        with cot1:
            st.write('Các cặp chữ số bị nhầm nhiều nhất')
            dong_cap = chon_dong(b5['cap_nham'], 'hl_chon_cap', 'Bấm vào một cặp để xem các ảnh bị nhầm.')
        with cot2:
            st.write('Độ tin cậy của mô hình khi đoán đúng và đoán sai')
            st.bar_chart(b5['do_tin_cay'])
        if dong_cap is not None:
            giai_thich_cap_nham(kq, dong_cap)
        if b5['anh_loi']:
            st.write('Một số ảnh bị đoán sai')
            hien_thi_luoi(b5['anh_loi'], so_cot=6)
        ly_thuyet('Với hàm kích hoạt softmax ở đầu ra, mạng ước lượng xác suất có điều kiện P(Y=k | X=x). '
                  'Cross-entropy là hàm mất mát cho bài toán phân loại.',
                  r"p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad L=-\frac{1}{N}\sum_{n}\sum_{k}y_{nk}\log p_{nk},\qquad \frac{\partial L}{\partial z}=\frac{p-y}{N}",
                  r"\text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}")
        hien_thi_ham_da_dung(ham.get('b5'), 'Các chỉ số (accuracy, precision, recall, F1, ma trận nhầm lẫn) nằm trong chi_so.py của dự án.')

    with cac_tab[5]:
        st.subheader('Giai đoạn 6: Triển khai mô hình')
        if b6['da_luu']:
            st.success(f"Đã lưu bộ chuẩn hoá và mô hình vào {b6['duong_dan']} ({b6['kich_thuoc_kb']:.1f} KB). "
                       f"Tải lại từ file và dự đoán 200 ảnh kiểm thử đầu tiên khớp {b6['ti_le_khop']:.0%} với mô hình trong bộ nhớ.")
        else:
            st.info('Chưa lưu mô hình ra file (đang bỏ chọn ô lưu). Mô hình vẫn dùng được ở tab dự đoán trong phiên này.')
        st.write('Dự đoán thử 5 ảnh đầu tiên của tập kiểm thử')
        hien_thi_luoi(b6['mau'], so_cot=5)
        hien_thi_ham_da_dung(ham.get('b6'), 'Bước tải lại file chạy lại lan truyền xuôi nên các hàm kích hoạt được gọi lại.')

    hien_thi_tong_hop(ham, TEN_GIAI_DOAN)
    st.info('Sang tab "Dự đoán ảnh" (cùng mục B) để tải ảnh của bạn lên và xem mô hình dự đoán.')


def hien_thi_huan_luyen_mnist():
    hero('Huấn luyện mạng nơ-ron nhận dạng chữ số',
         """MNIST (Modified National Institute of Standards and Technology) là tập dữ liệu gồm 70.000 ảnh chữ số viết tay (0-9) với kích thước 28x28 pixel, được chia thành 60.000 ảnh huấn luyện và 10.000 ảnh kiểm thử. Mỗi ảnh là một ma trận 2D với giá trị pixel từ 0 (đen) đến 255 (trắng). Tập dữ liệu này thường được sử dụng để đánh giá các thuật toán học máy, đặc biệt là trong lĩnh vực nhận dạng hình ảnh.""",
         ['MLP tự viết', 'SGD + momentum', '6 giai đoạn'])
    with st.sidebar:
        cau_hinh = doc_cau_hinh()
        st.divider()
        chay = nut_dieu_khien('viec_mnist', 'hl_bat_dau', cau_hinh is not None, '▶ Bắt đầu huấn luyện')
    if cau_hinh is not None and chay:
        bat_dau_viec('viec_mnist', 'MNIST', lambda viec: chay_quy_trinh(cau_hinh, viec))
    hien_thi_tien_trinh('viec_mnist')
    kq = st.session_state.get('kq_huan_luyen')
    if kq is None:
        st.info('Tùy chỉnh cấu hình siêu tham số ở thanh bên và huấn luyện')
        return
    b5 = kq['b5']
    st.markdown(the_kpi([('Độ chính xác kiểm thử', f"{100 * b5['acc']:.2f}%", ''),
                         ('Loss kiểm thử', f"{b5['loss']:.4f}", 'cross-entropy'),
                         ('F1 trung bình', f"{b5['macro'][2]:.4f}", ''),
                         ('Tốc độ học đã chọn', f"{kq['b3']['lr_tot']}", 'từ giai đoạn 3'),
                         ('Số ảnh đoán sai', f"{b5['so_loi']}", 'trên tập kiểm thử')]), unsafe_allow_html=True)
    hien_thi_ket_qua(kq)


# ----------------------------------------------------------------------------- tab dự đoán ảnh (mục B)
def lay_mo_hinh():
    kq = st.session_state.get('kq_huan_luyen')
    if kq is not None:
        return kq['bo_chuan_hoa'], kq['mo_hinh'], 'mô hình vừa huấn luyện ở tab Huấn luyện (mục B)'
    if os.path.exists(DUONG_DAN_LUU):
        try:
            with open(DUONG_DAN_LUU, 'rb') as f:
                bo, mo_hinh = pickle.load(f)
            return bo, mo_hinh, f'mô hình đã lưu trong {DUONG_DAN_LUU}'
        except Exception as loi:
            st.error(f'Không đọc được {DUONG_DAN_LUU} ({loi}). File có thể được lưu bằng cấu trúc thư mục cũ, '
                     f'hãy huấn luyện lại ở tab Huấn luyện (mục B).')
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
    td = TheoDoiHam()
    try:
        hien_thi_chi_tiet_giai_doan(td, bo, mo_hinh, canh, vector, ket_qua_anh, nhan_that)
    finally:
        td.dung()


def hien_thi_chi_tiet_giai_doan(td, bo, mo_hinh, canh, vector, ket_qua_anh, nhan_that):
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

    hien_thi_ham_da_dung([], 'Tiền xử lí ảnh dùng PIL và NumPy (xu_ly_anh.py của dự án).')

    st.subheader('Giai đoạn 2: Chuẩn hoá bằng tham số học từ tập huấn luyện')
    td.bat_dau()
    cac_buoc = cac_buoc_chuan_hoa(bo, vector)
    ham2 = td.ket_thuc()
    st.dataframe(pd.DataFrame([thong_ke(ten, a) for ten, a in cac_buoc]))
    if not bo.so_thanh_phan_pca:
        hien_thi_luoi([(anh_hien_thi(a, canh), ten) for ten, a in cac_buoc], so_cot=4)

    hien_thi_ham_da_dung(ham2, 'μ, σ và các trục PCA đã được học ở bước huấn luyện bằng ThongKeMoTa.chuan_hoa_z_score '
                              'và XacSuat.ma_tran_hiep_phuong_sai; lúc dự đoán chỉ áp dụng lại các tham số đó.')

    td.bat_dau()
    x = bo.transform(vector)
    logits = mo_hinh.chay_xuoi(x)[0]
    ham3 = td.ket_thuc()
    td.bat_dau()
    xac_suat = softmax(logits.reshape(1, -1))[0]
    ham4 = td.ket_thuc()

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

    st.markdown('**Chọn một nơ-ron để xem nó tính ra giá trị như thế nào**')
    chi_so_lop = int(st.selectbox('Lớp', list(range(len(mo_hinh.cac_lop))), key='dd_no_ron_lop',
                                  format_func=lambda i: f'Lớp {i + 1}'))
    hien_thi_no_ron(mo_hinh.cac_lop[chi_so_lop], f'dd_no_ron_{chi_so_lop}', f'lớp {chi_so_lop + 1}')
    hien_thi_ham_da_dung(ham3, 'Mỗi lớp ẩn gọi hàm kích hoạt của nó; lớp cuối tuyến tính (logits) nên không gọi hàm nào.')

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

    hien_thi_ham_da_dung(ham4)
    with st.expander('Softmax tính ra xác suất như thế nào'):
        st.dataframe(bang_softmax(logits))
        st.latex(r"p_k=\frac{e^{z_k-\max z}}{\sum_j e^{z_j-\max z}}")

    if not bo.so_thanh_phan_pca:
        d_logit = np.eye(SO_LOP)[du_doan].reshape(1, -1)
        td.bat_dau()
        for lop in reversed(mo_hinh.cac_lop):
            d_logit = lop.chay_nguoc(d_logit)
        ham_nhay = td.ket_thuc()
        st.write('Điểm ảnh nào ảnh hưởng nhiều nhất đến dự đoán: |∂z_dự_đoán / ∂x| tính bằng lan truyền ngược')
        hien_thi_luoi([(anh_hien_thi(np.abs(d_logit[0]), canh), 'Độ nhạy theo điểm ảnh (sáng = ảnh hưởng nhiều)')],
                      so_cot=4)
        hien_thi_ham_da_dung(ham_nhay, tieu_de='Hàm tự viết đã dùng để tính độ nhạy (lan truyền ngược)')

    if nhan_that is not None:
        st.subheader('Giai đoạn 5: Đánh giá so với nhãn thật')
        p_that = float(xac_suat[nhan_that])
        hang_ap_dung = int(np.where(thu_tu == nhan_that)[0][0]) + 1
        st.dataframe(pd.DataFrame([{'Nhãn thật': nhan_that, 'Dự đoán': du_doan,
                                    'Kết quả': 'ĐÚNG' if nhan_that == du_doan else 'SAI',
                                    'Xác suất của nhãn thật': p_that,
                                    'Loss cross-entropy = -log p': float(-np.log(p_that + 1e-12)),
                                    'Hạng của nhãn thật': hang_ap_dung}]))
        hien_thi_ham_da_dung([], 'Loss = -log p tính bằng np.log của NumPy.')
    ly_thuyet('Ảnh đi qua chuỗi hàm hợp f_K ∘ … ∘ f_1. Lớp cuối cho logits z, softmax đổi logits thành xác suất. '
              'Cross-entropy của một ảnh với nhãn thật y là -log p_y.',
              r"a_l=\sigma(a_{l-1}W_l+b_l),\qquad p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}",
              r"\ell=-\log p_{y}")


def hien_thi_du_doan_mnist():
    st.header('Dự đoán chữ số viết tay từ ảnh')
    bo, mo_hinh, nguon = lay_mo_hinh()
    if mo_hinh is None:
        st.warning('Chưa có mô hình. Hãy huấn luyện trước để tạo và lưu mô hình')
        return
    so_dac_trung = bo.mu.shape[0]
    canh = int(round(np.sqrt(so_dac_trung)))
    if canh * canh != so_dac_trung:
        st.error('Mô hình này không nhận ảnh vuông nên trang này chưa hỗ trợ.')
        return
    st.success(f'Đang dùng {nguon}. Mô hình nhận ảnh {canh}x{canh} điểm ảnh, '
               f'chữ trắng trên nền đen (ảnh chữ đen nền trắng sẽ được tự đảo màu).')

    kq_hl = st.session_state.get('kq_huan_luyen')
    bo_toi_uu = getattr(mo_hinh, 'bo_toi_uu', None)
    thong_so = {'Ảnh đầu vào': f'{canh}x{canh}',
                'PCA': bo.so_thanh_phan_pca or 'Không dùng',
                'Tốc độ học': getattr(bo_toi_uu, 'tocdohoc', '—'),
                'Momentum': getattr(bo_toi_uu, 'lucquantinh', '—')}
    if kq_hl is not None:
        thong_so['Độ chính xác kiểm thử'] = f"{100 * kq_hl['b5']['acc']:.2f}%"
        thong_so['Bộ dữ liệu'] = kq_hl['cau_hinh']['du_lieu']
    hien_thi_thong_tin_mo_hinh(nguon, mo_hinh.cac_lop, thong_so, DUONG_DAN_LUU)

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
