import inspect
import datetime
import os
import html

import numpy as np
import pandas as pd
import streamlit as st

from src.core.mo_hinh_mnist import HAM_KICH_HOAT
SO_BUOC_PHAT_LAI = 5
HO_TRO_CHON_DONG = 'on_select' in inspect.signature(st.dataframe).parameters
TEN_HAM = {'relu': ('relu', 'daoham_relu'), 'tanh': ('tanh', 'daoham_tanh'),
           'sigmoid': ('sigmoid', 'daoham_sigmoid'), None: (None, None)}


def chon_dong(df, khoa, nhac='Bấm vào một dòng trong bảng để xem chi tiết.'):
    if len(df) == 0:
        return None
    if HO_TRO_CHON_DONG:
        su_kien = st.dataframe(df, on_select='rerun', selection_mode='single-row', key=khoa)
        dong = su_kien.selection.rows
        if not dong or dong[0] >= len(df):
            st.caption(nhac)
            return None
        return int(dong[0])
    st.dataframe(df)
    return int(st.selectbox('Chọn dòng để xem chi tiết', list(range(len(df))), key=khoa + '_chon',
                            format_func=lambda i: f'Dòng {i + 1}'))


def phat_lai_buoc(tao_mang, X, y, kich_thuoc, so_buoc):
    mang = tao_mang()
    bo_toi_uu = mang.bo_toi_uu
    cac_buoc = []
    for b in range(so_buoc):
        Xb = X[b * kich_thuoc:(b + 1) * kich_thuoc]
        yb = y[b * kich_thuoc:(b + 1) * kich_thuoc]
        W_truoc = [lop.W.copy() for lop in mang.cac_lop]
        v_truoc = [bo_toi_uu.vantoc.get(f'W{i}', np.zeros_like(lop.W)).copy() for i, lop in enumerate(mang.cac_lop)]
        loss = mang.tinh_gradient(Xb, yb)

        cuoi = mang.cac_lop[-1]
        da = mang.ham_mat_mat.chay_nguoc(HAM_KICH_HOAT[cuoi.kich_hoat][0](cuoi.z), yb)
        cac_lop = [None] * len(mang.cac_lop)
        for i in range(len(mang.cac_lop) - 1, -1, -1):
            lop = mang.cac_lop[i]
            dz = da * HAM_KICH_HOAT[lop.kich_hoat][1](lop.z)
            cac_lop[i] = {'x': lop.x.copy(), 'dz': dz, 'dW': lop.dW.copy(),
                          'khop': bool(np.allclose(lop.x.T @ dz, lop.dW)), 'kich_hoat': lop.kich_hoat}
            da = dz @ lop.W.T

        thamso, grads = mang.lay_tham_so()
        bo_toi_uu.cap_nhat(thamso, grads)
        for i, lop in enumerate(mang.cac_lop):
            cac_lop[i].update({'W_truoc': W_truoc[i], 'v_truoc': v_truoc[i], 'W_sau': lop.W.copy(),
                               'v_sau': bo_toi_uu.vantoc[f'W{i}'].copy()})
        cac_buoc.append({'loss': float(loss), 'cac_lop': cac_lop})
    return {'cac_buoc': cac_buoc, 'tocdohoc': bo_toi_uu.tocdohoc, 'gamma': bo_toi_uu.lucquantinh}


def giai_thich_trong_so(lop, i, j, ket_qua, la_lop_cuoi):
    gamma, lr = ket_qua['gamma'], ket_qua['tocdohoc']
    a = lop['x'][:, i]
    d = lop['dz'][:, j]
    tich = a * d
    n = len(a)

    st.markdown(f'**Vì sao trọng số W[{i}, {j}] có giá trị mới: {lop["W_sau"][i, j]:.6f}**')
    st.markdown('**Bước 1. Gradient** = tổng trên các mẫu của mini-batch (a: giá trị đi vào trọng số, '
                'δ: sai số tại nơ-ron j)')
    st.latex(r"\frac{\partial L}{\partial W_{ij}}=\sum_{n}a_{n,i}\,\delta_{n,j}")
    thu_tu = np.argsort(-np.abs(tich))[:5]
    st.dataframe(pd.DataFrame({'Mẫu n': thu_tu, 'a (đầu vào của lớp)': a[thu_tu], 'δ (sai số tại z)': d[thu_tu],
                               'a · δ': tich[thu_tu]}))
    st.caption(f'Năm mẫu đóng góp lớn nhất. Cộng cả {n} mẫu: {tich.sum():.6f} = ∇W[{i}, {j}] = {lop["dW"][i, j]:.6f}')
    ten_f, ten_df = TEN_HAM[lop['kich_hoat']]
    if la_lop_cuoi:
        st.caption('δ của lớp cuối = đạo hàm của hàm mất mát theo đầu ra (CrossEntropyLoss.chay_nguoc hoặc '
                   'MSELoss.chay_nguoc trong calculus.py) nhân đạo hàm của hàm kích hoạt (lớp tuyến tính nên bằng 1).')
    else:
        st.caption(f'δ của lớp ẩn = (δ của lớp sau nhân Wᵀ) nhân {ten_df}(z) với {ten_df} là hàm tự viết trong calculus.py.')

    st.markdown('**Bước 2. Vận tốc** (SGDMomentum.cap_nhat trong optimizers.py)')
    v_truoc, g, v_sau = lop['v_truoc'][i, j], lop['dW'][i, j], lop['v_sau'][i, j]
    st.latex(rf"v=\gamma v_{{truoc}}+\alpha\nabla W={gamma}\cdot({v_truoc:.6f})+{lr}\cdot({g:.6f})={v_sau:.6f}")
    st.markdown('**Bước 3. Trọng số mới**')
    st.latex(rf"W_{{sau}}=W_{{truoc}}-v=({lop['W_truoc'][i, j]:.6f})-({v_sau:.6f})={lop['W_sau'][i, j]:.6f}")
    sai_lech = abs(lop['W_sau'][i, j] - (lop['W_truoc'][i, j] - v_sau))
    st.caption(f'Kiểm tra: chênh lệch giữa công thức và giá trị optimizer ghi vào mô hình = {sai_lech:.1e}')


def hien_thi_buoc_cap_nhat(du_lieu, tao_mang, khoa):
    ket_qua = phat_lai_buoc(tao_mang, du_lieu['X'], du_lieu['y'], du_lieu['kich_thuoc'], du_lieu['so_buoc'])
    so_lop = len(ket_qua['cac_buoc'][0]['cac_lop'])
    cot1, cot2 = st.columns(2)
    with cot1:
        so_buoc = int(st.slider('Bước cập nhật (mini-batch thứ mấy của epoch 1)', 1, du_lieu['so_buoc'], 1,
                                key=khoa + '_buoc')) if du_lieu['so_buoc'] > 1 else 1
    with cot2:
        chi_so_lop = int(st.selectbox('Lớp', list(range(so_lop)), key=khoa + '_lop',
                                      format_func=lambda i: f'Lớp {i + 1}: W {ket_qua["cac_buoc"][0]["cac_lop"][i]["W_truoc"].shape}'))
    buoc = ket_qua['cac_buoc'][so_buoc - 1]
    lop = buoc['cac_lop'][chi_so_lop]
    st.write(f'Loss của mini-batch trước khi cập nhật: {buoc["loss"]:.4f}. '
             f'Tốc độ học α = {ket_qua["tocdohoc"]}, quán tính γ = {ket_qua["gamma"]}.')
    if not all(l['khop'] for l in buoc['cac_lop']):
        st.warning('Gradient tính lại bằng tay không khớp với gradient của mô hình ở bước này.')

    delta = lop['W_sau'] - lop['W_truoc']
    vi_tri = np.argsort(-np.abs(delta).ravel())[:8]
    hang = []
    for p in vi_tri:
        i, j = np.unravel_index(p, delta.shape)
        hang.append({'Vị trí W[i, j]': f'[{i}, {j}]', 'W trước': float(lop['W_truoc'][i, j]),
                     '∇W': float(lop['dW'][i, j]), 'v trước': float(lop['v_truoc'][i, j]),
                     'v sau': float(lop['v_sau'][i, j]), 'W sau': float(lop['W_sau'][i, j]),
                     'ΔW': float(delta[i, j])})
    st.write(f'Trọng số của lớp {chi_so_lop + 1} thay đổi nhiều nhất sau bước này (bấm vào một dòng để xem vì sao)')
    dong = chon_dong(pd.DataFrame(hang), khoa + '_bang')
    if dong is None:
        return
    i, j = np.unravel_index(vi_tri[dong], delta.shape)
    giai_thich_trong_so(lop, int(i), int(j), ket_qua, chi_so_lop == so_lop - 1)


def hien_thi_no_ron(lop, khoa, ten_lop):
    x, W, z = lop.x[0], lop.W, lop.z[0]
    so_no_ron = W.shape[1]
    j = int(st.number_input(f'Chọn nơ-ron của {ten_lop} (0 đến {so_no_ron - 1})', min_value=0,
                            max_value=so_no_ron - 1, value=int(np.argmax(np.abs(z))), step=1, key=khoa + '_j'))
    tich = x * W[:, j]
    thu_tu = np.argsort(-np.abs(tich))[:10]
    st.dataframe(pd.DataFrame({'Đầu vào i': thu_tu, 'a_i': x[thu_tu], 'W[i, j]': W[thu_tu, j],
                               'a_i · W[i, j]': tich[thu_tu]}))
    phan_dau, phan_con_lai = tich[thu_tu].sum(), tich.sum() - tich[thu_tu].sum()
    st.latex(rf"z_{{{j}}}=\sum_i a_iW_{{i,{j}}}+b_{{{j}}}=({phan_dau:.4f})+({phan_con_lai:.4f})+({lop.b[j]:.4f})={z[j]:.4f}")
    if len(x) > len(thu_tu):
        st.caption(f'{len(thu_tu)} đầu vào đóng góp lớn nhất, phần còn lại của {len(x) - len(thu_tu)} đầu vào cộng lại là {phan_con_lai:.4f}.')
    else:
        st.caption(f'Lớp này chỉ có {len(x)} đầu vào nên bảng đã hiển thị đủ tất cả.')
    ten_f = TEN_HAM.get(lop.kich_hoat, (None, None))[0]
    if ten_f:
        f = HAM_KICH_HOAT[lop.kich_hoat][0]
        st.latex(rf"a_{{{j}}}={ten_f}(z_{{{j}}})={ten_f}({z[j]:.4f})={float(f(z[j])):.4f}")
        st.caption(f'{ten_f} là hàm tự viết trong calculus.py.')
    else:
        st.caption('Lớp tuyến tính: đầu ra a = z (không qua hàm kích hoạt).')


def bang_softmax(logits):
    logits = np.asarray(logits, float)
    dich = logits - logits.max()
    mu = np.exp(dich)
    return pd.DataFrame({'Lớp k': list(range(len(logits))), 'Logit z_k': logits, 'z_k - max(z)': dich,
                         'e^(z_k - max)': mu, 'Xác suất p_k': mu / mu.sum()})


def giai_thich_epoch(df, dong):
    hang = df.iloc[dong]
    truoc = df.iloc[dong - 1] if dong > 0 else None
    st.markdown(f'**Epoch {int(hang["Epoch"])}**')
    cot = st.columns(3)
    cot[0].metric('Loss huấn luyện', f'{hang["Loss huấn luyện"]:.4f}',
                  None if truoc is None else f'{hang["Loss huấn luyện"] - truoc["Loss huấn luyện"]:+.4f}',
                  delta_color='inverse')
    cot[1].metric('Loss kiểm định', f'{hang["Loss kiểm định"]:.4f}',
                  None if truoc is None else f'{hang["Loss kiểm định"] - truoc["Loss kiểm định"]:+.4f}',
                  delta_color='inverse')
    if 'Acc kiểm định' in df.columns:
        cot[2].metric('Độ chính xác kiểm định', f'{hang["Acc kiểm định"]:.4f}',
                      None if truoc is None else f'{hang["Acc kiểm định"] - truoc["Acc kiểm định"]:+.4f}')
    else:
        cot[2].metric('Thời gian (s)', f'{hang["Thời gian (s)"]:.2f}')
    cot_grad = [c for c in df.columns if c.startswith('‖∇')]
    cot_w = [c for c in df.columns if c.startswith('‖W')]
    bang = pd.DataFrame({'Lớp': list(range(1, len(cot_grad) + 1)),
                         'Chuẩn gradient trung bình': [hang[c] for c in cot_grad],
                         'Chuẩn trọng số sau epoch': [hang[c] for c in cot_w]})
    if truoc is not None:
        bang['Thay đổi chuẩn trọng số'] = [hang[c] - truoc[c] for c in cot_w]
    st.dataframe(bang)
    st.caption('Loss và chuẩn gradient là trung bình trên các mini-batch của epoch. Chuẩn trọng số ‖W‖ tính sau khi '
               'epoch kết thúc, nên chênh lệch với epoch trước là tổng các bước cập nhật W = W - v trong epoch này.')

def hien_thi_thong_tin_mo_hinh(nguon, cac_lop, thong_so, duong_dan=None):
    with st.expander('Thông tin mô hình đang dùng', expanded=True):
        st.write(f'Nguồn: {nguon}')
        if duong_dan and os.path.exists(duong_dan):
            luc_luu = datetime.datetime.fromtimestamp(os.path.getmtime(duong_dan)).strftime('%d/%m/%Y %H:%M:%S')
            st.write(f'File lưu trên đĩa: {duong_dan} ({os.path.getsize(duong_dan) / 1024:.1f} KB), lưu lúc {luc_luu}')
        else:
            st.write('Chưa có file lưu trên đĩa, mô hình chỉ đang nằm trong bộ nhớ của phiên này.')

        def the_so(ten, gia_tri):
            dai = len(str(gia_tri)) > 12
            co_so = 400 if dai else 200
            nowrap = 'white-space:nowrap;' if dai else ''
            return (f'<div style="flex:1 1 {co_so}px;min-width:0;border:1px solid rgba(128,128,128,.25);'
                    f'border-radius:12px;padding:12px 16px;background:rgba(128,128,128,.06)">'
                    f'<div style="font-size:.8rem;opacity:.7">{html.escape(str(ten))}</div>'
                    f'<div style="font-size:2.25rem;font-weight:400;line-height:1.25;{nowrap}margin-top:4px">'
                    f'{html.escape(str(gia_tri))}</div></div>')

        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 16px">'
                    + ''.join(the_so(ten, gia_tri) for ten, gia_tri in thong_so.items()) + '</div>',
                    unsafe_allow_html=True)

        bang = pd.DataFrame([{'Lớp': i + 1, 'Loại': f'Dense({lop.so_no_ron})',
                              'Kích hoạt': lop.kich_hoat or 'tuyến tính (logits)',
                              'Kích thước W': str(lop.W.shape), 'Số tham số': int(lop.W.size + lop.b.size)}
                             for i, lop in enumerate(cac_lop)])
        st.dataframe(bang, hide_index=True)
        st.caption(f'Tổng số tham số: {int(bang["Số tham số"].sum())}')
        