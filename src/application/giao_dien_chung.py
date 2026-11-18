import base64
import html
import time

import numpy as np
import pandas as pd
import streamlit as st
from src.css.css_giao_dien_chung import CSS, CSS_SVG, TONG_QUAN_ICON


def ap_dung_giao_dien():
    st.markdown(f'<style>{CSS}</style>', unsafe_allow_html=True)


def thuong_hieu_sidebar(ten, phu):
    st.sidebar.markdown(f'<div class="thuong-hieu"><div class="logo">{TONG_QUAN_ICON}</div><div><div class="ten">{html.escape(ten)}'
                        f'</div><div class="phu">{html.escape(phu)}</div></div></div>', unsafe_allow_html=True)


def nhom_thong_so(ten):
    st.markdown(f'<div class="nhom-thong-so">{html.escape(ten)}</div>', unsafe_allow_html=True)


def hero(tieu_de, mo_ta, huy_hieu=()):
    nhan = ''.join(f'<span class="huy-hieu">{html.escape(h)}</span>' for h in huy_hieu)
    st.markdown(f'<div class="hero"><h1>{html.escape(tieu_de)}</h1><p>{html.escape(mo_ta)}</p>{nhan}</div>', unsafe_allow_html=True)


def luoi_the(cac_the):
    # cac_the: danh sách (biểu tượng, tiêu đề, mô tả)
    st.markdown('<div class="luoi-the">' + ''.join(
        f'<div class="the"><div class="bieu-tuong">{b}</div><h4>{html.escape(t)}</h4><p>{html.escape(m)}</p></div>'
        for b, t, m in cac_the) + '</div>', unsafe_allow_html=True)


def the_kpi(cac_the):
    # cac_the: danh sách (nhãn, giá trị, ghi chú)
    return '<div class="luoi-kpi">' + ''.join(
        f'<div class="kpi"><div class="nhan">{html.escape(str(n))}</div><div class="so">{html.escape(str(g))}</div>'
        f'<div class="phu">{html.escape(str(p))}</div></div>' for n, g, p in cac_the) + '</div>'

KHO_NHO = '_tham_so_da_nho'
KHO_MAC_DINH = '_mac_dinh_luc_ve'


def nho(khoa, mac_dinh):
    return st.session_state.get(KHO_NHO, {}).get(khoa, mac_dinh)


def _mac_dinh(khoa, mac_dinh):
    kho = st.session_state.setdefault(KHO_MAC_DINH, {})
    if khoa not in st.session_state or khoa not in kho:
        kho[khoa] = nho(khoa, mac_dinh)
    return kho[khoa]


def _luu(khoa, gia_tri):
    st.session_state.setdefault(KHO_NHO, {})[khoa] = gia_tri
    return gia_tri


def o_chon(nhan, tuy_chon, khoa, mac_dinh, **k):
    tuy_chon = list(tuy_chon)
    gia_tri = _mac_dinh(khoa, mac_dinh)
    chi_so = tuy_chon.index(gia_tri) if gia_tri in tuy_chon else 0
    return _luu(khoa, st.selectbox(nhan, tuy_chon, index=chi_so, key=khoa, **k))


def o_so(nhan, khoa, mac_dinh, **k):
    return _luu(khoa, st.number_input(nhan, value=_mac_dinh(khoa, mac_dinh), key=khoa, **k))


def o_chu(nhan, khoa, mac_dinh, **k):
    return _luu(khoa, st.text_input(nhan, value=_mac_dinh(khoa, mac_dinh), key=khoa, **k))


def o_nhieu_chon(nhan, tuy_chon, khoa, mac_dinh, **k):
    tuy_chon = list(tuy_chon)
    mac = [x for x in _mac_dinh(khoa, mac_dinh) if x in tuy_chon]
    return _luu(khoa, st.multiselect(nhan, tuy_chon, default=mac, key=khoa, **k))


def o_tich(nhan, khoa, mac_dinh, **k):
    return _luu(khoa, st.checkbox(nhan, value=_mac_dinh(khoa, mac_dinh), key=khoa, **k))


def o_ngay(nhan, khoa, mac_dinh, **k):
    return _luu(khoa, st.date_input(nhan, value=_mac_dinh(khoa, mac_dinh), key=khoa, **k))


class TrangThaiPill:
    def __init__(self):
        self._khung = st.empty()

    def info(self, van_ban):
        self._khung.markdown(f'<div class="pill"><span class="cham"></span>{html.escape(van_ban)}</div>', unsafe_allow_html=True)

    def success(self, van_ban):
        self._khung.markdown(f'<div class="pill xong">✓ {html.escape(van_ban)}</div>', unsafe_allow_html=True)

    def empty(self):
        self._khung.empty()


class ThanhTienDo:
    def __init__(self):
        self._khung = st.empty()
        self.progress(0.0)

    def progress(self, ty_le):
        phan_tram = int(round(100 * min(max(float(ty_le), 0.0), 1.0)))
        self._khung.markdown(f'<div class="tien-do"><div style="width:{phan_tram}%"></div></div>', unsafe_allow_html=True)

    def empty(self):
        self._khung.empty()


# ----------------------------------------------------------------------------- hình mạng nơ-ron động
def _chon_diem(n, toi_da):
    if n <= toi_da:
        return list(range(n))
    return [int(round(i * (n - 1) / (toi_da - 1))) for i in range(toi_da)]


def ve_mang_svg(cac_lop, ten_lop=None, toi_da=9, dang_chay=True, rong=760, cao=330):
    """Vẽ mạng bằng SVG từ trọng số thật: màu xanh = trọng số dương, cam = âm, nét càng dày = |w| càng lớn."""
    if not cac_lop:
        return ''
    kich_thuoc = [cac_lop[0].W.shape[0]] + [lop.W.shape[1] for lop in cac_lop]
    ten = ten_lop or (['Đầu vào'] + [f'Lớp ẩn {i}' for i in range(1, len(cac_lop))] + ['Đầu ra'])
    cac_cot = [_chon_diem(n, toi_da) for n in kich_thuoc]
    le_x, le_tren, le_duoi = 60, 26, 40
    cach_cot = (rong - 2 * le_x) / max(len(kich_thuoc) - 1, 1)

    def toa_do(c, i, tong):
        y = le_tren + (cao - le_tren - le_duoi) * (0.5 if tong == 1 else i / (tong - 1))
        return le_x + c * cach_cot, y

    # SVG tự chứa CSS và được nhúng bằng thẻ img (data URI) để không bị bộ lọc HTML của Streamlit cắt thẻ svg
    phan = [f'<svg viewBox="0 0 {rong} {cao}" xmlns="http://www.w3.org/2000/svg">', f'<style>{CSS_SVG}</style>']
    lop_canh = 'canh-dong' if dang_chay else ''
    for c, lop in enumerate(cac_lop):
        W = np.asarray(lop.W, float)
        w_lon = float(np.abs(W).max()) or 1.0
        for a, i in enumerate(cac_cot[c]):
            x1, y1 = toa_do(c, a, len(cac_cot[c]))
            for b, j in enumerate(cac_cot[c + 1]):
                x2, y2 = toa_do(c + 1, b, len(cac_cot[c + 1]))
                w = W[i, j]
                do_manh = min(abs(w) / w_lon, 1.0)
                mau = '#14B8A6' if w >= 0 else '#F97316'
                phan.append(f'<line class="{lop_canh}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{mau}" '
                            f'stroke-width="{0.4 + 2.2 * do_manh:.2f}" stroke-opacity="{0.12 + 0.6 * do_manh:.2f}"/>')
    for c, chi_so in enumerate(cac_cot):
        for a in range(len(chi_so)):
            x, y = toa_do(c, a, len(chi_so))
            tre = f' style="animation-delay:{(c * 0.3 + a * 0.07) % 1.8:.2f}s"' if dang_chay else ''
            phan.append(f'<circle class="{"no-ron" if dang_chay else ""}" cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="#0F766E" '
                        f'stroke="#99F6E4" stroke-width="1.5"{tre}/>')
        x, _ = toa_do(c, 0, len(chi_so))
        phan.append(f'<text class="mang-chu" x="{x:.1f}" y="{cao - 18}">{html.escape(ten[c])}</text>')
        dau = ' (rút gọn)' if len(chi_so) < kich_thuoc[c] else ''
        phan.append(f'<text class="mang-chu" x="{x:.1f}" y="{cao - 4}">{kich_thuoc[c]} nơ-ron{dau}</text>')
    phan.append('</svg>')
    ma = base64.b64encode(''.join(phan).encode('utf-8')).decode('ascii')
    return f'<div class="khung-mang"><img src="data:image/svg+xml;base64,{ma}" alt="Mạng nơ-ron"/></div>'


# ----------------------------------------------------------------------------- bảng điều khiển huấn luyện trực tiếp
def _gio_phut(giay):
    giay = int(max(giay, 0))
    return f'{giay // 60}:{giay % 60:02d}'


class BangLive:
    """Vùng hiển thị khi đang huấn luyện: thẻ số liệu, hình mạng chuyển động và đường loss cập nhật theo từng epoch."""

    def __init__(self):
        self._kpi = st.empty()
        cot_mang, cot_do_thi = st.columns([3, 2])
        self._mang = cot_mang.empty()
        self._do_thi = cot_do_thi.empty()
        self._bat_dau = time.time()

    def cap_nhat(self, ls, cac_lop, nhan, tong_epoch_giai_doan):
        so_xong = len(ls['loss'])
        troi = time.time() - self._bat_dau
        val_acc = ls.get('val_acc')
        the = [('Giai đoạn', nhan, f'epoch {so_xong}/{tong_epoch_giai_doan}'),
               ('Loss huấn luyện', f"{ls['loss'][-1]:.4f}", ''),
               ('Loss kiểm định', f"{ls['val_loss'][-1]:.4f}" if ls.get('val_loss') else '—', '')]
        if val_acc and val_acc[-1] is not None:
            the.append(('Độ chính xác kiểm định', f'{100 * float(val_acc[-1]):.2f}%', ''))
        the.append(('Thời gian', _gio_phut(troi), 'đã chạy'))
        self._kpi.markdown(the_kpi(the), unsafe_allow_html=True)
        self._mang.markdown(ve_mang_svg(cac_lop), unsafe_allow_html=True)
        du_lieu = {'Loss huấn luyện': ls['loss']}
        if ls.get('val_loss'):
            du_lieu['Loss kiểm định'] = ls['val_loss']
        self._do_thi.line_chart(pd.DataFrame(du_lieu, index=range(1, so_xong + 1)), height=300)

    def xoa(self):
        for khung in (self._kpi, self._mang, self._do_thi):
            khung.empty()
