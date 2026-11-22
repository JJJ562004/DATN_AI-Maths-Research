import base64
import html
import threading
import time
import traceback

import numpy as np
import pandas as pd
import streamlit as st
from src.css.css_giao_dien_chung import CSS, CSS_SVG, TONG_QUAN_ICON, CSS_THEM, CSS_TRANG_CHU



def ap_dung_giao_dien():
    st.markdown(f'<style>{CSS}{CSS_THEM}{CSS_TRANG_CHU}</style>', unsafe_allow_html=True)


def thuong_hieu_sidebar(ten, phu):
    st.sidebar.markdown(f'<div class="thuong-hieu"><div class="logo">{TONG_QUAN_ICON}</div><div><div class="ten">{html.escape(ten)}'
                        f'</div><div class="phu">{html.escape(phu)}</div></div></div>', unsafe_allow_html=True)


def nhom_thong_so(ten):
    st.markdown(f'<div class="nhom-thong-so">{html.escape(ten)}</div>', unsafe_allow_html=True)


def hero(tieu_de, mo_ta, huy_hieu=()):
    nhan = ''.join(f'<span class="huy-hieu">{html.escape(h)}</span>' for h in huy_hieu)
    st.markdown(f'<div class="hero"><h1>{html.escape(tieu_de)}</h1><p>{html.escape(mo_ta)}</p>{nhan}</div>', unsafe_allow_html=True)


def luoi_the(cac_the):
    # grid cho cac_the: danh sách (biểu tượng, tiêu đề, mô tả)
    st.markdown('<div class="luoi-the">' + ''.join(
        f'<div class="the"><div class="bieu-tuong">{b}</div><h4>{html.escape(t)}</h4><p>{html.escape(m)}</p></div>'
        for b, t, m in cac_the) + '</div>', unsafe_allow_html=True)


def gioi_thieu(tieu_de, cac_y):
    # cac_y: danh sách (nhãn, nội dung ngắn)
    st.markdown(f'<div class="gioi-thieu"><div class="tieu-de">{html.escape(tieu_de)}</div></div>', unsafe_allow_html=True)
    for cot, (nhan, nd) in zip(st.columns(len(cac_y)), cac_y):
        cot.markdown(f'<div class="gt-o"><div class="nhan">{html.escape(nhan)}</div><div class="nd">{html.escape(nd)}</div></div>',
                     unsafe_allow_html=True)


def the_dieu_huong(cac_the):
    # cac_the: danh sách (tiêu đề, mô tả ngắn, trang)
    for i in range(0, len(cac_the), 2):
        for cot, (tieu_de, mo_ta, trang) in zip(st.columns(2), cac_the[i:i + 2]):
            with cot:
                with st.container(border=True):
                    st.markdown(f'<div class="the-don"><div class="ten">{html.escape(tieu_de)}</div>'
                                f'<div class="mo-ta">{html.escape(mo_ta)}</div></div>', unsafe_allow_html=True)
                    if trang is not None and hasattr(st, 'page_link'):
                        st.page_link(trang, label='Mở trang')

def khung(khoa):
    try:
        return st.container(key=khoa)
    except TypeError:
        return st.container()
    
def thanh_dau(ten, cac_lien_ket):
    #header: tên, các liên kết
    #cac_lien_ket: [(nhãn, trang)]
    with khung('thanh-dau'):
        cot = st.columns([3] + [1.3] * len(cac_lien_ket), vertical_alignment='center')
        cot[0].markdown(f'<div class="logo-dau"><span class="logo">{TONG_QUAN_ICON}</span><b>{html.escape(ten)}</b></div>', unsafe_allow_html=True)

        for c, (nhan, trang) in zip(cot[1:], cac_lien_ket):
            if trang is not None:
                c.page_link(trang, label=nhan)

def hero_trang_chu(nhan, tieu_de, mo_ta, trang_chinh, nhan_chinh, trang_phu, nhan_phu):
    st.markdown(f'<div class="hero-lon"><span class="nhan-nho">{html.escape(nhan)}</span><h1>{html.escape(tieu_de)}</h1>'
                f'<p>{html.escape(mo_ta)}</p></div>', unsafe_allow_html=True)
    _, c1, c2, _ = st.columns([2.5, 1.3, 1.3, 2.5])
    with c1, khung('cta_chinh'):
        if trang_chinh is not None:
            st.page_link(trang_chinh, label=nhan_chinh)
    with c2:
        if trang_phu is not None:
            st.page_link(trang_phu, label=nhan_phu)

def so_lieu(cac_so):
    #cac_so: [(số,  nhãn)]
    st.markdown('<div class="dai-so">' + ''.join(
        f'<div class="so">{html.escape(str(s))}</div><div class ="nhan">{html.escape(str(n))}</div>' for s, n in cac_so)
                + '</div>', unsafe_allow_html=True)
def tieu_de_muc(ten):
    st.markdown(f'<div class="muc-tieu-de">{html.escape(ten)}</div>', unsafe_allow_html=True)

def chan_trang(ten, mo_ta, cac_lien_ket, cong_nghe, ban_quyen):
    #footer: tên, mô tả, các liên kết, công nghệ, bản quyền
    st.markdown('<div class="class-chan-trang"></div>', unsafe_allow_html=True)
    with khung('chan-trang'):
        c1, c2, c3 = st.columns([2.2, 1.2, 1.4])
        c1.markdown(f'<div class="chan-tieu-de">{html.escape(ten)}</div><div class="chan-mo-ta">{html.escape(mo_ta)}</div>', unsafe_allow_html=True)
    
        with c2:
            c2.markdown('<div class="chan-tieu-de">Trang</div>', unsafe_allow_html=True)
            for nhan, trang in cac_lien_ket:
                if trang is not None:
                    st.page_link(trang, label=nhan)
        c3.markdown('<div class="chan-tieu-de">Công nghệ</div><div class="chan-cn">' + '<br>'.join(map(html.escape, cong_nghe))
                    + '</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chan-ban-quyen">{html.escape(ban_quyen)}</div>', unsafe_allow_html=True)
    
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


def tao_anh_live(ls, cac_lop, nhan, tong_epoch_giai_doan, bat_dau):
    """Tạo nội dung bảng trực tiếp (không gọi streamlit nên chạy được trong luồng nền): (thẻ số liệu, hình mạng, bảng loss)."""
    so_xong = len(ls['loss'])
    val_acc = ls.get('val_acc')
    the = [('Giai đoạn', nhan, f'epoch {so_xong}/{tong_epoch_giai_doan}'),
           ('Loss huấn luyện', f"{ls['loss'][-1]:.4f}", ''),
           ('Loss kiểm định', f"{ls['val_loss'][-1]:.4f}" if ls.get('val_loss') else '—', '')]
    if val_acc and val_acc[-1] is not None:
        the.append(('Độ chính xác kiểm định', f'{100 * float(val_acc[-1]):.2f}%', ''))
    the.append(('Thời gian', _gio_phut(time.time() - bat_dau), 'đã chạy'))
    du_lieu = {'Loss huấn luyện': list(ls['loss'])}
    if ls.get('val_loss'):
        du_lieu['Loss kiểm định'] = list(ls['val_loss'])
    return the_kpi(the), ve_mang_svg(cac_lop), pd.DataFrame(du_lieu, index=range(1, so_xong + 1))


class BangLive:
    """Vùng hiển thị khi đang huấn luyện: thẻ số liệu, hình mạng chuyển động và đường loss cập nhật theo từng epoch."""

    def __init__(self):
        self._kpi = st.empty()
        cot_mang, cot_do_thi = st.columns([3, 2])
        self._mang = cot_mang.empty()
        self._do_thi = cot_do_thi.empty()

    def hien(self, kpi_html, mang_html, bang_loss):
        self._kpi.markdown(kpi_html, unsafe_allow_html=True)
        self._mang.markdown(mang_html, unsafe_allow_html=True)
        self._do_thi.line_chart(bang_loss, height=300)

    def xoa(self):
        for khung in (self._kpi, self._mang, self._do_thi):
            khung.empty()


# ----------------------------------------------------------------------------- chạy nền
class HuyBo(Exception):
    pass


class _BaoTienDo:
    def __init__(self, viec):
        self.viec = viec

    def progress(self, ty_le):
        self.viec.kiem_tra_huy()
        self.viec.tien_do = min(max(float(ty_le), 0.0), 1.0)

    def empty(self):
        pass


class _BaoTrangThai:
    def __init__(self, viec):
        self.viec = viec

    def info(self, van_ban):
        self.viec.trang_thai = ('info', van_ban)
        self.viec.kiem_tra_huy()

    def success(self, van_ban):
        self.viec.trang_thai = ('success', van_ban)

    def empty(self):
        self.viec.trang_thai = None


class _BaoLive:
    def __init__(self, viec):
        self.viec = viec
        self.bat_dau = time.time()

    def cap_nhat(self, ls, cac_lop, nhan, tong_epoch_giai_doan):
        self.viec.kiem_tra_huy()
        self.viec.anh_live = tao_anh_live(ls, cac_lop, nhan, tong_epoch_giai_doan, self.bat_dau)
        self.viec.phien_ban += 1

    def xoa(self):
        self.viec.anh_live = None
        self.viec.phien_ban += 1


class ViecNen:
    def __init__(self, ten=''):
        self.ten = ten
        self.trang = 'cho' # cho (chờ) | chay (chạy) | xong | loi (lỗi) | huy (hủy)
        self.tien_do = 0.0
        self.trang_thai = None      # ('info' | 'success', văn bản)
        self.anh_live = None
        self.phien_ban = 0
        self.ket_qua = None
        self.loi = ''
        self.chi_tiet_loi = ''
        self.da_nhan = False
        self.yeu_cau_huy = False
        self.ket_thuc_luc = None
        self.bao_tien_do = _BaoTienDo(self)
        self.bao_trang_thai = _BaoTrangThai(self)
        self.bao_live = _BaoLive(self)

    def dang_chay(self):
        return self.trang in ('cho', 'chay')

    def huy(self):
        self.yeu_cau_huy = True

    def kiem_tra_huy(self):
        if self.yeu_cau_huy:
            raise HuyBo()


def khoi_chay(viec, ham):
    """Chạy ham(viec) trong luồng nền. ham trả về kết quả, báo tiến độ qua viec.bao_tien_do / bao_trang_thai / bao_live."""
    def lam():
        try:
            viec.ket_qua = ham(viec)
            viec.trang = 'xong'
        except HuyBo:
            viec.trang = 'huy'
        except BaseException as loi:  #lỗi hiếm, để việc không bao giờ kẹt ở trạng thái 'chay'
            viec.loi = str(loi) if isinstance(loi, ValueError) else f'{type(loi).__name__}: {loi}'
            viec.chi_tiet_loi = traceback.format_exc()
            viec.trang = 'loi'
        finally:
            viec.ket_thuc_luc = time.time()

    viec.trang = 'chay'
    luong = threading.Thread(target=lam, daemon=True, name=f'viec-nen-{viec.ten}')
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx
        add_script_run_ctx(luong)
    except Exception:
        pass
    luong.start()
    return viec


# khoá việc trong session_state -> (khoá kết quả mà các trang đọc, tên hiển thị)
CAC_VIEC = {'viec_mnist': ('kq_huan_luyen', 'Huấn luyện MNIST'),
            'viec_thoi_tiet': ('kq_thoi_tiet', 'Huấn luyện thời tiết'),
            'viec_tn_mnist': ('kq_tn_mnist', 'Thực nghiệm MNIST'),
            'viec_tn_thoi_tiet': ('kq_tn_thoi_tiet', 'Thực nghiệm thời tiết')}


def thu_ket_qua_viec_nen():
    # việc nào đã xong mà chưa được nhận thì đưa kết quả vào session_state để mọi trang dùng được
    for khoa_viec, (khoa_kq, _) in CAC_VIEC.items():
        viec = st.session_state.get(khoa_viec)
        if viec is not None and viec.trang == 'xong' and not viec.da_nhan:
            st.session_state[khoa_kq] = viec.ket_qua
            viec.da_nhan = True


def nut_dieu_khien(khoa_viec, khoa_nut, duoc_phep, nhan_chay):
    """Vẽ nút chạy (hoặc nút dừng nếu việc đang chạy). Trả về True khi người dùng vừa bấm chạy."""
    viec = st.session_state.get(khoa_viec)
    if viec is not None and viec.dang_chay():
        if st.button('⏹ Dừng', key=khoa_nut + '_dung'):
            viec.huy()
        st.caption('Đang chạy nền. Bạn có thể chuyển sang trang khác, tiến độ vẫn được giữ.')
        return False
    return bool(st.button(nhan_chay, type='primary', key=khoa_nut, disabled=not duoc_phep))


def bat_dau_viec(khoa_viec, ten, ham):
    viec = ViecNen(ten)
    st.session_state[khoa_viec] = viec
    return khoi_chay(viec, ham)


def hien_thi_tien_trinh(khoa_viec):
    """Gọi sau khi vẽ thanh bên. Đang chạy: vẽ bảng trực tiếp đến khi xong rồi chạy lại trang. Lỗi hoặc bị dừng: báo."""
    viec = st.session_state.get(khoa_viec)
    if viec is None:
        return
    if viec.dang_chay():
        thanh, nhan, live = ThanhTienDo(), TrangThaiPill(), BangLive()
        da_ve = -1
        while viec.dang_chay():
            thanh.progress(viec.tien_do)
            trang_thai = viec.trang_thai
            if viec.yeu_cau_huy:
                nhan.info('Đang dừng...')
            elif trang_thai:
                (nhan.info if trang_thai[0] == 'info' else nhan.success)(trang_thai[1])
            if viec.phien_ban != da_ve:
                da_ve = viec.phien_ban
                anh = viec.anh_live
                if anh is None:
                    live.xoa()
                else:
                    live.hien(*anh)
            time.sleep(0.5)
        thu_ket_qua_viec_nen()
        st.rerun()
    if viec.trang == 'loi':
        st.error(f'Không chạy được: {viec.loi}')
        with st.expander('Chi tiết lỗi'):
            st.code(viec.chi_tiet_loi)
    elif viec.trang == 'huy':
        st.warning('Đã dừng theo yêu cầu.')


def _ve_viec_nen():
    thu_ket_qua_viec_nen()
    dong = []
    for khoa_viec, (_, ten) in CAC_VIEC.items():
        viec = st.session_state.get(khoa_viec)
        if viec is None:
            continue
        if viec.dang_chay():
            dong.append(f'<div class="viec">⏳ <b>{html.escape(ten)}</b> {int(100 * viec.tien_do)}%'
                        f'<div class="tien-do"><div style="width:{int(100 * viec.tien_do)}%"></div></div></div>')
        elif viec.ket_thuc_luc is not None and time.time() - viec.ket_thuc_luc < 120:
            ket = {'xong': '✓ đã xong', 'loi': '⚠ bị lỗi', 'huy': '⏹ đã dừng'}[viec.trang]
            dong.append(f'<div class="viec"><b>{html.escape(ten)}</b>: {ket}</div>')
    if dong:
        nhom_thong_so('Tác vụ nền')
        st.markdown(''.join(dong), unsafe_allow_html=True)


def hien_thi_viec_nen_sidebar():
    # tự làm mới 2 giây một lần nếu bản Streamlit có st.fragment(run_every=...)
    if not any(st.session_state.get(k) is not None for k in CAC_VIEC):
        return
    ve = _ve_viec_nen
    if hasattr(st, 'fragment'):
        try:
            ve = st.fragment(run_every=2)(_ve_viec_nen)
        except TypeError:
            ve = _ve_viec_nen
    ve()
