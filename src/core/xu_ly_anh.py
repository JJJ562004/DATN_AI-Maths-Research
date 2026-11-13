import numpy as np
from PIL import Image


def mo_anh(tep):
    anh = Image.open(tep)
    if anh.mode in ('RGBA', 'LA', 'P'):
        # ảnh nền trong suốt: dán lên nền trắng để không bị coi là nền đen
        anh = anh.convert('RGBA')
        nen = Image.new('RGBA', anh.size, (255, 255, 255, 255))
        anh = Image.alpha_composite(nen, anh)
    return anh.convert('RGB')


def lay_vien(anh):
    return np.concatenate([anh[0], anh[-1], anh[:, 0], anh[:, -1]])


def la_nen_sang(xam):
    return lay_vien(xam).mean() > 127


def lam_sach_nen(xam):
    # trừ độ sáng nền rồi kéo giãn để nét chữ có giá trị lớn nhất là 255
    xam = np.clip(xam - np.median(lay_vien(xam)), 0, None)
    if xam.max() > 0:
        xam = xam / xam.max() * 255
    return xam


def cat_chu_so(xam, ty_le_nguong=0.1):
    mat_na = xam > xam.max() * ty_le_nguong
    if not mat_na.any():
        return None
    hang = np.where(mat_na.any(axis=1))[0]
    cot = np.where(mat_na.any(axis=0))[0]
    return xam[hang[0]:hang[-1] + 1, cot[0]:cot[-1] + 1]


def dat_vao_khung(chu_so, canh, ty_le=20 / 28):
    # giống MNIST: chữ số thu nhỏ vừa khung 20x20 rồi đặt giữa khung 28x28 theo khối tâm
    canh_chu = max(1, int(round(canh * ty_le)))
    cao, rong = chu_so.shape
    he_so = canh_chu / max(cao, rong)
    cao_moi = max(1, int(round(cao * he_so)))
    rong_moi = max(1, int(round(rong * he_so)))
    nho = Image.fromarray(chu_so.astype(np.uint8)).resize((rong_moi, cao_moi), Image.Resampling.LANCZOS)

    khung = np.zeros((canh, canh))
    hang0 = (canh - cao_moi) // 2
    cot0 = (canh - rong_moi) // 2
    khung[hang0:hang0 + cao_moi, cot0:cot0 + rong_moi] = np.asarray(nho, dtype=float)

    tong = khung.sum()
    if tong > 0:
        vi_tri = np.arange(canh)
        hang_tam = (khung.sum(axis=1) * vi_tri).sum() / tong
        cot_tam = (khung.sum(axis=0) * vi_tri).sum() / tong
        le = (canh - canh_chu) // 2
        dich_hang = int(np.clip(round((canh - 1) / 2 - hang_tam), -le, le))
        dich_cot = int(np.clip(round((canh - 1) / 2 - cot_tam), -le, le))
        khung = np.roll(khung, (dich_hang, dich_cot), axis=(0, 1))

    if khung.max() > 0:
        khung = khung / khung.max() * 255
    return khung


def ty_le_chu_so(canh):
    # MNIST (28x28): chữ số nằm trong khung 20x20 ở giữa. Bộ digits (8x8): chữ số cao kín cả khung.
    return 1.0 if canh <= 8 else 20 / 28


def xu_ly_anh_nguoi_dung(tep, canh, x_min, x_max, dao_mau=None):
    """
    Đưa ảnh người dùng về đúng dạng dữ liệu lúc huấn luyện (chữ sáng, nền tối, canh x canh,
    thang giá trị [x_min, x_max]). dao_mau = None thì tự đoán theo độ sáng của viền ảnh.
    """
    anh_goc = mo_anh(tep)
    xam = np.asarray(anh_goc.convert('L'), dtype=float)
    if dao_mau is None:
        dao_mau = la_nen_sang(xam)
    xam_dao = 255 - xam if dao_mau else xam
    sach = lam_sach_nen(xam_dao)
    chu_so = cat_chu_so(sach)
    if chu_so is None:
        raise ValueError('Không tìm thấy chữ số trong ảnh')
    khung = dat_vao_khung(chu_so, canh, ty_le_chu_so(canh))
    vector = (x_min + khung / 255 * (x_max - x_min)).reshape(1, -1)
    return {'goc': np.asarray(anh_goc), 'xam': xam, 'dao_mau': dao_mau, 'sach': sach,
            'chu_so': chu_so, 'khung': khung, 'vector': vector}
