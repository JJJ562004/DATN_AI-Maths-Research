import json
import os
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

CAC_COT_MAC_DINH = ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum', 'wind_speed_10m_max']

TEN_TIENG_VIET = {
    'temperature_2m_max': 'Nhiệt độ cao nhất (°C)',
    'temperature_2m_min': 'Nhiệt độ thấp nhất (°C)',
    'precipitation_sum': 'Lượng mưa (mm)',
    'wind_speed_10m_max': 'Gió mạnh nhất (km/h)',
}

THANH_PHO = {
    'Đà Nẵng': (16.0544, 108.2022),
    'Hà Nội': (21.0285, 105.8542),
    'Huế': (16.4637, 107.5909),
    'Nha Trang': (12.2388, 109.1967),
    'TP. Hồ Chí Minh': (10.8231, 106.6297),
    'Cần Thơ': (10.0452, 105.7469),
}


def ten_hien_thi(cot):
    return TEN_TIENG_VIET.get(cot, cot)


def la_cot_mua(cot):
    return 'precip' in cot.lower() or 'rain' in cot.lower()


def tai_open_meteo(vi_do, kinh_do, tu_ngay, den_ngay, thu_muc='du_lieu', cac_cot=CAC_COT_MAC_DINH):
    # dữ liệu ngày từ Open-Meteo Historical Weather API (không cần API key), lưu lại CSV để lần sau không tải lại
    os.makedirs(thu_muc, exist_ok=True)
    duong_dan = os.path.join(thu_muc, f'thoi_tiet_{vi_do:.2f}_{kinh_do:.2f}_{tu_ngay}_{den_ngay}.csv')
    if os.path.exists(duong_dan):
        return pd.read_csv(duong_dan, parse_dates=['time']), duong_dan

    tham_so = {'latitude': vi_do, 'longitude': kinh_do, 'start_date': str(tu_ngay), 'end_date': str(den_ngay),
               'daily': ','.join(cac_cot), 'timezone': 'auto'}
    url = 'https://archive-api.open-meteo.com/v1/archive?' + urllib.parse.urlencode(tham_so)
    try:
        with urllib.request.urlopen(url, timeout=60) as phan_hoi:
            du_lieu = json.loads(phan_hoi.read().decode('utf-8'))
    except urllib.error.HTTPError as loi:
        noi_dung = loi.read().decode('utf-8', errors='ignore')
        raise ValueError(f'Open-Meteo báo lỗi {loi.code}: {noi_dung}')
    except urllib.error.URLError as loi:
        raise ValueError(f'Không kết nối được tới Open-Meteo ({loi.reason}). Hãy kiểm tra mạng hoặc dùng file CSV.')
    if 'daily' not in du_lieu:
        raise ValueError(f"Open-Meteo không trả về dữ liệu ngày: {du_lieu.get('reason', du_lieu)}")

    df = pd.DataFrame(du_lieu['daily'])
    df['time'] = pd.to_datetime(df['time'])
    df.to_csv(duong_dan, index=False)
    return df, duong_dan


def doc_csv(tep):
    df = pd.read_csv(tep)
    for ten in df.columns:
        if ten.strip().lower() in ('time', 'date', 'ngay', 'ngày', 'datetime'):
            df = df.rename(columns={ten: 'time'})
            break
    else:
        raise ValueError('Không thấy cột ngày. Cột ngày phải tên là time, date hoặc ngay.')
    df['time'] = pd.to_datetime(df['time'])
    return df


def tao_du_lieu_mo_phong(tu_nam=2012, den_nam=2024, seed=0):
    # CHỈ ĐỂ THỬ GIAO DIỆN KHI KHÔNG CÓ MẠNG: không phải dữ liệu thật
    rng = np.random.default_rng(seed)
    ngay = pd.date_range(f'{tu_nam}-01-01', f'{den_nam}-12-31')
    goc = 2 * np.pi * (ngay.dayofyear.to_numpy() - 1) / 365.25
    n = len(ngay)

    nhieu = np.zeros(n)
    for i in range(1, n):
        nhieu[i] = 0.6 * nhieu[i - 1] + rng.normal(0, 1)
    nhiet_cao = 29.5 + 4.5 * np.sin(goc - 1.51) + 1.3 * nhieu
    nhiet_thap = 23.5 + 4.0 * np.sin(goc - 1.60) + 0.8 * nhieu + rng.normal(0, 0.6, n)

    xac_suat_mua = 0.10 + 0.55 * (0.5 + 0.5 * np.sin(goc - 3.59)) ** 2
    co_mua = rng.random(n) < xac_suat_mua
    luong_mua = np.where(co_mua, rng.lognormal(1.8 + 0.8 * (0.5 + 0.5 * np.sin(goc - 3.59)), 1.0), 0.0)
    gio = 13 + 3.5 * (0.5 + 0.5 * np.sin(goc - 3.59)) + rng.gamma(4, 1.0, n) - 4
    return pd.DataFrame({'time': ngay, 'temperature_2m_max': nhiet_cao.round(1),
                         'temperature_2m_min': nhiet_thap.round(1),
                         'precipitation_sum': luong_mua.round(1), 'wind_speed_10m_max': gio.round(1)})


def lam_sach(df, cac_cot):
    df = df[['time'] + list(cac_cot)].copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.drop_duplicates('time').sort_values('time')
    so_dong_goc = len(df)
    df = df.dropna().reset_index(drop=True)
    return df, so_dong_goc - len(df)


def chia_theo_thoi_gian(df, ty_le_kiem_dinh=0.15, ty_le_kiem_thu=0.15):
    # dữ liệu chuỗi thời gian phải chia theo thứ tự ngày (quá khứ -> tương lai), không xáo trộn
    n = len(df)
    n_test = int(n * ty_le_kiem_thu)
    n_val = int(n * ty_le_kiem_dinh)
    n_train = n - n_val - n_test
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


def dac_trung_ngay(ngay, so_hoa_ba=3):
    # ngày -> sin, cos của chu kỳ năm và các hoà ba bậc cao hơn (mùa mưa và mùa khô không đối xứng)
    ngay = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(ngay)))
    goc = 2 * np.pi * (ngay.dayofyear.to_numpy().astype(float) - 1) / 365.25
    cot, ten = [], []
    for k in range(1, so_hoa_ba + 1):
        cot += [np.sin(k * goc), np.cos(k * goc)]
        ten += [f'sin{k}', f'cos{k}']
    return np.column_stack(cot), ten
