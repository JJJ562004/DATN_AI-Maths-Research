import time
import warnings
import io

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier, MLPRegressor

from src.core.chi_so import do_chinh_xac, mae, precision_recall_f1, r2, rmse
from src.core.du_lieu_mnist import ChuanHoa, chia_tap, one_hot
from src.core.du_lieu_thoi_tiet import ten_hien_thi
from src.core.mo_hinh_mnist import CrossEntropyLoss, LopDense, MoHinhTuanTu
from src.core.mo_hinh_thoi_tiet import ChuanHoaThoiTiet
from src.script_from_scratch.calculus_modules.calculus import MSELoss
from src.script_from_scratch.calculus_modules.optimizers import SGDMomentum

TEN_TV = {'tu_viet': 'Tự viết', 'sklearn': 'scikit-learn', 'torch': 'PyTorch'}
KICH_HOAT_SKLEARN = {'relu': 'relu', 'tanh': 'tanh', 'sigmoid': 'logistic'}


# ----------------------------------------------------------------------------- chuẩn bị dữ liệu
def chuan_bi_mnist(X_train, y_train, X_test, y_test, so_anh=None):
    X_tr, y_tr, X_tc, y_tc = chia_tap(X_train, y_train)
    if so_anh:
        X_tr, y_tr = X_tr[:so_anh], y_tr[:so_anh]
    bo = ChuanHoa(None)
    Z_tr = bo.fit_transform(X_tr)
    return {'Xtr': Z_tr, 'Ytr': y_tr, 'Xva': bo.transform(X_tc), 'Yva': y_tc,
            'Xte': bo.transform(X_test), 'Yte': y_test, 'so_ra': int(max(y_train.max(), y_test.max()) + 1)}


def chuan_bi_thoi_tiet(df_tr, df_val, df_te, cac_cot, so_hoa_ba=3):
    ch = ChuanHoaThoiTiet(cac_cot, so_hoa_ba)
    X_tr, Y_tr = ch.fit_transform(df_tr)
    return {'Xtr': X_tr, 'Ytr': Y_tr, 'Xva': ch.bien_doi_x(df_val['time']), 'Yva': ch.bien_doi_y(df_val),
            'Xte': ch.bien_doi_x(df_te['time']), 'Yte': ch.bien_doi_y(df_te), 'so_ra': len(cac_cot),
            'chuan_hoa': ch, 'df_te': df_te, 'cac_cot': list(cac_cot)}


# ----------------------------------------------------------------------------- huấn luyện một lần chạy
def danh_gia_kiem_thu(kieu, d, du_doan):
    if kieu == 'phan_loai':
        _, _, f1 = precision_recall_f1(d['Yte'], du_doan, d['so_ra'])
        return {'chinh_xac': float(do_chinh_xac(d['Yte'], du_doan)), 'f1': float(np.mean(f1))}
    return {'rmse_chuan': float(np.sqrt(np.mean((d['Yte'] - du_doan) ** 2)))}


def chay_tu_viet(kieu, d, ch, seed):
    mang = MoHinhTuanTu(d['Xtr'].shape[1], seed=seed)
    for n in ch['lop_an']:
        mang.them(LopDense(n, ch['kich_hoat']))
    mang.them(LopDense(d['so_ra']))
    mang.bien_dich(CrossEntropyLoss if kieu == 'phan_loai' else MSELoss,
                   SGDMomentum(tocdohoc=ch['tocdohoc'], lucquantinh=ch['momentum']))
    khoi_tao = [(l.W.copy(), l.b.copy()) for l in mang.cac_lop]
    Y_tr, Y_va = d['Ytr'], d['Yva']
    if kieu == 'phan_loai':
        Y_tr, Y_va = one_hot(Y_tr, d['so_ra']), one_hot(Y_va, d['so_ra'])
    t0 = time.perf_counter()
    with np.errstate(all='ignore'):
        ls = mang.huan_luyen(d['Xtr'], Y_tr, so_epoch=ch['epoch'], kich_thuoc_batch=ch['batch'],
                             du_lieu_kiem_dinh=(d['Xva'], Y_va), verbose=0)
    thoi_gian = time.perf_counter() - t0
    du_doan = mang.du_doan(d['Xte']) if kieu == 'phan_loai' else mang.chay_xuoi(d['Xte'])
    val_acc = list(ls['val_acc']) if kieu == 'phan_loai' and ls.get('val_acc') else None
    return {'loss': list(ls['loss']), 'val_loss': list(ls['val_loss']), 'val_acc': val_acc, 'thoi_gian': thoi_gian,
            'kiem_thu': danh_gia_kiem_thu(kieu, d, du_doan), 'du_doan': du_doan}, khoi_tao


def chay_sklearn(kieu, d, ch, seed):
    tham_so = dict(hidden_layer_sizes=tuple(ch['lop_an']), activation=KICH_HOAT_SKLEARN[ch['kich_hoat']], solver='sgd',
                   alpha=0.0, batch_size=ch['batch'], learning_rate_init=ch['tocdohoc'], learning_rate='constant',
                   momentum=ch['momentum'], nesterovs_momentum=False, shuffle=True, random_state=seed)
    cls = kieu == 'phan_loai'
    mang = MLPClassifier(**tham_so) if cls else MLPRegressor(**tham_so)
    nhan = np.arange(d['so_ra'])
    loss, val_loss, val_acc = [], [], []
    phan_ky = False
    t0 = time.perf_counter()
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _ in range(ch['epoch']):
            if not phan_ky:
                try:
                    # partial_fit chạy đúng một epoch (duyệt hết dữ liệu theo từng mini-batch)
                    mang.partial_fit(d['Xtr'], d['Ytr'], classes=nhan) if cls else mang.partial_fit(d['Xtr'], d['Ytr'])
                except ValueError as loi:
                    if 'non-finite' not in str(loi):
                        raise
                    phan_ky = True
            if phan_ky:
                loss.append(np.nan)
                val_loss.append(np.nan)
                val_acc.append(np.nan)
                continue
            if cls:
                p = mang.predict_proba(d['Xva'])
                loss.append(float(mang.loss_))
                if np.isfinite(p).all():
                    val_loss.append(float(log_loss(d['Yva'], p, labels=nhan)))
                    val_acc.append(float(np.mean(np.argmax(p, axis=1) == d['Yva'])))
                else:
                    val_loss.append(np.nan)
                    val_acc.append(np.nan)
            else:
                loss.append(float(2 * mang.loss_))
                val_loss.append(float(np.mean((d['Yva'] - mang.predict(d['Xva'])) ** 2)))
    thoi_gian = time.perf_counter() - t0
    if phan_ky:
        kiem_thu = {'chinh_xac': np.nan, 'f1': np.nan} if cls else {'rmse_chuan': np.nan}
        du_doan = np.full(len(d['Xte']), -1) if cls else np.full((len(d['Xte']), d['so_ra']), np.nan)
    else:
        du_doan = mang.predict(d['Xte'])
        kiem_thu = danh_gia_kiem_thu(kieu, d, du_doan)
    return {'loss': loss, 'val_loss': val_loss, 'val_acc': val_acc if cls else None, 'thoi_gian': thoi_gian,
            'kiem_thu': kiem_thu, 'du_doan': du_doan}

def chay_torch(kieu, d, ch, seed, khoi_tao=None):
    torch.manual_seed(seed)
    cls = kieu == 'phan_loai'
    kich_hoat = {'relu': torch.nn.ReLU, 'tanh': torch.nn.Tanh, 'sigmoid': torch.nn.Sigmoid}[ch['kich_hoat']]
    cac_lop, so_vao = [], d['Xtr'].shape[1]
    for n in ch['lop_an']:
        cac_lop += [torch.nn.Linear(so_vao, n), kich_hoat()]
        so_vao = n
    cac_lop.append(torch.nn.Linear(so_vao, d['so_ra']))
    mang = torch.nn.Sequential(*cac_lop).double()
    if khoi_tao is not None:
        tuyen_tinh = [m for m in mang if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for m, (W, b) in zip(tuyen_tinh, khoi_tao):
                m.weight.copy_(torch.from_numpy(np.ascontiguousarray(W.T, dtype=np.float64)))
                m.bias.copy_(torch.from_numpy(np.ascontiguousarray(b, dtype=np.float64).reshape(-1)))
    toi_uu = torch.optim.SGD(mang.parameters(), lr=ch['tocdohoc'], momentum=ch['momentum'])
    ham_loss = torch.nn.CrossEntropyLoss() if cls else torch.nn.MSELoss()

    def sang_tensor(Y):
        return torch.from_numpy(np.asarray(Y)).long() if cls else torch.from_numpy(np.asarray(Y, dtype=np.float64))
    X_tr, Y_tr = torch.from_numpy(np.asarray(d['Xtr'], dtype=np.float64)), sang_tensor(d['Ytr'])
    X_va, Y_va = torch.from_numpy(np.asarray(d['Xva'], dtype=np.float64)), sang_tensor(d['Yva'])
    X_te = torch.from_numpy(np.asarray(d['Xte'], dtype=np.float64))
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    loss, val_loss, val_acc = [], [], []
    t0 = time.perf_counter()
    for _ in range(ch['epoch']):
        thu_tu = rng.permutation(n)
        tong, so_batch = 0.0, 0
        mang.train()
        for i in range(0, n, ch['batch']):
            chi_so = torch.from_numpy(thu_tu[i:i + ch['batch']])
            toi_uu.zero_grad()
            l = ham_loss(mang(X_tr[chi_so]), Y_tr[chi_so])
            l.backward()
            toi_uu.step()
            tong += float(l.item())
            so_batch += 1
        loss.append(tong / so_batch)
        mang.eval()
        with torch.no_grad():
            dau_ra = mang(X_va)
            val_loss.append(float(ham_loss(dau_ra, Y_va).item()))
            if cls:
                val_acc.append(float((dau_ra.argmax(dim=1) == Y_va).double().mean().item()))
    thoi_gian = time.perf_counter() - t0
    with torch.no_grad():
        dau_ra = mang(X_te)
    du_doan = dau_ra.argmax(dim=1).numpy() if cls else dau_ra.numpy()
    return {'loss': loss, 'val_loss': val_loss, 'val_acc': val_acc if cls else None, 'thoi_gian': thoi_gian,
            'kiem_thu': danh_gia_kiem_thu(kieu, d, du_doan), 'du_doan': du_doan}


def chay_mot_lan(kieu, d, ch, seed, thu_vien, dong_bo=True):
    # trả về {tên thư viện: kết quả} cho một seed
    tu_viet, khoi_tao = chay_tu_viet(kieu, d, ch, seed)
    ket_qua = {'tu_viet': tu_viet}
    for tv in thu_vien:
        if tv == 'sklearn':
            ket_qua['sklearn'] = chay_sklearn(kieu, d, ch, seed)
        elif tv == 'torch':
            ket_qua['torch'] = chay_torch(kieu, d, ch, seed, khoi_tao if dong_bo else None)
    return ket_qua


def chay_thuc_nghiem(kieu, d, ch, cac_seed, thu_vien, dong_bo=True, tien_do=None):
    ket_qua = {}
    for i, seed in enumerate(cac_seed):
        for tv, r in chay_mot_lan(kieu, d, ch, seed, thu_vien, dong_bo).items():
            ket_qua[(tv, seed)] = r
        if tien_do:
            tien_do((i + 1) / len(cac_seed))
    return ket_qua


def quet_toc_do_hoc(kieu, d, ch, danh_sach_lr, thu_vien, seed=0, dong_bo=True, tien_do=None):
    # huấn luyện lại với nhiều tốc độ học để xem độ ổn định hội tụ, loss = inf/NaN nghĩa là phân kỳ
    hang_loss, hang_chi_so = [], []
    for i, lr in enumerate(danh_sach_lr):
        kq = chay_mot_lan(kieu, d, {**ch, 'tocdohoc': float(lr)}, seed, thu_vien, dong_bo)
        hang_loss.append({TEN_TV[tv]: _huu_han(r['val_loss'][-1]) for tv, r in kq.items()})
        khoa = 'chinh_xac' if kieu == 'phan_loai' else 'rmse_chuan'
        hang_chi_so.append({TEN_TV[tv]: r['kiem_thu'][khoa] for tv, r in kq.items()})
        if tien_do:
            tien_do((i + 1) / len(danh_sach_lr))
    chi_muc = [str(lr) for lr in danh_sach_lr]
    return {'val_loss': pd.DataFrame(hang_loss, index=chi_muc),
            'kiem_thu': pd.DataFrame(hang_chi_so, index=chi_muc)}


def _huu_han(x):
    return float(x) if np.isfinite(x) else np.nan


# ----------------------------------------------------------------------------- tổng hợp
def _cac_tv(ket_qua):
    co = {tv for tv, _ in ket_qua}
    return [tv for tv in TEN_TV if tv in co]


def _cac_seed(ket_qua):
    return sorted({s for _, s in ket_qua})


def _mang(ket_qua, tv, khoa):
    return np.array([ket_qua[(tv, s)][khoa] for s in _cac_seed(ket_qua)], dtype=float)  # (số seed, số epoch)


def _epoch_giam_95(L):
    giam = L[0] - L[-1]
    if not np.isfinite(giam) or giam <= 0:
        return np.nan
    return float(np.argmax(L[0] - L >= 0.95 * giam) + 1)


def tong_hop(kieu, ket_qua, d):
    cac_tv, cac_seed = _cac_tv(ket_qua), _cac_seed(ket_qua)
    cls = kieu == 'phan_loai'
    so_epoch = len(ket_qua[(cac_tv[0], cac_seed[0])]['loss'])
    chi_muc = range(1, so_epoch + 1)
    kq = {}
    khoa_duong_cong = ['loss', 'val_loss'] + (['val_acc'] if cls else [])
    for khoa in khoa_duong_cong:
        tb = {TEN_TV[tv]: _mang(ket_qua, tv, khoa).mean(axis=0) for tv in cac_tv}
        sd = {TEN_TV[tv]: _mang(ket_qua, tv, khoa).std(axis=0) for tv in cac_tv}
        kq[khoa] = pd.DataFrame(tb, index=chi_muc)
        kq[khoa + '_std'] = pd.DataFrame(sd, index=chi_muc)

    khoa_kt = 'chinh_xac' if cls else 'rmse_chuan'
    hang_cuoi, hang_hoi_tu = [], []
    for tv in cac_tv:
        L, V = _mang(ket_qua, tv, 'loss'), _mang(ket_qua, tv, 'val_loss')
        kt = np.array([ket_qua[(tv, s)]['kiem_thu'][khoa_kt] for s in cac_seed])
        tg = np.array([ket_qua[(tv, s)]['thoi_gian'] for s in cac_seed])
        dong = {'Thư viện': TEN_TV[tv], 'Loss huấn luyện cuối (tb)': L[:, -1].mean(), 'Loss huấn luyện cuối (std)': L[:, -1].std(),
                'Loss kiểm định cuối (tb)': V[:, -1].mean(), 'Loss kiểm định cuối (std)': V[:, -1].std()}
        if cls:
            f1 = np.array([ket_qua[(tv, s)]['kiem_thu']['f1'] for s in cac_seed])
            dong.update({'Độ chính xác kiểm thử (tb)': kt.mean(), 'Độ chính xác kiểm thử (std)': kt.std(),
                         'Macro-F1 (tb)': f1.mean()})
        else:
            dong.update({'RMSE chuẩn hoá kiểm thử (tb)': kt.mean(), 'RMSE chuẩn hoá kiểm thử (std)': kt.std()})
        dong['Thời gian huấn luyện (s, tb)'] = tg.mean()
        hang_cuoi.append(dong)

        chenh = np.nan if tv == 'tu_viet' else float(np.mean(
            [np.abs(_mang(ket_qua, tv, 'loss')[i] - _mang(ket_qua, 'tu_viet', 'loss')[i]).max() for i in range(len(cac_seed))]))
        hang_hoi_tu.append({
            'Thư viện': TEN_TV[tv], 'Loss epoch 1 (tb)': L[:, 0].mean(), 'Loss epoch cuối (tb)': L[:, -1].mean(),
            'Loss kiểm định nhỏ nhất (tb)': V.min(axis=1).mean(),
            'Epoch có loss kiểm định nhỏ nhất (tb)': float(np.mean(V.argmin(axis=1) + 1)),
            'Epoch đạt 95% mức giảm loss (tb)': _tb_bo_nan([_epoch_giam_95(L[i]) for i in range(len(cac_seed))]),
            'Lệch loss lớn nhất so với tự viết (tb)': 0.0 if tv == 'tu_viet' else chenh})
    kq['bang_cuoi'] = pd.DataFrame(hang_cuoi)
    kq['bang_hoi_tu'] = pd.DataFrame(hang_hoi_tu)

    if not cls:
        ch = d['chuan_hoa']
        thuc = d['df_te'][d['cac_cot']].to_numpy(float)
        ten_cot = [ten_hien_thi(c) for c in d['cac_cot']]
        rm, ma, r2b = {}, {}, {}
        for tv in cac_tv:
            ds = [ch.dao_y(np.array(ket_qua[(tv, s)]['du_doan'], float).copy()) for s in cac_seed]
            rm[TEN_TV[tv]] = np.mean([[rmse(thuc[:, j], p[:, j]) for j in range(len(ten_cot))] for p in ds], axis=0)
            ma[TEN_TV[tv]] = np.mean([[mae(thuc[:, j], p[:, j]) for j in range(len(ten_cot))] for p in ds], axis=0)
            r2b[TEN_TV[tv]] = np.mean([[r2(thuc[:, j], p[:, j]) for j in range(len(ten_cot))] for p in ds], axis=0)
        kq['rmse'] = pd.DataFrame(rm, index=ten_cot).T
        kq['mae'] = pd.DataFrame(ma, index=ten_cot).T
        kq['r2'] = pd.DataFrame(r2b, index=ten_cot).T
    #kq['nhan_xet'] = nhan_xet(kieu, kq['bang_cuoi'], kq['bang_hoi_tu'], len(cac_seed))
    return kq


def _tb_bo_nan(ds):
    ds = np.array(ds, dtype=float)
    return float(np.nanmean(ds)) if not np.all(np.isnan(ds)) else np.nan


# def nhan_xet(kieu, bang_cuoi, bang_hoi_tu, so_seed):
#     cls = kieu == 'phan_loai'
#     cot = 'Độ chính xác kiểm thử (tb)' if cls else 'RMSE chuẩn hoá kiểm thử (tb)'
#     cot_sd = cot.replace('(tb)', '(std)')
#     ten_cot = 'độ chính xác kiểm thử' if cls else 'RMSE chuẩn hoá kiểm thử'
#     b = bang_cuoi.set_index('Thư viện')
#     cau = []
#     tv = b.loc['Tự viết']
#     for ten in b.index:
#         if ten == 'Tự viết':
#             continue
#         khac = tv[cot] - b.loc[ten, cot]
#         dao_dong = max(tv[cot_sd], b.loc[ten, cot_sd])
#         cau.append(f'So với {ten}: {ten_cot} của thư viện tự viết là {tv[cot]:.4f}, của {ten} là {b.loc[ten, cot]:.4f} '
#                    f'(chênh {khac:+.4f}; độ lệch chuẩn giữa {so_seed} lần chạy lớn nhất là {dao_dong:.4f}). '
#                    + ('Chênh lệch nằm trong mức dao động giữa các lần chạy.' if abs(khac) <= dao_dong and so_seed > 1
#                       else ('Cần chạy thêm seed để kết luận về chênh lệch này.' if so_seed == 1
#                             else 'Chênh lệch lớn hơn mức dao động giữa các lần chạy.')))
#     h = bang_hoi_tu.set_index('Thư viện')
#     for ten in h.index:
#         if ten != 'Tự viết':
#             cau.append(f'Đường hội tụ ({ten} so với tự viết): loss huấn luyện lệch lớn nhất {h.loc[ten, "Lệch loss lớn nhất so với tự viết (tb)"]:.2e}; '
#                        f'epoch đạt 95% mức giảm loss: {h.loc[ten, "Epoch đạt 95% mức giảm loss (tb)"]:.1f} '
#                        f'so với {h.loc["Tự viết", "Epoch đạt 95% mức giảm loss (tb)"]:.1f} của tự viết.')
#     return cau


def bang_dai(ket_qua):
    # mọi lần chạy ở dạng bảng dài (thư viện, seed, epoch, loss, ...) để xuất CSV và vẽ lại đồ thị trong báo cáo
    hang = []
    for (tv, seed), r in ket_qua.items():
        for e in range(len(r['loss'])):
            hang.append({'thu_vien': TEN_TV[tv], 'seed': seed, 'epoch': e + 1, 'loss_huan_luyen': r['loss'][e],
                         'loss_kiem_dinh': r['val_loss'][e], 'do_chinh_xac_kiem_dinh': r['val_acc'][e] if r['val_acc'] else np.nan})
    return pd.DataFrame(hang)


def ve_hinh_png(kq, kieu, tieu_de):
    cac_khoa = [('loss', 'Loss huấn luyện'), ('val_loss', 'Loss kiểm định')]
    if kieu == 'phan_loai':
        cac_khoa.append(('val_acc', 'Độ chính xác kiểm định'))
    fig, truc = plt.subplots(1, len(cac_khoa), figsize=(5 * len(cac_khoa), 3.8))
    kieu_net = {'Tự viết': '-', 'scikit-learn': '--', 'PyTorch': ':'}
    for ax, (khoa, ten) in zip(truc, cac_khoa):
        for cot in kq[khoa].columns:
            ax.plot(kq[khoa].index, kq[khoa][cot], kieu_net.get(cot, '-'), label=cot, linewidth=1.8)
            ax.fill_between(kq[khoa].index, kq[khoa][cot] - kq[khoa + '_std'][cot], kq[khoa][cot] + kq[khoa + '_std'][cot], alpha=0.15)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ten)
        ax.set_title(ten)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(tieu_de)
    fig.tight_layout()
    bo_nho = io.BytesIO()
    fig.savefig(bo_nho, format='png', dpi=160)
    plt.close(fig)
    return bo_nho.getvalue()
