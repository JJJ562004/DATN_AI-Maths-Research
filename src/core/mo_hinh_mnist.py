import time

import numpy as np

from src.script_from_scratch.calculus_modules.calculus import sigmoid, daoham_sigmoid, relu, daoham_relu, tanh, daoham_tanh, softmax


def tuyen_tinh(z):
    return z


def daoham_tuyen_tinh(z):
    return np.ones_like(z)


HAM_KICH_HOAT = {
    'relu': (relu, daoham_relu),
    'sigmoid': (sigmoid, daoham_sigmoid),
    'tanh': (tanh, daoham_tanh),
    None: (tuyen_tinh, daoham_tuyen_tinh),
}


class CrossEntropyLoss:
    # nhận logits, softmax được tính bên trong hàm mất mát
    @staticmethod
    def chay_xuoi(logits, y_onehot):
        p = softmax(logits)
        return -np.mean(np.sum(y_onehot * np.log(p + 1e-12), axis=1))

    @staticmethod
    def chay_nguoc(logits, y_onehot):
        return (softmax(logits) - y_onehot) / logits.shape[0]


class LopDense:
    def __init__(self, so_no_ron, kich_hoat=None):
        self.so_no_ron = so_no_ron
        self.kich_hoat = kich_hoat

    def khoi_tao(self, so_dau_vao, rng):
        if self.kich_hoat == 'relu':
            he_so = np.sqrt(2.0 / so_dau_vao)
        else:
            he_so = np.sqrt(1.0 / so_dau_vao)
        self.W = rng.standard_normal((so_dau_vao, self.so_no_ron)) * he_so
        self.b = np.zeros(self.so_no_ron)

    def chay_xuoi(self, x):
        f = HAM_KICH_HOAT[self.kich_hoat][0]
        self.x = x
        self.z = x @ self.W + self.b
        return f(self.z)

    def chay_nguoc(self, da):
        df = HAM_KICH_HOAT[self.kich_hoat][1]
        dz = da * df(self.z)
        self.dW = self.x.T @ dz
        self.db = dz.sum(axis=0)
        return dz @ self.W.T

    def __getstate__(self):
        # bỏ dữ liệu tạm khi lưu mô hình bằng pickle
        trang_thai = self.__dict__.copy()
        for ten in ('x', 'z', 'dW', 'db'):
            trang_thai.pop(ten, None)
        return trang_thai


class MoHinhTuanTu:
    def __init__(self, so_dau_vao, seed=0):
        self.so_dau_vao = so_dau_vao
        self.seed = seed
        self.cac_lop = []

    def them(self, lop):
        self.cac_lop.append(lop)

    def bien_dich(self, ham_mat_mat, bo_toi_uu, he_so_l2=0.0):
        self.ham_mat_mat = ham_mat_mat
        self.bo_toi_uu = bo_toi_uu
        self.he_so_l2 = he_so_l2
        rng = np.random.default_rng(self.seed)
        so_vao = self.so_dau_vao
        for lop in self.cac_lop:
            lop.khoi_tao(so_vao, rng)
            so_vao = lop.so_no_ron

    def tom_tat(self):
        tong = 0
        for i, lop in enumerate(self.cac_lop, start=1):
            so_tham_so = lop.W.size + lop.b.size
            tong += so_tham_so
            print(f'Lop {i}: Dense({lop.so_no_ron}, {lop.kich_hoat}) - {so_tham_so} tham so')
        print(f'Tong so tham so: {tong}')

    def chay_xuoi(self, X):
        a = X
        for lop in self.cac_lop:
            a = lop.chay_xuoi(a)
        return a

    def tinh_gradient(self, X, y):
        dau_ra = self.chay_xuoi(X)
        loss = self.ham_mat_mat.chay_xuoi(dau_ra, y)
        da = self.ham_mat_mat.chay_nguoc(dau_ra, y)
        for lop in reversed(self.cac_lop):
            da = lop.chay_nguoc(da)
        # điều chuẩn L2: loss_tong = loss + (lambda/2) * tổng ||W||^2
        he_so_l2 = getattr(self, 'he_so_l2', 0.0)
        if he_so_l2 > 0:
            for lop in self.cac_lop:
                lop.dW = lop.dW + he_so_l2 * lop.W
        return loss

    def lay_tham_so(self):
        thamso, grads = {}, {}
        for i, lop in enumerate(self.cac_lop):
            thamso[f'W{i}'] = lop.W
            thamso[f'b{i}'] = lop.b
            grads[f'W{i}'] = lop.dW
            grads[f'b{i}'] = lop.db
        return thamso, grads

    def huan_luyen(self, X, y, so_epoch=10, kich_thuoc_batch=64, du_lieu_kiem_dinh=None,
                   verbose=1, sau_moi_epoch=None, dung_som=False, kien_nhan=0):
        # dung_som=True: cuối huấn luyện khôi phục trọng số ở epoch có loss kiểm định thấp nhất
        # kien_nhan > 0: dừng hẳn nếu từng ấy epoch liền không có loss kiểm định tốt hơn
        rng = np.random.default_rng(self.seed)
        lich_su = {'loss': [], 'val_loss': [], 'val_acc': [],
                   'chuan_grad': [], 'chuan_trong_so': [], 'thoi_gian': [], 'epoch_tot_nhat': None}
        val_tot_nhat, trong_so_tot_nhat = np.inf, None
        for epoch in range(1, so_epoch + 1):
            bat_dau = time.time()
            thu_tu = rng.permutation(len(X))
            tong_loss, so_batch = 0, 0
            tong_chuan_grad = np.zeros(len(self.cac_lop))
            for i in range(0, len(X), kich_thuoc_batch):
                idx = thu_tu[i:i + kich_thuoc_batch]
                tong_loss += self.tinh_gradient(X[idx], y[idx])
                tong_chuan_grad += [np.linalg.norm(lop.dW) for lop in self.cac_lop]
                thamso, grads = self.lay_tham_so()
                self.bo_toi_uu.cap_nhat(thamso, grads)
                so_batch += 1
            lich_su['loss'].append(tong_loss / so_batch)
            lich_su['chuan_grad'].append(list(tong_chuan_grad / so_batch))
            lich_su['chuan_trong_so'].append([np.linalg.norm(lop.W) for lop in self.cac_lop])
            dong_in = f'epoch {epoch}/{so_epoch} - loss: {tong_loss / so_batch:.4f}'
            if du_lieu_kiem_dinh is not None:
                val_loss, val_acc = self.danh_gia(*du_lieu_kiem_dinh)
                lich_su['val_loss'].append(val_loss)
                lich_su['val_acc'].append(val_acc)
                dong_in += f' - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}'
            lich_su['thoi_gian'].append(time.time() - bat_dau)
            if verbose:
                print(dong_in)
            if sau_moi_epoch is not None:
                sau_moi_epoch(epoch, lich_su)
            if dung_som and du_lieu_kiem_dinh is not None:
                if val_loss < val_tot_nhat:
                    val_tot_nhat = val_loss
                    lich_su['epoch_tot_nhat'] = epoch
                    trong_so_tot_nhat = [(lop.W.copy(), lop.b.copy()) for lop in self.cac_lop]
                elif kien_nhan > 0 and epoch - lich_su['epoch_tot_nhat'] >= kien_nhan:
                    break
        if trong_so_tot_nhat is not None:
            # gán vào mảng cũ (W[...] = ...) để bộ tối ưu và tham chiếu vẫn trỏ đúng
            for lop, (W, b) in zip(self.cac_lop, trong_so_tot_nhat):
                lop.W[...] = W
                lop.b[...] = b
        return lich_su

    def danh_gia(self, X, y):
        dau_ra = self.chay_xuoi(X)
        loss = self.ham_mat_mat.chay_xuoi(dau_ra, y)
        acc = np.mean(np.argmax(dau_ra, axis=1) == np.argmax(y, axis=1))
        return loss, acc

    def du_doan_xac_suat(self, X):
        return softmax(self.chay_xuoi(X))

    def du_doan(self, X):
        return np.argmax(self.chay_xuoi(X), axis=1)
