import numpy as np


def do_chinh_xac(y_thuc, y_du_doan):
    return np.mean(y_thuc == y_du_doan)


def ma_tran_nham_lan(y_thuc, y_du_doan, so_lop=10):
    cm = np.zeros((so_lop, so_lop), dtype=int)
    for thuc, dd in zip(y_thuc, y_du_doan):
        cm[thuc, dd] += 1
    return cm


def precision_recall_f1(y_thuc, y_du_doan, so_lop=10):
    cm = ma_tran_nham_lan(y_thuc, y_du_doan, so_lop)
    tp = np.diag(cm)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def mse(y_thuc, y_du_doan):
    return np.mean((y_thuc - y_du_doan) ** 2)

def mae(y_thuc, y_du_doan):
    return np.mean(np.abs(y_thuc - y_du_doan))

def rmse(y_thuc, y_du_doan):
    return np.sqrt(np.mean((y_thuc - y_du_doan) ** 2))

def r2(y_thuc, y_du_doan):
    tong_binh_phuong_du = np.sum((y_thuc - y_du_doan) ** 2)
    tong_binh_phuong_tong = np.sum((y_thuc - np.mean(y_thuc)) ** 2)
    return 1 - tong_binh_phuong_du / tong_binh_phuong_tong