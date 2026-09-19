import sys, subprocess

import streamlit as st
import numpy as np
import torch
from scipy.special import softmax as scipy_softmax

import calculus as my_calc
import optimizers as my_opt

#cấu hình streamlit
st.set_page_config(page_title="Kiểm tra thư viện Giải Tích và Hàm Tối Ưu", layout="wide")
st.title("Trực quan kiểm tra Giải Tích và Hàm Tối Ưu")

tab1, tab2 = st.tabs(["1. Giải Tích (Calculus)"], ["2. Hàm Tối Ưu (Optimizers)"])

def xuat_ket_qua_so_sanh(ten, my_ket_qua, chuan_ket_qua, khop):
    st.subheader(ten)
    col1, col2 = st.columns(2)
    with col1:
        st.write("Hàm tự viết:")
        st.dataframe(my_ket_qua)
    with col2:
        st.write("Thư viện nền tảng")
        st.dataframe(chuan_ket_qua)
    
    if khop:
        st.success(f"[{ten}] kết quả khớp không: {khop}")
    else:
        st.error(f"[{ten}] kết quả khớp không: {khop}")
    st.divider()

with tab1:
    st.header("Kiểm tra các hàm kích hoạt và hàm mất mát (Loss Function)")
    
    x_np = np.random.rand(2, 3).astype(np.float32)
    x_torch = torch.tensor(x_np, requires_grad=True)
    
    st.write("Dữ liệu đầu vào từ thư viện numpy: ")
    st.dataframe(x_np)
    st.divider()

    #1.Sigmoid
    my_sig = my_calc.sigmoid(x_np)
    torch_sig = torch.sigmoid(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("Sigmoid", my_sig, torch_sig, np.allclose(my_sig, torch_sig))
    
    #2.Relu
    my_relu = my_calc.relu(x_np)
    torch_relu = torch.relu(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("ReLU", my_relu, torch_relu, np.allclose(my_relu, torch_relu))
    
    #3.Tanh
    my_tanh = my_calc.tanh(x_np)
    torch_tanh = torch.tanh(x_torch).detach().numpy()
    xuat_ket_qua_so_sanh("Tanh", my_tanh, torch_tanh, np.allclose(my_tanh, torch_tanh))

    #4.Softmax
    my_sm = my_calc.softmax(x_np)
    scipy_sm = scipy_softmax(x_np, axis=-1)
    xuat_ket_qua_so_sanh("Softmax", my_sm, scipy_sm, np.allclose(my_sm, scipy_sm))
    
    #5.Hàm mất mát MSE Gradient
    st.subheader("MSE Gradient")
    y_pred = np.random.rand(2, 2).astype(np.float64)
    y_true = np.random.rand(2, 2).astype(np.float64)
    
    my_grad_mse = my_calc.MSELoss.chay_nguoc(y_pred=y_pred, y_true=y_true)
    f_loss = lambda yp: my_calc.MSELoss.chay_xuoi(yp, y_true)
    grad_so_hoc = my_calc.tinh_gradient_theo_so_hoc(f_loss, y_pred)
    
    xuat_ket_qua_so_sanh("MSE Gradient", my_grad_mse, grad_so_hoc, np.allclose(my_grad_mse, grad_so_hoc))
    
with tab2:
    st.header("Kiểm tra các hàm thuật toán tối ưu")
    lr = 0.01
    w_bandau = {"W": np.random.rand(2, 2).astype(np.float32)}
    grads = {"W": np.random.rand(2, 2).astype(np.float32)}
    
    col_w, col_g =st.columns(2)
    with col_w:
        st.write("Trọng số ban đầu W: ")
        st.dataframe(w_bandau['W'])
    with col_g:
        st.write("Gradients:")
        st.dataframe(grads["W"])
    st.divider()

    #1. Gradient Descent / SGD
    w_my_sgd = {'W': w_bandau['W'].copy()}
    w_torch_sgd = torch.tensor(w_bandau["W"].copy(), requires_grad=True)
    
    sgd = my_opt.SGD(tocdohoc=lr)
    sgd.cap_nhat(w_my_sgd, grads) 
    
    congcutoiuu_torch = torch.optim.SGD([w_torch_sgd], lr=lr)
    w_torch_sgd.grad = torch.tensor(grads["W"])
    congcutoiuu_torch.step()
    
    xuat_ket_qua_so_sanh("SGD/Gradient Descent", w_my_sgd["W"], w_torch_sgd.detach().numpy(), np.allclose(w_my_sgd['W'], w_torch_sgd.detach().numpy())) 
    
    #2. SGD có quán tính động lực (Momentum)
    lucquantinh = 0.9
    w_my_sgd_mom = w_bandau.copy()
    w_mom_mongdoi= w_bandau.copy()
    
    #cập nhật bằng hàm tự viết
    sgd_mom = my_opt.SGDMomentum(tocdohoc=lr, lucquantinh=lucquantinh)
    for _ in range(2):
        sgd_mom.cap_nhat(w_my_sgd_mom, grads)
    
    #cập nhật bằng thư viện torch
    v_mom_mongdoi = np.zeros_like(grads['W'])
    for _ in range(2):
        v_mom_mongdoi = lucquantinh * v_mom_mongdoi + lr*grads["W"]
        w_mom_mongdoi['W'] -= v_mom_mongdoi
    
    xuat_ket_qua_so_sanh("SGD quán tính động lực"), w_my_sgd_mom['W'], w_mom_mongdoi['w'], np.allclose(w_my_sgd_mom['W'], w_mom_mongdoi['W'])
    
if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])