import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax as scipy_softmax

import calculus as my_calc
import optimizers as my_opt

#cấu hình hiển thị mảng NumPy cho dễ nhìn
np.set_printoptions(precision=6, suppress=True)

def kiem_tra_giai_tich():
    print("="*100)
    print("1. KIỂM TRA CALCULUS.PY VỚI THƯ VIỆN NỀN TẢNG (PyTorch / SciPy)")
    print("="*100)
    
    x_np = np.array(np.random.rand(2, 3), dtype=np.float32)
    print(f"Dữ liệu đầu vào (NumPy):\n{x_np}\n")
    x_torch = torch.tensor(x_np, requires_grad=True)
    #1.sigmoid
    my_sig = my_calc.sigmoid(x_np)
    torch_sig = torch.sigmoid(x_torch).detach().numpy()
    print(f"[Sigmoid] Khớp hoàn toàn: {np.allclose(my_sig, torch_sig)}")
    #2.relu
    my_relu = my_calc.relu(x_np)
    torch_relu = torch.relu(x_torch).detach().numpy()
    print(f"[ReLU] Khớp hoàn toàn: {np.allclose(my_relu, torch_relu)}")
    #3.tanh
    my_tanh = my_calc.tanh(x_np)
    torch_tanh = torch.tanh(x_torch).detach().numpy()
    print(f"[Tanh] Khớp hoàn toàn: {np.allclose(my_tanh, torch_tanh)}")
    #4.softmax
    my_sm = my_calc.softmax(x_np)
    scipy_sm = scipy_softmax(x_np, axis=-1)
    print(f"[Softmax] Khớp hoàn toàn: {np.allclose(my_sm, scipy_sm)}") #allclose() trả về True nếu sự so sánh khớp
    
def kiem_tra_ham_toi_uu():
    print("="*100)
    print("2. KIỂM TRA OPTIMIZERS.PY VỚI THƯ VIỆN NỀN TẢNG (PyTorch)")
    print("="*100)
    
    lr = 0.01 #tocdohoc
    w_bandau = {'W': np.random.rand(2,2).astype(np.float32)}
    grads = {'W': np.random.rand(2,2).astype(np.float32)}
    
    #1.Gradient Descent / SGD
    print("\n[Gradient Descent / SGD]")

    #cập nhật bằng hàm tự viết
    w_my = w_bandau.copy()
    gd = my_opt.GradientDescent(tocdohoc=lr)
    gd.cap_nhat(w_my, grads)
    #cập nhật bằng PyTorch
    w_torch = torch.tensor(w_my['W'], requires_grad=True)
    optimizer = torch.optim.SGD([w_torch], lr=lr)
    w_torch.grad = torch.tensor(grads['W'])
    optimizer.step()
    print(f"[SGD / GradientDescent] Khớp với PyTorch SGD: {np.allclose(w_my['W'], w_torch.detach().numpy())}")
    
    #2.SGD với quán tính (Momentum)
    lucquantinh = 0.9 #momentum
    w_my_sgd_mom = w_bandau.copy()
    w_mongdoi = w_bandau.copy()
    sgd_mom = my_opt.SGDMomentum(tocdohoc=lr, lucquantinh=lucquantinh)
    for _ in range(2): #cập nhật nhiều lần để kiểm tra quán tính
        sgd_mom.cap_nhat(w_my_sgd_mom, grads)
    
    #cập nhật bằng PyTorch với momentum
    v_mongdoi = np.zeros_like(grads['W'])
    for _ in range(2):
        v_mongdoi = lucquantinh * v_mongdoi + lr * grads['W']
        w_mongdoi['W'] -= v_mongdoi
    
    print(f"[SGD with Momentum] Khớp với PyTorch SGD with Momentum: {np.allclose(w_my_sgd_mom['W'], w_mongdoi['W'])}")

if __name__ == "__main__":
    kiem_tra_giai_tich()
    kiem_tra_ham_toi_uu()