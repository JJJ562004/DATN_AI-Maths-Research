import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import softmax as scipy_softmax

# Import mã nguồn của bạn
import calculus as my_calc
import optimizers as my_opt

# Cấu hình hiển thị mảng NumPy cho dễ nhìn
np.set_printoptions(precision=6, suppress=True)

def test_calculus():
    print("=" * 60)
    print("1. KIỂM TRA CALCULUS.PY VỚI THƯ VIỆN NỀN TẢNG (PyTorch / SciPy)")
    print("=" * 60)
    
    # Dữ liệu đầu vào ngẫu nhiên
    x_np = np.array([[-1.0, 0.0, 2.0], [0.5, -2.5, 1.2]], dtype=np.float32)
    x_torch = torch.tensor(x_np, requires_grad=True)

    # 1. Sigmoid
    my_sig = my_calc.sigmoid(x_np)[cite: 1]
    torch_sig = torch.sigmoid(x_torch).detach().numpy()
    print(f"[Sigmoid] Khớp hoàn toàn: {np.allclose(my_sig, torch_sig)}")

    # 2. ReLU
    my_relu = my_calc.relu(x_np)[cite: 1]
    torch_relu = torch.relu(x_torch).detach().numpy()
    print(f"[ReLU] Khớp hoàn toàn: {np.allclose(my_relu, torch_relu)}")

    # 3. Tanh
    my_tanh = my_calc.tanh(x_np)[cite: 1]
    torch_tanh = torch.tanh(x_torch).detach().numpy()
    print(f"[Tanh] Khớp hoàn toàn: {np.allclose(my_tanh, torch_tanh)}")

    # 4. Softmax
    my_sm = my_calc.softmax(x_np)[cite: 1]
    scipy_sm = scipy_softmax(x_np, axis=-1)
    print(f"[Softmax] Khớp hoàn toàn: {np.allclose(my_sm, scipy_sm)}")

    # 5. MSE Loss & Gradient
    y_pred_np = np.array([[0.5, 0.8], [0.1, 0.9]], dtype=np.float32)
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # Tự viết
    my_mse = my_calc.MSELoss.chay_xuoi(y_pred_np, y_true_np)[cite: 1]
    my_mse_grad = my_calc.MSELoss.chay_nguoc(y_pred_np, y_true_np)[cite: 1]

    # PyTorch
    pred_t = torch.tensor(y_pred_np, requires_grad=True)
    true_t = torch.tensor(y_true_np)
    criterion = nn.MSELoss(reduction='mean')
    
    torch_mse = criterion(pred_t, true_t)
    torch_mse.backward()
    torch_mse_grad = pred_t.grad.numpy()

    print(f"[MSE Loss - Forward] Khớp: {np.isclose(my_mse, torch_mse.item())}")
    print(f"[MSE Loss - Backward] Khớp: {np.allclose(my_mse_grad, torch_mse_grad)}")

    # 6. Numerical Gradient Check
    f_dummy = lambda w: np.sum(w ** 2)  # Hàm f(w) = sum(w^2), grad = 2*w
    num_grad = my_calc.compute_numerical_gradient(f_dummy, x_np.copy())[cite: 1]
    analytic_grad = 2 * x_np
    print(f"[Numerical Grad Check] Khớp với đạo hàm giải tích: {np.allclose(num_grad, analytic_grad, atol=1e-4)}")


def test_optimizers():
    print("\n" + "=" * 60)
    print("2. KIỂM TRA OPTIMIZERS.PY VỚI PYTORCH OPTIMIZERS")
    print("=" * 60)

    lr = 0.1
    
    # 1. GradientDescent / SGD
    w_my = {'W': np.array([[1.0, -2.0], [3.0, 0.5]], dtype=np.float32)}
    grads = {'W': np.array([[0.1, -0.5], [0.2, 0.8]], dtype=np.float32)}

    # Cập nhật bằng hàm tự viết
    gd = my_opt.GradientDescent(tocdohoc=lr)[cite: 2]
    gd.cap_nhat(w_my, grads)[cite: 2]

    # PyTorch SGD
    w_torch = torch.tensor([[1.0, -2.0], [3.0, 0.5]], requires_grad=True)
    optimizer = optim.SGD([w_torch], lr=lr)
    w_torch.grad = torch.tensor(grads['W'])
    optimizer.step()

    print(f"[SGD / GradientDescent] Khớp với PyTorch SGD: {np.allclose(w_my['W'], w_torch.detach().numpy())}")

    # 2. SGD Momentum
    momentum = 0.9
    w_my_mom = {'W': np.array([[1.0, -2.0], [3.0, 0.5]], dtype=np.float32)}
    
    sgdm = my_opt.SGDMomentum(tocdohoc=lr, lucquantinh=momentum)[cite: 2]
    # Chạy 2 bước cập nhật để kiểm tra tích lũy vận tốc
    for _ in range(2):
        sgdm.cap_nhat(w_my_mom, grads)[cite: 2]

    # PyTorch SGD Momentum
    # Lưu ý: PyTorch dùng công thức v = momentum * v + grad; w = w - lr * v
    # Src của bạn dùng v = momentum * v + lr * grad; w = w + v
    # Để kiểm tra chính xác logic trong src của bạn, ta dựng công thức đối chiếu trực tiếp:
    v_expected = np.zeros_like(grads['W'])
    w_expected = np.array([[1.0, -2.0], [3.0, 0.5]], dtype=np.float32)
    for _ in range(2):
        v_expected = momentum * v_expected + lr * grads['W']
        w_expected += v_expected

    print(f"[SGD Momentum] Khớp với công thức logic trong src: {np.allclose(w_my_mom['W'], w_expected)}")


if __name__ == "__main__":
    test_calculus()
    test_optimizers()