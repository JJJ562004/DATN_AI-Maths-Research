import numpy as np

# Hàm kích hoạt và đạo hàm của chúng phục vụ backpropagation, việc học trong mạng nơ-ron
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def daoham_sigmoid(x):
    return sigmoid(x) * (1 - sigmoid(x))

def softmax(x):
    exp_x = np.exp(x-np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True) 

def daoham_softmax(x):
    s = softmax(x)
    s = np.atleast_2d(s)
    #s[:, :, None] dạng (N, C, 1) với N là số lượng mẫu và C là số lượng lớp, 1 là chiều mở rộng để nhân ma trận
    #s[:, None, :] dạng (N, 1, C)
    #khi nhân mở rộng thành (N, C, C)
    tensor1 = s[:, :, None] * s[:, None, :] #
    tensor2 = s[:, None, :] * np.eye(s.shape[-1]) #dạng (N, 1, C)
    return tensor2 - tensor1

def relu(x):
    return np.maximum(0, x)

def daoham_relu(x):
    return np.where(x > 0, 1, 0)

def tanh(x):
    return np.tanh(x)

def daoham_tanh(x):
    return 1 - np.tanh(x)**2

# Hàm mất mát và gradient
class MSELoss:
    """" Sai số bình phương trung bình cho bài toán hồi quy """
    @staticmethod
    def chay_xuoi(y_pred, y_true):
        """ Hàm chạy xuôi: tính giá trị mất mát MSE giữa dự đoán và giá trị thực """
        return np.mean((y_pred - y_true) ** 2)
    @staticmethod
    def chay_nguoc(y_pred, y_true):
        """ Hàm chạy ngược: tính gradient của hàm mất mát MSE theo y_pred """
        # Gradient của hàm MSE loss theo y_pred, grad(f(x)) = 2 * (y_pred - y_true) / n, trong đó n là số lượng mẫu
        return 2 * (y_pred - y_true) / y_true.size


#Kiểm tra đạo hàm Gradient trong công thức huấn luyện xem công thức huấn luyện có đúng hay không 
def tinh_gradient_theo_so_hoc(f, x, h=1e-5):
    """
    Tính gradient số học của hàm f tại điểm x bằng phương pháp sai phân hữu hạn.
    df/dx ≈ (f(x + h) - f(x - h)) / (2 * h)
    f: Hàm cần tính gradient, nhận đầu vào là mảng numpy và trả về một giá trị số.
    x: Điểm tại đó cần tính gradient (mảng numpy).
    h: Bước nhỏ để tính sai phân hữu hạn.
    """
    grad = np.zeros_like(x)
    vong_lap = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not vong_lap.finished:
        idx = vong_lap.multi_index
        giatricu = x[idx]
        x[idx] = giatricu + h
        fx_cong = f(x)
        x[idx] = giatricu - h
        fx_tru = f(x)
        x[idx] = giatricu
        grad[idx] = (fx_cong - fx_tru) / (2 * h)
        vong_lap.iternext()
    return grad