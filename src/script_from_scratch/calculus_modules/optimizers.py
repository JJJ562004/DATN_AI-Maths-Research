import numpy as np

#Hàm tối ưu

class GradientDescent:
    """  Gradient Descent (GD) - Độ dốc
        Công thức cập nhật: θ = θ - lr * ∇θ
        lr: learning rate (tốc độ học)
        ∇θ: gradient của hàm mất mát theo tham số θ, cũng là trọng số cần cập nhật          
    """
    def __init__(self, tocdohoc=0.01):
        self.tocdohoc = tocdohoc

    def cap_nhat(self, thamso, grads):
        """ Cập nhật các tham số dựa trên gradient
        thamso: dict chứa các tham số cần cập nhật (ví dụ: {'W1': W1, 'b1': b1, ...})
        grads: dict chứa các gradient tương ứng với các tham số (ví dụ: {'W1': dW1, 'b1': db1, ...})
        """
        for key in thamso.keys():
            thamso[key] -= self.tocdohoc * grads[key]

class SGD:
    """  Stochastic Gradient Descent (SGD) - Độ dốc ngẫu nhiên
        Công thức cập nhật: θ = θ - lr * ∇θ
        lr: learning rate (tốc độ học)
        ∇θ: gradient của hàm mất mát theo tham số θ, cũng là trọng số cần cập nhật          
    """
    def __init__(self, tocdohoc=0.01):
        self.tocdohoc = tocdohoc

    def cap_nhat(self, thamso, grads):
        """ Cập nhật các tham số dựa trên gradient
        thamso: dict chứa các tham số cần cập nhật (ví dụ: {'W1': W1, 'b1': b1, ...})
        grads: dict chứa các gradient tương ứng với các tham số (ví dụ: {'W1': dW1, 'b1': db1, ...})
        """
        for key in thamso.keys():
            thamso[key] -= self.tocdohoc * grads[key]

class SGDMomentum:
    """ Stochastic Gradient Descent with Momentum (SGD with Momentum) - Độ dốc ngẫu nhiên với động lượng (quán tính)
        Công thức cập nhật: v = gamma * v + lr * ∇θ,  θ = θ - v
        gamma: hệ số động lượng (quán tính)
        lr: learning rate (tốc độ học)
        ∇θ: gradient của hàm mất mát theo tham số θ, cũng là trọng số cần cập nhật          
        v: vận tốc (velocity) của tham số θ, được cập nhật theo gradient và động lượng
    """
    def __init__(self, tocdohoc=0.01, lucquantinh=0.9):
        self.tocdohoc = tocdohoc
        self.lucquantinh = lucquantinh
        self.vantoc = {}  #lưu trữ vận tốc cho từng tham số

    def cap_nhat(self, thamso, grads):
        """ Cập nhật các tham số dựa trên gradient với động lượng
        thamso: dict chứa các tham số cần cập nhật (ví dụ: {'W1': W1, 'b1': b1, ...})
        grads: dict chứa các gradient tương ứng với các tham số (ví dụ: {'W1': dW1, 'b1': db1, ...})
        """
        if not self.vantoc:
            #khởi tạo vận tốc nếu chưa có
            for key, val in thamso.items():
                self.vantoc[key] = np.zeros_like(val) #khởi tạo vận tốc bằng ma trận số 0 cùng kích thước với tham số
        for key in thamso.keys():
            if key not in self.vantoc:
                self.vantoc[key] = np.zeros_like(thamso[key])  #khởi tạo vận tốc nếu chưa có
            self.vantoc[key] = self.lucquantinh * self.vantoc[key] + self.tocdohoc * grads[key]
            thamso[key] -= self.vantoc[key]
        