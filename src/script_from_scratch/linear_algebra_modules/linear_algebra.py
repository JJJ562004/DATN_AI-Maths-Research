import numpy as np
class Dai_so_tuyen_tinh:
    """
    Thư viện tự xây dựng cho các module toán học đại số tuyến tính được dùng trong AI
    """
    
    #Module 1: Phép toán ma trận và vector cơ bản
    @staticmethod
    def cong_ma_tran(A, B):
        """Phép cộng 2 ma trận hoặc vector cùng kích thước"""
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        if A.shape != B.shape:
            raise ValueError(f"Kích thước ma trận không khớp nhau: {A.shape} | {B.shape}")
        ketqua = np.zeros_like(A)
        if A.ndim == 1: #kiểm tra kích thước, nếu là 1 là vector
            for i in range(len(A)):
                ketqua[i] = A[i] + B[i]
        else:
            so_hang, so_cot = A.shape
            for i in range(so_hang):
                for j in range(so_cot):
                    ketqua[i, j] = A[i, j] + B[i, j]
        return ketqua
    
    @staticmethod
    def tru_ma_tran(A, B):
        """Phép trừ 2 ma trận hoặc vector cùng kích thước"""
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        if A.shape != B.shape:
                    raise ValueError(f"Kích thước ma trận không khớp nhau: {A.shape} | {B.shape}")
        ketqua = np.zeros_like(A)
        if A.ndim == 1:
            for i in range(len(A)):
                ketqua[i] = A[i] - B[i]
        else:
            so_hang, so_cot = A.shape
            for i in range(so_hang):
                for j in range(so_cot):
                    ketqua[i, j] = A[i, j] - B[i, j]
        return ketqua
    
    @staticmethod
    def nhan_ma_tran_voi_hang_so(A, dai_luong_vo_huong):
        """Phép nhân ma trận hoặc vector với một hằng số (một đại lượng vô hướng)"""
        A = np.asarray(A, dtype=float)
        ketqua = np.zeros_like(A)
        if A.ndim == 1:
            for i in range(len(A)):
                ketqua[i] = A[i] * dai_luong_vo_huong
        else:
            so_hang, so_cot = A.shape
            for i in range(so_hang):
                for j in range(so_cot):
                    ketqua[i, j] = A[i, j] * dai_luong_vo_huong
        return ketqua
    
    @staticmethod 
    def tich_vo_huong(u, v):
        """Tích vô hướng của 2 vector u, v:
        u^T * v = sum_{i=1}^n (u_i * v_i)
        Tích này ứng dụng trong phép tính của mạng lưới Neural Network W^T*x
        Return: trả về giá trị đo độ khớp nhau của 2 vector
        """
        u, v = np.asarray(u, dtype= float).flatten(), np.asarray(v, dtype=float).flatten()
        if len(u) != len(v):
            raise ValueError(f"Độ dài vector không khớp nhau: {len(u)} | {len(v)}")
        tong = 0.0
        for i in range(len(u)):
            tong += u[i] * v[i]
        return tong
    
    @staticmethod
    def chuyen_vi_ma_tran(A):
        """Ma trận chuyển vị A^T(đổi hàng thành cột)"""
        A = np.asarray(A, dtype=float)
        if A.ndim == 1:
            return A.copy()
        so_hang, so_cot = A.shape
        A_T = np.zeros((so_cot, so_hang))
        for i in range(so_hang):
            for j in range(so_cot):
                A_T[j, i] = A[i, j]
        return A_T
    @staticmethod
    def nhan_hai_ma_tran(A, B):
        """Phép nhân 2 ma trận, dùng trong lan truyên xuôi để tính chuỗi xích các phương trình phức tạp một cách nhanh chóng"""
        A, B = np.asarray(A, float), np.asarray(B, float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        m, n = A.shape
        n_b, k = B.shape
        if n != n_b:
            raise ValueError(f"Không thể nhân ma trận ({m}x{n}) với ({n_b}x{k}). Số cột của A phải bằng số hàng của B.")
        C = np.zeros((m, k)) 
        for i in range(m):
            for j in range(k):
                gia_tri = 0.0
                for l in range(n):
                    gia_tri += A[i, l] * B[l, j]
                C[i, j] = gia_tri
        return C
    @staticmethod
    def tim_dau_vet(A):
        """Vết (tổng giá trị của ma trận vuông), dùng để tính toán nhanh chóng đơn giản hóa Gradient và hàm mất mát"""
        A = np.asarray(A, float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Vết chỉ được định nghĩa trên ma trận vuông.")
        vet = 0.0
        for i in range(A.shape[0]):
            vet += A[i, i]
        return vet
    
    #Module2: Chuẩn, Khoảng cách và độ tương đồng
    @staticmethod
    def chuan_l1(v):
        """Chuẩn Manhattan (chuẩn l1): ||V||_1 = sum(|v_i|), dùng trong Chuẩn hóa L1 tạo mô hình thưa, bỏ các đặc trưng dư thừa
        """
        v = np.asarray(v, float).flatten()
        gia_tri = 0.0
        for x in v:
            gia_tri += abs(x)
        return gia_tri
    
    @staticmethod
    def chuan_l2(v):
        "Chuẩn Eculidean (chuẩn l2): ||V||_2 = sqrt(v^T * v) dùng trong chuẩn hóa L2, phân rã trọng số"
        return np.sqrt(Dai_so_tuyen_tinh.tich_vo_huong(v, v))
        
    @staticmethod
    def khoang_cach_manhattan(u, v):
        """Khoảng cách Manhattan: d(u,v) = ||u-v||_1"""
        return Dai_so_tuyen_tinh.chuan_l1(Dai_so_tuyen_tinh.tru_ma_tran(u, v))
    
    @staticmethod
    def do_tuong_dong_cosine(u, v):
        """
        Độ tương đồng Cosine: cos(w) = (u^T * v) / (||u||_2 * ||v||_2), dùng trong đo độ tương đồng ngữ nghĩa trong NLP, RAG, Search và Vector Embeddings.
        """
        chuan_u = Dai_so_tuyen_tinh.chuan_l2(u)
        chuan_v = Dai_so_tuyen_tinh.chuan_l2(v)
        if chuan_u == 0 or chuan_v == 0:
            raise ValueError("Không thể tính độ tương đồng Cosine với vector 0")
        return Dai_so_tuyen_tinh.tich_vo_huong(u, v) / (chuan_v*chuan_u)
    
    #Module3: Khử Guass, Hạng, Định thức và Ma trận nghịch đảo với tìm cơ sở không gian hạt nhân
    @staticmethod
    def khu_gauss(A, sai_so=1e-10):
        """Thuật toán khử Gauss biến đổi ma trận về dạng bậc thang rút gọn, dùng trong kiểm tra nghiệm mô hình, sàng lọc dữ liệu"""
        A = np.asanyarray(A, float).copy()
        so_hang, so_cot = A.shape
        ds_chot_cot = [] #chọn chốt, phần tử trụ
        r = 0 # hàng hiện tại
        for c in range(so_cot):
            if r >= so_hang:
                break
            
            #chọn phần tử trụ
            chot_hang = r + np.argmax(np.abs(A[r:, c]))
            if abs(A[chot_hang, c]) < sai_so: #sai số cho phép
                continue
            if chot_hang != r:
                A[[r, chot_hang]] = A[[chot_hang, r]]

            #đưa phần tử trụ về 1
            chot_gia_tri = A[r, c]
            A[r] = A[r] / chot_gia_tri
            A[r, abs(A[r]) < sai_so] = 0.0
            
            #triệt tiêu các phần tử ở cột c trên tất cả các hàng khác
            for i in range(so_hang):
                if i != r:
                    so_tac_dong = A[i, c] #số tác động lên các hàng khác với giá trị này
                    A[i] = A[i] - so_tac_dong*A[r]
                    A[i, abs(A[i]) < sai_so] = 0.0    
            ds_chot_cot.append(c)
            r += 1
        return A, ds_chot_cot
    @staticmethod
    def hang_ma_tran(A):
        """Hạng một ma trận, đánh giá và kiểm tra tính đa cộng tuyến (các biến thể hiện đặc trưng phụ thuộc nhau mạnh mẽ)"""
        _, ds_chot_cot = Dai_so_tuyen_tinh.khu_gauss(A)
        return len(ds_chot_cot)
    @staticmethod
    def dinh_thuc_ma_tran(A):
        """"Định thức ma trận bằng biến đổi  về dạng tam giác quả khử Gauss, kiểm tra tính khả nghịch và sự biến thiên khi thay đổi hình dạng"""
        A = np.asanyarray(A, float).copy()
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Định thức chỉ áp dụng cho ma trận vuông")
        n = A.shape[0]
        dinh_thuc = 1.0
        hoan_vi = 0 #có hoán vị hay không
        for i in range(n):
            chot = i + np.argmax(np.abs(A[i:, i]))#phần tử chốt
            if abs(A[chot, i]) < 1e-12:
                return 0.0
            if chot != i:
                A[[i, chot]] = A[[chot, i]]
                hoan_vi += 1
            dinh_thuc *= A[i, i]
            for j in range(i+1, n):
                so_tac_dong = A[j, i] / A[i, i]
                A[j, i:] -= so_tac_dong * A[i, i:]
        
        if hoan_vi % 2 == 1:
            dinh_thuc = -dinh_thuc
        return dinh_thuc
    
    @staticmethod
    def dao_ma_tran(A):
        """Ma trận nghịch đảo bằng thuật toán khử Gauss, tìm nghiệm chính xác trong phương trình hồi quy tuyến tính"""
        A = np.asarray(A, float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Chỉ ma trận vuông mới có ma trận nghịch đảo")
        n = A.shape[0]
        ma_tran_hop = np.hstack([A.copy(), np.eye(n)]) #ma trận hợp giữa A và ma trận đơn vị theo chiều ngang
        ma_tran_gauss, ds_chot_cot = Dai_so_tuyen_tinh.khu_gauss(ma_tran_hop)
        if len(ds_chot_cot) < n or any(p >= n for p in ds_chot_cot[:n]):
            raise ValueError("Ma trận kỳ dị với định thức A = 0 nên không tìm nghịch đảo được")
        return ma_tran_gauss[:, n:]
    @staticmethod
    def co_so_null_space(A):
        """Tìm cơ sở không gian hạt nhẫn hoặc không gian kernel: Ax = 0, dùng phân tích hướng dữ liệu nhiễu bị mô hình triệt tiêu về 0
        """
        A = np.asarray(A, float)
        cots = A.shape[1]
        ma_tran_gauss, ds_chot_cot = Dai_so_tuyen_tinh.khu_gauss(A)
        cots_trong = [c for c in range(cots) if c not in ds_chot_cot] #cột trống
        if not cots_trong:
            return np.empty((cots, 0))
        co_so_null_space = []
        for c_trong in cots_trong:
            vector = np.zeros(cots)
            vector[c_trong] = 1.0
            for r, chot_cot in enumerate(ds_chot_cot):
                vector[chot_cot] = -ma_tran_gauss[r, c_trong]
            co_so_null_space.append(vector)
        return np.column_stack(co_so_null_space)
    
    #Module4: Hồi quy tuyến tính và phép chiếu trực giao
    @staticmethod
    def giai_he_phuong_trinh_chuan(X, y):
        """Nghiệm hồi quy tuyến tính, phương trình chuẩn hoặc ma trận giả nghịch đảo Pseudo
            theta = (X^T * X)^-1 * X^T*y
        """
        X = np.asarray(X, float)
        y = np.asarray(y, float).reshape(-1, 1)
        
        X_T = Dai_so_tuyen_tinh.chuyen_vi_ma_tran(X)
        X_T_X = Dai_so_tuyen_tinh.nhan_hai_ma_tran(X_T, X)
        X_T_X_nguoc = Dai_so_tuyen_tinh.dao_ma_tran(X_T_X)
        X_T_y = Dai_so_tuyen_tinh.nhan_hai_ma_tran(X_T, y)
        theta = Dai_so_tuyen_tinh.nhan_hai_ma_tran(X_T_X_nguoc, X_T_y)
        return theta.flatten()

    @staticmethod
    def chieu_truc_truc_giao(x, B):
        """Phép chiếu trực giao vector x lên không gian con sinh bởi các cột ma trận B, dùng trong PCA
        pi_U(x) = B*(B^T*B)^-1 * B^T*x
        """
        x = np.asarray(x, float).reshape(-1, 1)
        B = np.asarray(B, float)
        B_T = Dai_so_tuyen_tinh.chuyen_vi_ma_tran(B)
        B_T_B = Dai_so_tuyen_tinh.nhan_hai_ma_tran(B_T, B)
        B_T_B_nguoc = Dai_so_tuyen_tinh.dao_ma_tran(B_T_B)
        B_T_x = Dai_so_tuyen_tinh.nhan_hai_ma_tran(B_T, x)
        toa_do_lambda = Dai_so_tuyen_tinh.nhan_hai_ma_tran(B_T_B_nguoc, B_T_x)
        phep_chieu_x = Dai_so_tuyen_tinh.nhan_hai_ma_tran(B, toa_do_lambda)
        return phep_chieu_x.flatten(), toa_do_lambda.flatten()
    
    @staticmethod
    def gram_schmidt(vectors):
        """Trực chuẩn hóa Gram-Schimdt biến đổi tập vector cơ sở thành hệ trực chuẩn, 2 vector vuông góc"""
        vectors = [np.asarray(v, float) for v in vectors]
        co_so_truc_giao = []
        for v in vectors:
            u = v.copy()
            for q in co_so_truc_giao:
                phep_chieu = q * Dai_so_tuyen_tinh.tich_vo_huong(v, q)
                u = Dai_so_tuyen_tinh.tru_ma_tran(u, phep_chieu)
            chuan_u = Dai_so_tuyen_tinh.chuan_l2(u)
            if chuan_u > 1e-10:
                q = u * 1.0 / chuan_u
                co_so_truc_giao.append(q)
        
        return np.column_stack(co_so_truc_giao)
    
    @staticmethod
    def lap_luy_thua(A, so_lan_lap=100):
        """
        Phương pháp lặp lũy thừa tìm trị riêng và vector riêng tương ứng: A*v = lambda*v
        Dùng trong thuật toán Pagerank cho websites của Google và tính toan vector riêng chính
        """
        A = np.asarray(A, float)
        n = A.shape[0]
        vector_rieng = np.random.rand(n)
        vector_rieng = vector_rieng / Dai_so_tuyen_tinh.chuan_l2(vector_rieng)
        
        for _ in range(so_lan_lap):
            v_tiep = Dai_so_tuyen_tinh.nhan_hai_ma_tran(A, vector_rieng.reshape(-1, 1)).flatten()
            chuan_v_tiep = Dai_so_tuyen_tinh.chuan_l2(v_tiep)
            vector_rieng = v_tiep / chuan_v_tiep
            
        Av = Dai_so_tuyen_tinh.nhan_hai_ma_tran(A, vector_rieng.reshape(-1,1)).flatten()
        gia_tri_rieng = Dai_so_tuyen_tinh.tich_vo_huong(vector_rieng, Av)
        return gia_tri_rieng, vector_rieng
    
    @staticmethod
    def svd_loai_bo(A, k):
        """Phân tích suy biến SVD dạng rút gọn với hạng ma trận k dùng trong nén ảnh, dữ liệu, thuật toán giảm chiều PCA và chỉnh LoRA(thích ứng hạng thấp)
        A_k = sum_{i=1}^k (sigma_i*u_i*v_i^T)
        """
        A = np.asarray(A, float)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        k = min(k, len(S))
        U_k = U[:, :k]
        S_k = np.diag(S[:k])
        Vt_k = Vt[:k, :]
        A_xapxi = Dai_so_tuyen_tinh.nhan_hai_ma_tran(Dai_so_tuyen_tinh.nhan_hai_ma_tran(U_k, S_k), Vt_k)
        return A_xapxi, U_k, S[:k], Vt_k
    
    @staticmethod
    def giam_chieu_pca_voi_svd(A, k):
       """Giảm chiều PCA bằng phân tích SVD, dùng trong nén dữ liệu, giảm chiều dữ liệu và loại bỏ nhiễu theo định lí Eckart Young
       """
       A = np.asarray(A, float)
       A_trung_binh = A - np.mean(A, axis=0)
       A_xapxi, U_k, S_k, Vt_k = Dai_so_tuyen_tinh.svd_loai_bo(A_trung_binh, k)
       vector_rieng_chon = Dai_so_tuyen_tinh.chuyen_vi_ma_tran(Vt_k)
       A_giam_chieu = Dai_so_tuyen_tinh.nhan_hai_ma_tran(A_trung_binh, vector_rieng_chon)
       return A_giam_chieu, vector_rieng_chon