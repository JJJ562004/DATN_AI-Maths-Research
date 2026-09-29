import numpy as np

class LinearAlgebra:
    """
    Thư viện Đại số Tuyến tính dành cho Học máy & AI (Mã nguồn tự viết - From Scratch)
    Tác giả: Nguyễn Ngọc Tuấn (Đề tài: Nghiên cứu các mô hình toán học ứng dụng trong AI)
    Dựa trên cuốn sách: Mathematics for Machine Learning & Đề cương Đồ án Tốt nghiệp
    
    Bao gồm các module:
    - Module 1: Phép toán Ma trận & Vector cơ bản (Cộng, trừ, nhân scalar, dot product, transpose, matrix multiply, trace)
    - Module 2: Chuẩn, Khoảng cách & Độ tương đồng (L1 Norm, L2 Norm, Euclidean, Manhattan, Cosine Similarity)
    - Module 3: Khử Gauss, RREF, Hạng, Định thức & Nghịch đảo (Gaussian Elimination, Rank, Det, Inverse, Null Space)
    - Module 4: Hồi quy tuyến tính & Phép chiếu trực giao (Normal Equation, Orthogonal Projection, Gram-Schmidt, Power Iteration, Truncated SVD)
    """

    # =========================================================================
    # MODULE 1: PHÉP TOÁN MA TRẬN VÀ VECTOR CƠ BẢN
    # =========================================================================

    @staticmethod
    def add(A, B):
        """Phép cộng hai ma trận/vector cùng kích thước: C = A + B."""
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        if A.shape != B.shape:
            raise ValueError(f"Kích thước ma trận không khớp: {A.shape} vs {B.shape}")
        
        result = np.zeros_like(A)
        if A.ndim == 1:
            for i in range(len(A)):
                result[i] = A[i] + B[i]
        else:
            rows, cols = A.shape
            for i in range(rows):
                for j in range(cols):
                    result[i, j] = A[i, j] + B[i, j]
        return result

    @staticmethod
    def subtract(A, B):
        """Phép trừ hai ma trận/vector cùng kích thước: C = A - B."""
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        if A.shape != B.shape:
            raise ValueError(f"Kích thước ma trận không khớp: {A.shape} vs {B.shape}")
        return LinearAlgebra.add(A, -1.0 * B)

    @staticmethod
    def scalar_multiply(A, scalar):
        """Phép nhân ma trận/vector với một hằng số (Scalar Multiplication): C = c * A."""
        A = np.asarray(A, dtype=float)
        result = np.zeros_like(A)
        if A.ndim == 1:
            for i in range(len(A)):
                result[i] = A[i] * scalar
        else:
            rows, cols = A.shape
            for i in range(rows):
                for j in range(cols):
                    result[i, j] = A[i, j] * scalar
        return result

    @staticmethod
    def dot_product(u, v):
        """
        Tích vô hướng của hai vector (Dot Product / Inner Product):
        u^T * v = sum_{i=1}^n (u_i * v_i)
        Ứng dụng: Phép tính nơ-ron w^T * x và cơ chế Self-Attention Q * K^T.
        """
        u, v = np.asarray(u, dtype=float).flatten(), np.asarray(v, dtype=float).flatten()
        if len(u) != len(v):
            raise ValueError(f"Độ dài vector không đồng nhất: {len(u)} vs {len(v)}")
        total = 0.0
        for i in range(len(u)):
            total += u[i] * v[i]
        return total

    @staticmethod
    def transpose(A):
        """Ma trận chuyển vị (Transpose): A^T (Đổi hàng thành cột)."""
        A = np.asarray(A, dtype=float)
        if A.ndim == 1:
            return A.copy()
        rows, cols = A.shape
        A_T = np.zeros((cols, rows))
        for i in range(rows):
            for j in range(cols):
                A_T[j, i] = A[i, j]
        return A_T

    @staticmethod
    def matrix_multiply(A, B):
        """
        Phép nhân hai ma trận A (m x n) và B (n x k) -> C (m x k).
        C_{i,j} = sum_{l=1}^n (A_{i,l} * B_{l,j})
        Ứng dụng: Lượt lan truyền xuôi (Forward Pass) & tính toán theo lô (Batch Processing).
        """
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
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
                val = 0.0
                for l in range(n):
                    val += A[i, l] * B[l, j]
                C[i, j] = val
        return C

    @staticmethod
    def trace(A):
        """Vết của ma trận vuông (Trace): tr(A) = sum_{i=1}^n A_{i,i} = sum(lambda_i)."""
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Vết chỉ được định nghĩa trên ma trận vuông.")
        tr = 0.0
        for i in range(A.shape[0]):
            tr += A[i, i]
        return tr

    # =========================================================================
    # MODULE 2: CHUẨN, KHOẢNG CÁCH VÀ ĐỘ TƯƠNG ĐỒNG
    # =========================================================================

    @staticmethod
    def norm_l1(v):
        """
        Chuẩn Manhattan (L1 Norm): ||v||_1 = sum(|v_i|)
        Ứng dụng: Chuẩn hóa L1 Regularization (Lasso) tạo mô hình thưa.
        """
        v = np.asarray(v, dtype=float).flatten()
        val = 0.0
        for x in v:
            val += abs(x)
        return val

    @staticmethod
    def norm_l2(v):
        """
        Chuẩn Euclidean (L2 Norm): ||v||_2 = sqrt(v^T * v)
        Ứng dụng: Chuẩn hóa L2 Regularization (Ridge / Weight Decay).
        """
        return np.sqrt(LinearAlgebra.dot_product(v, v))

    @staticmethod
    def manhattan_distance(u, v):
        """Khoảng cách Manhattan d(u, v) = ||u - v||_1."""
        diff = LinearAlgebra.subtract(u, v)
        return LinearAlgebra.norm_l1(diff)

    @staticmethod
    def euclidean_distance(u, v):
        """
        Khoảng cách Euclidean d(u, v) = ||u - v||_2 = sqrt(sum((u_i - v_i)^2))
        Ứng dụng: Thuật toán k-NN và phân cụm k-Means.
        """
        diff = LinearAlgebra.subtract(u, v)
        return LinearAlgebra.norm_l2(diff)

    @staticmethod
    def cosine_similarity(u, v):
        """
        Độ tương đồng Cosine: cos(w) = (u^T * v) / (||u||_2 * ||v||_2)
        Ứng dụng: Đo tương đồng ngữ nghĩa trong NLP, RAG, Search và Vector Embeddings.
        """
        u_norm = LinearAlgebra.norm_l2(u)
        v_norm = LinearAlgebra.norm_l2(v)
        if u_norm == 0 or v_norm == 0:
            raise ValueError("Không thể tính Cosine Similarity với vector không (zero vector).")
        return LinearAlgebra.dot_product(u, v) / (u_norm * v_norm)

    # =========================================================================
    # MODULE 3: KHỬ GAUSS, RREF, HẠNG, ĐỊNH THỨC & MA TRẬN NGHỊCH ĐẢO
    # =========================================================================

    @staticmethod
    def rref(A, tol=1e-10):
        """
        Thuật toán Khử Gauss biến đổi ma trận A về Dạng Bậc thang Rút gọn (RREF).
        Trả về:
            - R: Ma trận dạng RREF
            - pivot_cols: Danh sách chỉ số các cột chứa phần tử trụ (Pivots)
        """
        A = np.asarray(A, dtype=float).copy()
        rows, cols = A.shape
        pivot_cols = []
        r = 0

        for c in range(cols):
            if r >= rows:
                break

            # Chọn phần tử trụ (Pivot) có giá trị tuyệt đối lớn nhất
            pivot_row = r + np.argmax(np.abs(A[r:, c]))
            if abs(A[pivot_row, c]) < tol:
                continue

            # Hoán đổi hàng r và pivot_row
            if pivot_row != r:
                A[[r, pivot_row]] = A[[pivot_row, r]]

            # Biến đổi phần tử trụ về 1
            pivot_val = A[r, c]
            A[r] = A[r] / pivot_val
            A[r, abs(A[r]) < tol] = 0.0

            # Triệt tiêu các phần tử ở cột c trên tất cả các hàng khác
            for i in range(rows):
                if i != r:
                    factor = A[i, c]
                    A[i] = A[i] - factor * A[r]
                    A[i, abs(A[i]) < tol] = 0.0

            pivot_cols.append(c)
            r += 1

        return A, pivot_cols

    @staticmethod
    def rank(A):
        """
        Hạng của ma trận (Rank) rk(A): Số lượng cột độc lập tuyến tính tối đa (số Pivot).
        Ứng dụng: Đánh giá tính thiếu hạng (Rank-deficient) và kiểm tra đa cộng tuyến.
        """
        _, pivot_cols = LinearAlgebra.rref(A)
        return len(pivot_cols)

    @staticmethod
    def determinant(A):
        """
        Tính Định thức det(A) bằng phương pháp biến đổi về dạng tam giác qua Khử Gauss.
        Ứng dụng: Kiểm tra tính khả nghịch det(A) != 0 và sự suy biến số học.
        """
        A = np.asarray(A, dtype=float).copy()
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Định thức chỉ áp dụng cho ma trận vuông.")
        
        n = A.shape[0]
        det = 1.0
        swaps = 0

        for i in range(n):
            pivot = i + np.argmax(np.abs(A[i:, i]))
            if abs(A[pivot, i]) < 1e-12:
                return 0.0

            if pivot != i:
                A[[i, pivot]] = A[[pivot, i]]
                swaps += 1

            det *= A[i, i]

            for j in range(i + 1, n):
                factor = A[j, i] / A[i, i]
                A[j, i:] -= factor * A[i, i:]

        if swaps % 2 == 1:
            det = -det

        return det

    @staticmethod
    def matrix_inverse(A):
        """
        Tính Ma trận Nghịch đảo A^-1 bằng phương pháp khử Gauss-Jordan trên [A | I].
        Ứng dụng: Tìm nghiệm chính xác trong phương trình chuẩn Hồi quy tuyến tính.
        """
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Chỉ ma trận vuông mới có ma trận nghịch đảo.")
        
        n = A.shape[0]
        augmented = np.hstack([A.copy(), np.eye(n)])
        rref_aug, pivot_cols = LinearAlgebra.rref(augmented)

        if len(pivot_cols) < n or any(p >= n for p in pivot_cols[:n]):
            raise ValueError("Ma trận kỳ dị (Singular Matrix), det(A) = 0 nên không thể tìm nghịch đảo.")

        return rref_aug[:, n:]

    @staticmethod
    def null_space_basis(A):
        """
        Tìm Cơ sở của Không gian Hạt nhân (Null Space / Kernel): Ax = 0.
        Ứng dụng: Phân tích hướng dữ liệu nhiễu bị mô hình triệt tiêu hoàn toàn về 0.
        """
        A = np.asarray(A, dtype=float)
        rows, cols = A.shape
        R, pivot_cols = LinearAlgebra.rref(A)
        free_cols = [c for c in range(cols) if c not in pivot_cols]

        if not free_cols:
            return np.empty((cols, 0))

        null_basis = []
        for free_c in free_cols:
            vec = np.zeros(cols)
            vec[free_c] = 1.0
            for r, p_col in enumerate(pivot_cols):
                vec[p_col] = -R[r, free_c]
            null_basis.append(vec)

        return np.column_stack(null_basis)

    # =========================================================================
    # MODULE 4: HỒI QUY TUYẾN TÍNH & PHÉP CHIẾU TRỰC GIAO
    # =========================================================================

    @staticmethod
    def solve_normal_equation(X, y):
        """
        Nghiệm dạng đóng Hồi quy tuyến tính (Normal Equations / Pseudo-inverse):
        theta = (X^T * X)^-1 * X^T * y
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)

        X_T = LinearAlgebra.transpose(X)
        X_T_X = LinearAlgebra.matrix_multiply(X_T, X)
        X_T_X_inv = LinearAlgebra.matrix_inverse(X_T_X)
        X_T_y = LinearAlgebra.matrix_multiply(X_T, y)
        theta = LinearAlgebra.matrix_multiply(X_T_X_inv, X_T_y)
        return theta.flatten()

    @staticmethod
    def orthogonal_projection(x, B):
        """
        Phép chiếu trực giao vector x lên không gian con sinh bởi các cột của ma trận B:
        pi_U(x) = B * (B^T * B)^-1 * B^T * x
        Ứng dụng: Nền tảng hình học của PCA và Hồi quy tối thiểu bình phương.
        """
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        B = np.asarray(B, dtype=float)

        B_T = LinearAlgebra.transpose(B)
        B_T_B = LinearAlgebra.matrix_multiply(B_T, B)
        B_T_B_inv = LinearAlgebra.matrix_inverse(B_T_B)

        B_T_x = LinearAlgebra.matrix_multiply(B_T, x)
        lambda_coords = LinearAlgebra.matrix_multiply(B_T_B_inv, B_T_x)
        proj_x = LinearAlgebra.matrix_multiply(B, lambda_coords)

        return proj_x.flatten(), lambda_coords.flatten()

    @staticmethod
    def gram_schmidt(vectors):
        """
        Trực chuẩn hóa Gram-Schmidt biến đổi tập vector cơ sở thành Hệ trực chuẩn (ONB).
        """
        vectors = [np.asarray(v, dtype=float) for v in vectors]
        ortho_basis = []

        for v in vectors:
            u = v.copy()
            for q in ortho_basis:
                proj = LinearAlgebra.scalar_multiply(q, LinearAlgebra.dot_product(v, q))
                u = LinearAlgebra.subtract(u, proj)
            norm_u = LinearAlgebra.norm_l2(u)
            if norm_u > 1e-10:
                q = LinearAlgebra.scalar_multiply(u, 1.0 / norm_u)
                ortho_basis.append(q)

        return np.column_stack(ortho_basis)

    @staticmethod
    def power_iteration(A, num_simulations=100):
        """
        Phương pháp lặp lũy thừa tìm Trị riêng dominant và Vector riêng tương ứng: A*v = lambda*v.
        Ứng dụng: Thuật toán PageRank và tính toán vector riêng chính.
        """
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        v = np.random.rand(n)
        v = v / LinearAlgebra.norm_l2(v)

        for _ in range(num_simulations):
            v_next = LinearAlgebra.matrix_multiply(A, v.reshape(-1, 1)).flatten()
            v_next_norm = LinearAlgebra.norm_l2(v_next)
            v = v_next / v_next_norm

        Av = LinearAlgebra.matrix_multiply(A, v.reshape(-1, 1)).flatten()
        eigenvalue = LinearAlgebra.dot_product(v, Av)
        return eigenvalue, v

    @staticmethod
    def svd_truncated(A, k):
        """
        Phân tích suy biến SVD dạng rút gọn hạng k (Truncated SVD):
        A_k = sum_{i=1}^k (sigma_i * u_i * v_i^T)
        Ứng dụng: Nén ảnh, nén dữ liệu, giảm chiều PCA và tinh chỉnh LoRA.
        """
        A = np.asarray(A, dtype=float)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        k = min(k, len(S))
        U_k = U[:, :k]
        S_k = np.diag(S[:k])
        Vt_k = Vt[:k, :]
        A_approx = LinearAlgebra.matrix_multiply(LinearAlgebra.matrix_multiply(U_k, S_k), Vt_k)
        return A_approx, U_k, S[:k], Vt_k
