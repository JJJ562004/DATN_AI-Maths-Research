import numpy as np
import scipy.linalg
from linear_algebra import Dai_so_tuyen_tinh #[cite: 1]

# ================= DỮ LIỆU MẪU DÙNG CHUNG =================
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]], dtype=float) # Đảm bảo khả nghịch
B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]], dtype=float)
v = np.array([1, -2, 3], dtype=float)
u = np.array([4, 5, 6], dtype=float)
scalar = 2.5

# Ma trận chữ nhật
C = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
D = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)


# ================= MODULE 1 =================
def test_cong_ma_tran():
    expected = A + B
    result = Dai_so_tuyen_tinh.cong_ma_tran(A, B) #[cite: 1]
    np.testing.assert_allclose(result, expected)

def test_tru_ma_tran():
    expected = A - B
    result = Dai_so_tuyen_tinh.tru_ma_tran(A, B) #[cite: 1]
    np.testing.assert_allclose(result, expected)

def test_nhan_ma_tran_voi_hang_so():
    expected = A * scalar
    result = Dai_so_tuyen_tinh.nhan_ma_tran_voi_hang_so(A, scalar) #[cite: 1]
    np.testing.assert_allclose(result, expected)

def test_tich_vo_huong():
    expected = np.dot(u, v)
    result = Dai_so_tuyen_tinh.tich_vo_huong(u, v) #[cite: 1]
    assert np.isclose(result, expected)

def test_chuyen_vi_ma_tran():
    expected = C.T
    result = Dai_so_tuyen_tinh.chuyen_vi_ma_tran(C) #[cite: 1]
    np.testing.assert_allclose(result, expected)

def test_nhan_hai_ma_tran():
    expected = np.dot(C, D)
    result = Dai_so_tuyen_tinh.nhan_hai_ma_tran(C, D) #[cite: 1]
    np.testing.assert_allclose(result, expected)

def test_tim_dau_vet():
    expected = np.trace(A)
    result = Dai_so_tuyen_tinh.tim_dau_vet(A) #[cite: 1]
    assert np.isclose(result, expected)


# ================= MODULE 2 =================
def test_chuan_l1():
    expected = np.linalg.norm(v, 1)
    result = Dai_so_tuyen_tinh.chuan_l1(v) #[cite: 1]
    assert np.isclose(result, expected)

def test_chuan_l2():
    expected = np.linalg.norm(v, 2)
    result = Dai_so_tuyen_tinh.chuan_l2(v) #[cite: 1]
    assert np.isclose(result, expected)

def test_khoang_cach_manhattan():
    expected = np.sum(np.abs(u - v))
    result = Dai_so_tuyen_tinh.khoang_cach_manhattan(u, v) #[cite: 1]
    assert np.isclose(result, expected)

def test_do_tuong_dong_cosine():
    expected = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    result = Dai_so_tuyen_tinh.do_tuong_dong_cosine(u, v) #[cite: 1]
    assert np.isclose(result, expected)


# ================= MODULE 3 =================
def test_hang_ma_tran():
    expected = np.linalg.matrix_rank(A)
    result = Dai_so_tuyen_tinh.hang_ma_tran(A) #[cite: 1]
    assert result == expected

def test_dinh_thuc_ma_tran():
    expected = np.linalg.det(A)
    result = Dai_so_tuyen_tinh.dinh_thuc_ma_tran(A) #[cite: 1]
    assert np.isclose(result, expected, atol=1e-7)

def test_dao_ma_tran():
    expected = np.linalg.inv(A)
    result = Dai_so_tuyen_tinh.dao_ma_tran(A) #[cite: 1]
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_co_so_null_space():
    # Tạo ma trận có null space không tầm thường
    M = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]], dtype=float)
    result = Dai_so_tuyen_tinh.co_so_null_space(M) #[cite: 1]
    kiem_tra = np.dot(M, result)
    np.testing.assert_allclose(kiem_tra, np.zeros_like(kiem_tra), atol=1e-10)


# ================= MODULE 4 =================
def test_giai_he_phuong_trinh_chuan():
    X = C
    y = np.array([1, 2, 3], dtype=float)
    expected, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    result = Dai_so_tuyen_tinh.giai_he_phuong_trinh_chuan(X, y) #[cite: 1]
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_chieu_truc_truc_giao():
    x_vec = np.array([1, 2, 3], dtype=float)
    B_mat = C
    B_pseudo_inv = np.linalg.pinv(B_mat)
    expected_lambda = np.dot(B_pseudo_inv, x_vec)
    expected_proj = np.dot(B_mat, expected_lambda)
    
    result_proj, result_lambda = Dai_so_tuyen_tinh.chieu_truc_truc_giao(x_vec, B_mat) #[cite: 1]
    np.testing.assert_allclose(result_proj, expected_proj, atol=1e-10)
    np.testing.assert_allclose(result_lambda, expected_lambda, atol=1e-10)

def test_gram_schmidt():
    vectors = [np.array([1, 1, 0]), np.array([1, 0, 1]), np.array([0, 1, 1])]
    Q = Dai_so_tuyen_tinh.gram_schmidt(vectors) #[cite: 1]
    identity = np.dot(Q.T, Q)
    np.testing.assert_allclose(identity, np.eye(3), atol=1e-10)

def test_lap_luy_thua():
    # Tạo ma trận đối xứng dương
    M = np.dot(A.T, A)
    
    # 1. Trị riêng & Vector riêng từ NumPy
    eigenvalues, eigenvectors = np.linalg.eig(M)
    idx_max = np.argmax(eigenvalues)
    expected_max_eigenval = eigenvalues[idx_max]
    expected_eigenvec = eigenvectors[:, idx_max]
    
    # Chuẩn hóa dấu vector riêng của NumPy (sao cho phần tử đầu tiên > 0)
    if expected_eigenvec[0] < 0:
        expected_eigenvec = -expected_eigenvec

    # 2. Trị riêng & Vector riêng từ lớp tự viết
    result_eigenval, result_eigenvec = Dai_so_tuyen_tinh.lap_luy_thua(M)
    
    # Chuẩn hóa dấu vector riêng thu được (sao cho phần tử đầu tiên > 0)
    if result_eigenvec[0] < 0:
        result_eigenvec = -result_eigenvec
        
    # 3. So sánh kết quả
    # Kiểm tra trị riêng
    assert np.isclose(result_eigenval, expected_max_eigenval, atol=1e-2)
    # Kiểm tra vector riêng (sau khi đã triệt tiêu độ lệch chiều dấu)
    np.testing.assert_allclose(result_eigenvec, expected_eigenvec, atol=1e-2)

def test_svd_loai_bo():
    k = 2
    A_xapxi, _, _, _ = Dai_so_tuyen_tinh.svd_loai_bo(A, k) #[cite: 1]
    
    U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)
    expected_A_xapxi = np.dot(U_np[:, :k] * S_np[:k], Vt_np[:k, :])
    
    np.testing.assert_allclose(A_xapxi, expected_A_xapxi, atol=1e-10)


# ================= TRÌNH CHẠY TEST (TEST RUNNER) =================
if __name__ == '__main__':
    import sys
    
    # Tìm tất cả các hàm trong file bắt đầu bằng chữ 'test_'
    test_funcs = [func for name, func in globals().items() if callable(func) and name.startswith("test_")]
    passed = 0
    
    print("Đang chạy các bài kiểm tra...\n" + "-"*40)
    
    for func in test_funcs:
        try:
            func()
            passed += 1
            print(f"✅ {func.__name__}")
        except Exception as e:
            print(f"❌ {func.__name__} THẤT BẠI: {e}")
            
    print("-" * 40)
    print(f"Kết quả: {passed}/{len(test_funcs)} test đã pass.")
    
    if passed != len(test_funcs):
        sys.exit(1)
    else:
        print("Tuyệt vời! Tất cả các hàm đều hoạt động chính xác so với thư viện chuẩn.")