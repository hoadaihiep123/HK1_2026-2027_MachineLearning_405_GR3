## 4. K-Means

### 4.1 Chọn k

Chạy k = 2..10 với `n_init=10, random_state=42` (Bảng 5, `table05_chon_k_kmeans.csv`; Hình 8–9):

| k | Inertia | Silhouette | DBI | CH | Cụm nhỏ nhất (%) |
|---|---|---|---|---|---|
| 4 | 205.23 | 0.4040 | 0.9308 | 125.68 | 19.0 |
| 5 | 168.25 | 0.4166 | 0.8746 | 125.10 | 10.0 |
| **6** | **133.87** | **0.4284** | **0.8254** | **135.10** | 10.5 |
| 7 | 117.01 | 0.4172 | 0.7935 | 132.77 | 10.0 |
| 9 | 93.09 | 0.4177 | 0.8198 | 130.00 | 4.5 ❌ |

- **Quy tắc chọn k:** lọc bỏ k có cụm < 5% dữ liệu (k=9, k=10 bị loại), lấy top-3 silhouette rồi ưu tiên k tốt nhất: k=6 (0.4284) > k=7 (0.4172) > k=5 (0.4166).
- Ba metric **cùng chỉ k=6**: silhouette cao nhất, DBI thấp nhất (0.8254), CH cao nhất (135.10). Elbow (Hình 8) cũng "gập" rõ quanh k=5–6, sau đó inertia giảm chậm.
- Không mặc định k=5 nổi tiếng của dataset này — k=5 chỉ đứng thứ ba và thua ở cả 3 metric.

### 4.2 Hồ sơ phân khúc (Bảng 6, `table06_ho_so_cum.csv`)

| Cụm | n (%) | Tuổi | Thu nhập (k$) | Chi tiêu | Tên phân khúc |
|---|---|---|---|---|---|
| 0 | 45 (22.5%) | 56.3 | 54.3 | 49.1 | thu nhập trung bình / chi tiêu trung bình / lớn tuổi |
| 1 | 39 (19.5%) | 26.8 | 57.1 | 48.1 | thu nhập trung bình / chi tiêu trung bình / trẻ |
| 2 | 33 (16.5%) | 41.9 | 88.9 | 17.0 | thu nhập cao / chi tiêu thấp / trung niên |
| 3 | 39 (19.5%) | 32.7 | 86.5 | 82.1 | thu nhập cao / chi tiêu cao / trẻ |
| 4 | 23 (11.5%) | 25.0 | 25.3 | 77.6 | thu nhập thấp / chi tiêu cao / trẻ |
| 5 | 21 (10.5%) | 45.5 | 26.3 | 19.4 | thu nhập thấp / chi tiêu thấp / trung niên |

Tên phân khúc sinh tự động bằng tercile của trung bình thu nhập/chi tiêu **giữa các cụm** + ngưỡng tuổi (trẻ < 35, trung niên 35–50, lớn tuổi ≥ 50). Ý nghĩa kinh doanh:

- **Cụm 3 — "khách VIP trẻ"** (thu nhập cao, chi tiêu cao): nhóm mục tiêu cho chương trình loyalty cao cấp.
- **Cụm 2 — "tiềm năng tiết kiệm"** (thu nhập cao, chi tiêu thấp): cần tiếp cận đúng cách — gợi ý sản phẩm phù hợp thay vì giảm giá.
- **Cụm 4 — "trẻ chi tiêu mạnh"** (thu nhập thấp, chi tiêu cao): nhạy cảm với giá, phù hợp khuyến mãi/dư trả góp.
- **Cụm 0 và 1 — "tầng trung"** hai độ tuổi: duy trì bằng dịch vụ ổn định; cụm 0 lớn tuổi có thể quan tâm gói sức khỏe/gia đình.
- **Cụm 5 — "thu nhập và chi tiêu thấp"**: kênh giá rẻ, ưu tiên giữ chi phí phục vụ thấp.

### 4.3 Trực quan & ổn định

- Hình 10: các cụm trên hình chiếu thu nhập–chi tiêu kèm centroid (lưu ý: clustering chạy 3 chiều, hình chỉ là phép chiếu 2D).
- Hình 11: heatmap z-score cho thấy cụm nào trội/thấp hơn trung bình chung ở đặc trưng nào.
- **Ổn định seed:** chạy lại 10 seed khác nhau, ARI trung bình = **0.9923** (min 0.9876) → kết quả K-Means rất ổn định với `n_init=10`.

**Bàn giao:** model `kmeans_k6.joblib`, nhãn `nhan_kmeans.csv` (dùng chung cho phần ARI của TV4/TV7).
