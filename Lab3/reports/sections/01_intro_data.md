## 1. Giới thiệu

Báo cáo trình bày kết quả Lab 3 môn Machine Learning với hai bài tập:

1. **Phân khúc khách hàng** trên bộ dữ liệu Mall Customers (200 khách hàng × 5 cột) bằng bốn thuật toán clustering: **K-Means, Hierarchical, DBSCAN và K-Medoids**, đánh giá bằng silhouette cùng các metric bổ trợ (Davies–Bouldin, Calinski–Harabasz, ARI).
2. **Phân đoạn ảnh** bằng **K-Means tự cài** đúng bốn bước của đề bài (khởi tạo → gán → cập nhật → lặp đến hội tụ), so sánh với `sklearn.cluster.KMeans`.

Toàn bộ số liệu trong báo cáo được sinh tự động từ các file `outputs/tables/*.csv`; mỗi lần chạy mô hình đều được ghi vào nhật ký `outputs/logs/runs.jsonl` (một dòng JSON cho một lần chạy, seed 42) để đảm bảo tái lập.

## 2. Dữ liệu & EDA

**Nguồn dữ liệu:** Mall Customer Segmentation Data (Kaggle) — 200 dòng × 5 cột: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`. Sau chuẩn hóa tên cột: `customer_id`, `gender`, `age`, `annual_income`, `spending_score`.

**Bảng 1** (`table01_tong_quan_du_lieu.csv`) — tổng quan:

| Thông tin | Giá trị |
|---|---|
| Kích thước | 200 × 5 |
| Giá trị thiếu | 0 |
| Dòng trùng | 0 |
| Nữ / Nam | 112 (56%) / 88 (44%) |
| Tuổi | 18 – 70 |
| Thu nhập năm | 15 – 137 k$ |
| Điểm chi tiêu | 1 – 99 |

**Nhận xét EDA** (Hình 1–6):

- Dữ liệu sạch: không thiếu, không trùng (Bảng 1) → không cần impute.
- **Tuổi** phân bố trải rộng, tập trung 25–40 (Hình 1); **thu nhập** lệch phải nhẹ, phần lớn 40–90 k$; **điểm chi tiêu** phân bố khá đều, hơi dày quanh 35–60.
- Outlier rất ít: chỉ 2 điểm thu nhập ngoài ngưỡng 1.5×IQR, không điểm nào vượt z-score 3 (**Bảng 2**, `table02_outlier.csv`) → **giữ nguyên** toàn bộ, chỉ chạy sensitivity với RobustScaler.
- Hình chiếu thu nhập–chi tiêu (Hình 4) cho thấy dữ liệu tiềm năng phân nhóm: góc "thu nhập cao – chi tiêu cao", "thu nhập cao – chi tiêu thấp"… nhưng ranh giới không tuyến tính → cần thuật toán clustering.
- Tương quan giữa ba đặc trưng yếu (|r| ≤ 0.25, Hình 6) → ba chiều thông tin khá độc lập, không cần giảm chiều trước khi clustering.

**Hình kèm theo:** `fig01_phan_bo_dac_trung.png`, `fig02_boxplot.png`, `fig03_so_luong_gioi_tinh.png`, `fig04_thu_nhap_vs_chi_tieu.png`, `fig05_bieu_do_cap.png`, `fig06_ma_tran_tuong_quan.png`.
