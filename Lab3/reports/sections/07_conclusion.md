## 8. So sánh & chọn mô hình

Tổng hợp cấu hình tốt nhất của từng thuật toán (Bảng 11, `table11_so_sanh_cuoi_cung.csv`; Hình 21):

| Thuật toán | Cấu hình | Số cụm | Nhiễu (%) | Silhouette | DBI | CH |
|---|---|---|---|---|---|---|
| **K-Means** | k=6, n_init=10 | 6 | 0 | **0.4284** | 0.8254 | **135.10** |
| Hierarchical | Ward, k=6 | 6 | 0 | 0.4201 | 0.8521 | 127.99 |
| K-Medoids | PAM, k=8 | 8 | 0 | 0.4222 | **0.7885** | 126.67 |
| DBSCAN | eps=0.5, ms=4 | 8 | 19.5 | 0.2815 ⚠️ | 0.8918 | 35.19 |

⚠️ Silhouette của DBSCAN chỉ tính trên điểm non-noise → không so trực tiếp.

**Đánh giá:**

- **K-Means k=6 là lựa chọn đề xuất**: silhouette và CH cao nhất, nhanh, dễ triển khai (có scaler + model lưu sẵn), hồ sơ 6 phân khúc đều có ý nghĩa kinh doanh và độ ổn định seed rất cao (ARI 0.9923).
- **Hierarchical (Ward, k=6)** gần như ngang K-Means (ARI 0.8914) — phù hợp khi cần dendrogram để trình bày cấu trúc dữ liệu.
- **K-Medoids (k=8)** có DBI tốt nhất và medoid là khách hàng thật (dễ diễn giải), bền với outlier hơn; đổi lại chậm hơn và silhouette tại k=6 thấp hơn K-Means.
- **DBSCAN** là công cụ khám phá: 8 cụm + 19.5% điểm nhiễu giúp phát hiện khách hàng "lạ"; nhưng nhạy tham số (quét 84 cấu hình) và không có sẵn cơ chế gán nhãn cho khách hàng mới → không chọn cho bài toán phân khúc chính.

## 9. Kết luận

- Hoàn thành cả hai bài tập: phân khúc khách hàng bằng 4 thuật toán (K-Means, Hierarchical, DBSCAN, K-Medoids) và phân đoạn ảnh bằng K-Means tự cài đúng 4 bước của đề.
- **Đề xuất:** dùng **K-Means k=6** để phân khúc khách hàng Mall Customers; 6 phân khúc được đặt tên theo tercile thu nhập/chi tiêu + nhóm tuổi, kèm gợi ý hành động marketing cho từng nhóm.
- **Hạn chế:**
  - Clustering chạy trên 3 đặc trưng; các hình scatter chỉ là phép chiếu 2D.
  - Dataset nhỏ (200 điểm) nên K-Medoids/DBSCAN vẫn chạy nhanh; với n lớn PAM sẽ chậm.
  - Silhouette của DBSCAN tính trên non-noise; `medoid_distance_sum` khác bản chất với inertia — đã ghi caveat tại từng bảng.
  - Ảnh phân đoạn: bản tự cài dùng khởi tạo ngẫu nhiên, k=10 chạm `max_iter` (nên tăng nếu dùng k lớn).
- **Hướng phát triển:** k-means++ init cho bản tự cài; thử GMM; phân tích RFM nếu có dữ liệu giao dịch; dùng HSV/LAB cho phân đoạn ảnh (đã để sẵn số `fig18`); wrap pipeline thành API gán nhãn khách hàng mới bằng scaler + model đã lưu.
