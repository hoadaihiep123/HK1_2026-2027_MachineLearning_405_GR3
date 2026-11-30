## 5. Hierarchical & DBSCAN

### 5.1 Hierarchical clustering

So sánh 3 linkage × k = 2..10 (Bảng 7, `table07_so_sanh_phan_cap.csv`): cấu hình tốt nhất là **Ward, k=6** với silhouette 0.4201, DBI 0.8521, CH 127.99 — sát ngay dưới K-Means (0.4284).

- Dendrogram Ward (Hình 12, cắt 30 lần gộp cuối vì 200 điểm) cho thấy 3 cụm lớn tách sớm, các nhánh nhỏ tách dần ở mức khoảng cách thấp; đường cắt đỏ ứng với k=6.
- Ward > complete ≈ average trên dữ liệu này vì các cụm có dạng "khối" tương đối đồng nhất về phương sai.
- **ARI với K-Means = 0.8914** → hai thuật toán gần như đồng thuận về cấu trúc phân nhóm (khác biệt chủ yếu ở vùng ranh giới).

Hình 13: cụm của Ward k=6 trên hình chiếu thu nhập–chi tiêu; ranh giới tương đồng với K-Means (Hình 10).

### 5.2 DBSCAN

- Chọn `eps` từ k-distance plot (Hình 14, `min_samples=6` theo heuristic 2×số đặc trưng): 50% điểm có khoảng cách tới láng giềng thứ 6 ≤ 0.52, 95% điểm ≤ 1.07 → "gối" nằm quanh 0.5–0.8, thử eps 0.30–1.30.
- Lưới tham số: eps ∈ {0.30 … 1.30, bước 0.05} × min_samples ∈ {4, 6, 8, 10} = **84 cấu hình** (Bảng 8, `table08_luoi_dbscan.csv`).
- **Cấu hình chọn:** eps=0.5, min_samples=4 → **8 cụm, 19.5% nhiễu**, silhouette (chỉ tính điểm non-noise) = 0.2815, CH = 35.19.
- Ưu tiên dải nhiễu 5–20% thay vì ép 0%: nhiễu chính là giá trị của DBSCAN — phát hiện khách hàng "lạ" không thuộc nhóm nào.
- **Caveat bắt buộc khi so với K-Means:** silhouette của DBSCAN tính trên 161 điểm non-noise (không gồm 39 điểm nhiễu) nên **không so sánh trực tiếp** với silhouette tính trên đủ 200 điểm của K-Means.
- ARI (chỉ trên điểm non-noise) với K-Means = **0.6046** → DBSCAN chia nhỏ hơn (8 cụm) và tách thêm các cụm nhỏ ở vùng rìa.

**Hình/bảng:** `fig12_dendrogram.png`, `fig13_cum_phan_cap.png`, `fig14_k_distance.png`, `fig15_cum_dbscan.png`, `table07_so_sanh_phan_cap.csv`, `table08_luoi_dbscan.csv`.
