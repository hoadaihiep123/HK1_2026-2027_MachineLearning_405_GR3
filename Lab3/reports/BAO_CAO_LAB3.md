# BÁO CÁO LAB 3

## Phân khúc khách hàng & Phân đoạn ảnh bằng K-Means

| | |
|---|---|
| **Môn** | Machine Learning — Lab 3 (Clustering) |
| **Nhóm** | 7 thành viên (TV1–TV7, xem Phụ lục) |
| **Nguồn đề** | `ML_Chapter3_new.pdf`, trang 30–31 (Practice Exercise 3 + additional) |
| **Dataset** | Mall Customers (Kaggle) — 200 × 5 |
| **Thuật toán** | K-Means, Hierarchical, DBSCAN, K-Medoids + K-Means tự cài cho ảnh |
| **Ngày** | 19/11/2026 |

> Mọi số liệu trong báo cáo sinh tự động từ `outputs/tables/*.csv`; mỗi lần chạy mô hình được ghi vào `outputs/logs/runs.jsonl` (seed 42). Hình/bảng dùng tên file tiếng Việt không dấu; tiêu đề và caption tiếng Việt.

## Mục lục

1. Giới thiệu
2. Dữ liệu & EDA
3. Tiền xử lý
4. K-Means
5. Hierarchical & DBSCAN
6. K-Medoids & nhật ký chạy mô hình
7. Phân đoạn ảnh bằng K-Means tự cài
8. So sánh & chọn mô hình
9. Kết luận
10. Tài liệu tham khảo
11. Phụ lục

---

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

---
## 3. Tiền xử lý

**Quy trình:** clean (dtype, strip, dedupe) → StandardScaler cho 3 đặc trưng chính `age`, `annual_income`, `spending_score` → sensitivity với RobustScaler và với biến giới tính.

**Chuẩn hóa** (Bảng 3, `table03_tong_ket_chuan_hoa.csv`; Hình 7):

- Sau StandardScaler, mean ≈ 0 và std ≈ 1 cho cả ba đặc trưng (assert trong notebook pass với sai số 1e-8).
- RobustScaler (median/IQR) được dùng làm sensitivity; vì dữ liệu gần như không có outlier nên kết quả clustering khác biệt không đáng kể.

**Độ nhạy với giới tính** (Bảng 4, `table04_do_nhay_gioi_tinh.csv`):

| Bộ đặc trưng | k | Silhouette | DBI | ARI |
|---|---|---|---|---|
| Không giới tính | 3 | 0.3578 | 1.0503 | — |
| Có giới tính | 3 | 0.2595 | 1.3574 | 0.320 |
| Không giới tính | 5 | **0.4166** | **0.8746** | — |
| Có giới tính | 5 | 0.3041 | 1.1672 | 0.685 |

Thêm `gender_male` vào ma trận đặc trưng làm silhouette **giảm rõ** (0.4166 → 0.3041 tại k=5) vì biến nhị phân sau khi scale có trọng số ngang ba biến liên tục, khiến cụm bị chia máy móc theo giới tính (ARI 0.320 ở k=3 tức gán nhãn khác hẳn). **Kết luận: giữ 3 đặc trưng chính, giới tính chỉ dùng để mô tả hồ sơ cụm.**

**Quy ước:** không train/test split — clustering không có nhãn; scaler fit trên toàn bộ 200 điểm và được lưu lại (`outputs/models/scaler_standard.joblib`) để scale khách hàng mới về cùng thang đo khi triển khai.

**Hình/bảng:** `fig07_so_sanh_chuan_hoa.png`, `table03_tong_ket_chuan_hoa.csv`, `table04_do_nhay_gioi_tinh.csv`.

---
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

---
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

---
## 6. K-Medoids & nhật ký chạy mô hình

### 6.1 Engine

Theo yêu cầu, nhóm cài **thật** `scikit-learn-extra` 0.3.0:

- PyPI chỉ phát hành wheel tới cp311; trên Python 3.13.5 pip **build từ sdist thành công** (máy có MSVC; Cython compile OK).
- Python ≥ 3.12 đã xóa `distutils` → import `sklearn_extra` cần shim từ `setuptools` (đã thêm `setuptools>=68` vào `requirements.txt`).
- Đã kiểm chứng trong `.venv`: `KMedoids(method="pam", random_state=42)` chạy được với sklearn 1.9.1 / numpy 2.5.5 → **engine = `sklearn-extra`** (ghi trong Bảng 10 và log).
- `src/kmedoids.py` vẫn giữ PAM fallback tự viết (BUILD + SWAP) để máy không build được vẫn chạy; cả hai trả cùng interface (`labels_`, `medoid_indices_`, `cluster_centers_`, `inertia_`, `engine`).

### 6.2 Kết quả k = 2..10 (Bảng 10, `table10_so_sanh_kmedoids.csv`)

- Silhouette cao nhất tại **k=8 (0.4222)**; DBI thấp nhất cũng là k=8 (0.7885).
- Tại cùng k=6 với K-Means: K-Medoids 0.3795 vs K-Means 0.4284; **ARI = 0.7084** → hai thuật toán đồng thuận ~71%, K-Medoids có xu hướng "cắt" ranh giới theo điểm dữ liệu thật.
- `medoid_distance_sum` là **tổng khoảng cách** tới medoid — khác bản chất với inertia (tổng bình phương) của K-Means, nên không đưa vào so sánh trực tiếp.
- Tốc độ: 0.005–0.049 giây mỗi lần fit với n=200 (PAM có độ phức tạp O(k·n²)/vòng swap — vẫn rẻ ở quy mô này, nhưng sẽ chậm nếu n lớn).

### 6.3 Ý nghĩa medoid

Medoid là **khách hàng thật** trong dữ liệu (không như centroid của K-Means — điểm trung bình có thể không tồn tại). Notebook in danh sách 8 medoid ở đơn vị gốc (k=8): ví dụ medoid của cụm "thu nhập cao / chi tiêu cao" là khách hàng #176 — **30 tuổi, thu nhập 88 k$, chi tiêu 86 điểm** → dùng ngay được làm "khách hàng đại diện" để kể chuyện marketing.

### 6.4 Nhật ký chạy mô hình (run log)

Mọi lần chạy mô hình ghi một dòng JSON vào `outputs/logs/runs.jsonl` qua `src/run_logger.log_run`, gồm: `run_id`, `timestamp_utc`, `notebook`, `algorithm`, `params`, `random_state`, `dataset`, `metrics`, `runtime_sec`, `artifacts`, `git_commit`, `package_versions`, `status`, `error`. File là **append-only**, đọc lại bằng `read_runs()` thành DataFrame. Lần chạy sạch cuối cùng: **160 dòng** phủ cả 6 notebook (schema đầy đủ ở `outputs/logs/README.md` và kế hoạch §7.1).

**Hình/bảng:** `fig19_chon_k_kmedoids.png`, `fig20_so_sanh_kmeans_kmedoids.png`, `table10_so_sanh_kmedoids.csv`.

---
## 7. Phân đoạn ảnh bằng K-Means tự cài

### 7.1 Cài đặt

`src/image_segmentation.py` cài đúng **4 bước của đề bài**:

1. Khởi tạo K centroid ngẫu nhiên từ chính các pixel (seed 42).
2. Gán mỗi pixel vào centroid gần nhất (khoảng cách Euclid).
3. Cập nhật centroid = trung bình các pixel trong cụm (cụm rỗng giữ centroid cũ).
4. Lặp 2–3 đến khi tổng dịch chuyển centroid < `tol=1e-4` hoặc đạt `max_iter=100`.

Ảnh: nguồn **Lorem Picsum id/237** (ảnh Unsplash, license miễn phí) — `data/raw/segmentation_image.jpg`, 800×600, resize về cạnh dài 400 px (400×300 = 120.000 pixel, RGB float32 [0,1]). Self-check trên mảng 6 pixel, k=2 pass (shape, nhãn, inertia không tăng).

### 7.2 Kết quả quét k (Bảng 9, `table09_phan_doan_anh_theo_k.csv`)

| k | Inertia tự cài | Inertia sklearn | Sil (tự cài) | Sil (sklearn) | Số vòng lặp | Thời gian tự cài (s) | Thời gian sklearn (s) |
|---|---|---|---|---|---|---|---|
| 2 | 4628.6 | 4628.6 | **0.6904** | **0.6904** | 11 | 0.11 | 0.16 |
| 3 | 2040.6 | 2040.9 | 0.6374 | 0.6375 | 19 | 0.26 | 0.18 |
| 5 | 789.8 | 789.8 | 0.5855 | 0.5854 | 40 | 0.73 | 0.30 |
| 8 | 349.4 | 349.5 | 0.5359 | 0.5322 | 55 | 1.48 | 0.53 |
| 10 | 242.6 | 241.9 | 0.5092 | 0.5080 | 100 ⚠️ | 3.26 | 0.64 |

- Inertia hai bản cài **gần như trùng nhau** (chênh < 0.03% mọi k) → bản tự cài đúng bản chất thuật toán.
- Silhouette **giảm** khi k tăng: với ảnh, k=2 tách bạch nhất (nền vs đối tượng). Theo quy tắc silhouette mẫu 5000 điểm, **k=2 được chọn** cho Hình 16.
- ⚠️ k=10 chạm trần `max_iter=100` (hội tụ chậm khi k lớn, khởi tạo ngẫu nhiên) — ghi rõ thay vì giấu; tăng `max_iter` hoặc dùng k-means++ sẽ khắc phục.
- Bản tự cài chậm hơn sklearn ~2–5 lần (sklearn tối ưu bằng C và k-means++) — chấp nhận được với ảnh 400 px.

### 7.3 Trực quan

- **Hình 16**: ảnh gốc vs ảnh phân đoạn k=2 — tách rõ chó khỏi nền.
- **Hình 17**: dãy k = 2, 3, 5, 8, 10: k càng lớn màu càng chi tiết, dần chuyển từ "poster hóa" sang gần ảnh gốc.
- Ghi chú màu: ảnh load bằng OpenCV (BGR) → convert RGB trước khi vẽ; lưu ảnh qua `cv2.imencode` (tránh lỗi đường dẫn Unicode).

**Hình/bảng:** `fig16_anh_goc_vs_phan_doan.png`, `fig17_anh_phan_doan_theo_k.png`, `table09_phan_doan_anh_theo_k.csv`.

---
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

---

---

## 10. Tài liệu tham khảo

1. Bài giảng `ML_Chapter3_new.pdf`, trang 30–31.
2. Kaggle — Mall Customer Segmentation Data: <https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python>
3. scikit-learn: `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `silhouette_score`: <https://scikit-learn.org/stable/modules/clustering.html>
4. scikit-learn-extra 0.3.0 (`KMedoids`, method PAM): <https://scikit-learn-extra.readthedocs.io/>
5. scipy `linkage`, `dendrogram`: <https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html>
6. Rousseeuw, P. J. (1987). *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics.
7. Ester, M. et al. (1996). *A Density-Based Algorithm for Discovering Clusters* (DBSCAN), KDD '96.
8. Ảnh phân đoạn: Lorem Picsum (ảnh Unsplash, license miễn phí) — <https://picsum.photos/id/237/800/600>

## 11. Phụ lục

### 11.1 Cách chạy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# đăng ký kernel của venv (một lần) — kernel python3 mặc định có thể trỏ vào Python global:
.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"

Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace `
        --ExecutePreprocessor.timeout=600 `
        --ExecutePreprocessor.kernel_name=lab3 $_.FullName
}
```

Kiểm tra nhanh hạ tầng: `python -m src.run_logger`, `python -m src.kmedoids`, `python -m src.data_loader`. Tài liệu trình bày toàn bộ dự án (từng file, từng số liệu): `TONG_QUAN_DU_AN.md`.

### 11.2 Cấu trúc repo

```text
data/raw/            Mall_Customers.csv, segmentation_image.jpg (bất biến)
data/processed/      customers_clean.csv, customers_scaled.csv, customers_scaled_with_gender.csv
notebooks/           01_EDA → 06_kmedoids
src/                 config, data_loader, preprocessing, evaluation, kmeans,
                     hierarchical_dbscan, image_segmentation, kmedoids, run_logger
outputs/figures/     fig01..fig21 (fig18 để dành cho HSV optional)
outputs/tables/      table01..table11 + nhan_kmeans.csv
outputs/models/      scaler_standard.joblib, kmeans_k6.joblib
outputs/logs/        runs.jsonl (160 dòng, append-only) + README schema
reports/             BAO_CAO_LAB3.md + sections/
Task/                ML_Chapter3_new.pdf, Lab3_descript.md
```

### 11.3 Phân công

| Mã | Vai trò | Ghi chú |
|---|---|---|
| TV1 | Data & EDA | dataset, `config.py`, `data_loader.py`, notebook 01 |
| TV2 | Preprocessing | `preprocessing.py`, notebook 02, scaler |
| TV3 | K-Means | `kmeans.py`, `evaluation.py`, notebook 03 |
| TV4 | Hierarchical & DBSCAN | `hierarchical_dbscan.py`, notebook 04 |
| TV5 | Image segmentation | `image_segmentation.py`, notebook 05, ảnh |
| TV6 | Report & QA | gộp báo cáo, bảng so sánh, `fig21` |
| TV7 | Run log & K-Medoids | `run_logger.py`, `kmedoids.py`, notebook 06 |

### 11.4 Ghi chú tái lập & caveats

- Mọi bước ngẫu nhiên dùng `random_state=42`; riêng bài kiểm tra ổn định K-Means cố tình chạy 10 seed (0–9) — đã ghi chú trong notebook 03.
- Engine K-Medoids: `sklearn-extra` (build từ sdist trên Python 3.13.5 cần MSVC; import cần `setuptools` để có shim `distutils` trên Python ≥ 3.12). Máy khác build lỗi → PAM fallback, kết quả có thể lệch nhỏ, engine luôn được ghi trong Bảng 10 và log.
- Silhouette của DBSCAN chỉ tính trên điểm non-noise; `medoid_distance_sum` khác bản chất với inertia của K-Means.
- Hình scatter là phép chiếu 2D của không gian 3 chiều.
