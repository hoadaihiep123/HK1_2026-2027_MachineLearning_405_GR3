# TỔNG QUAN DỰ ÁN LAB 3

## Phân khúc khách hàng & Phân đoạn ảnh bằng K-Means

> **Tài liệu này là gì:** bản trình bày **toàn bộ** dự án — dự án làm gì, mỗi file để làm gì, chạy theo thứ tự nào, và **giải thích chi tiết mọi số liệu, bảng, biểu đồ, chỉ số** xuất hiện trong dự án. Số liệu lấy trực tiếp từ `outputs/tables/*.csv` và `outputs/logs/runs.jsonl` (không gõ tay), nên tài liệu này và báo cáo chính thức `reports/BAO_CAO_LAB3.md` luôn khớp nhau.
>
> **Cách đọc:** đọc theo thứ tự mục 1 → 12. Ai chưa quen clustering nên đọc kỹ mục 3 (kiến thức nền) trước khi sang mục 8 (kết quả).

**Mục lục**

1. [Dự án làm gì](#1-dự-án-làm-gì)
2. [Toàn cảnh pipeline](#2-toàn-cảnh-pipeline)
3. [Kiến thức nền — đọc số liệu bằng gì?](#3-kiến-thức-nền--đọc-số-liệu-bằng-gì)
4. [Môi trường & công cụ](#4-môi-trường--công-cụ)
5. [Cấu trúc thư mục — từng file để làm gì](#5-cấu-trúc-thư-mục--từng-file-để-làm-gì)
6. [Chuẩn dữ liệu (data contract)](#6-chuẩn-dữ-liệu-data-contract)
7. [Nhật ký chạy mô hình runs.jsonl](#7-nhật-ký-chạy-mô-hình-runsjsonl)
8. [Kết quả chi tiết theo từng bước (notebook 01 → 06)](#8-kết-quả-chi-tiết-theo-từng-bước-notebook-01--06)
9. [So sánh 4 thuật toán & khuyến nghị](#9-so-sánh-4-thuật-toán--khuyến-nghị)
10. [Cách chạy & tái lập](#10-cách-chạy--tái-lập)
11. [Hạn chế & hướng phát triển](#11-hạn-chế--hướng-phát-triển)
12. [Phụ lục](#12-phụ-lục)

---

## 1. Dự án làm gì

Lab 3 môn Machine Learning có **hai bài tập độc lập nhưng cùng chủ đề clustering** (phân nhóm không nhãn), theo đề bài trang 30–31 của `ML_Chapter3_new.pdf`:

**Bài 1 — Phân khúc khách hàng (bắt buộc).** Có dữ liệu 200 khách hàng của một trung tâm thương mại với 5 thông tin: mã khách hàng, giới tính, tuổi, thu nhập năm (k$), điểm chi tiêu (1–100). Yêu cầu của đề:

1. Khám phá dữ liệu: giá trị thiếu, outlier, phân bố.
2. Vẽ scatter plot / histogram.
3. Chuẩn hóa (feature scaling) cho `age`, `annual_income`, `spending_score`.
4. Chọn thuật toán clustering và thử tham số.
5. Đánh giá bằng **hệ số silhouette**.
6. Trực quan hóa các cụm.

Nhóm thực hiện **vượt yêu cầu**: chạy đủ **4 thuật toán** (K-Means, Hierarchical, DBSCAN, K-Medoids — đề chỉ gợi ý "e.g."), đánh giá bằng 4 metric + độ ổn định seed, và đặt tên phân khúc bằng tiếng Việt kèm gợi ý hành động marketing.

**Bài 2 — Phân đoạn ảnh bằng K-Means tự cài (bắt buộc, "additional").** Đề cấm dùng thư viện cho phần lõi: phải **tự viết K-Means** đúng 4 bước (khởi tạo K centroid ngẫu nhiên → gán mỗi pixel vào centroid gần nhất → cập nhật centroid = trung bình cụm → lặp đến hội tụ), chạy trên pixel của một ảnh, thay mỗi pixel bằng màu centroid, so sánh với `sklearn.cluster.KMeans` và trực quan hóa ảnh gốc vs ảnh phân đoạn.

**Sản phẩm cuối:** repo chạy được từ đầu đến cuối (6 notebook), 20 hình + 12 bảng số liệu tự sinh, nhật ký JSON cho 160 lần chạy, báo cáo `reports/BAO_CAO_LAB3.md`, README hướng dẫn, `requirements.txt` cài được trên môi trường sạch.

---

## 2. Toàn cảnh pipeline

Dữ liệu chảy qua dự án theo đúng thứ tự sau — mỗi mũi tên là một notebook:

```text
                    ┌──────────────────────────────────────────────────┐
                    │ data/raw/  (BẤT BIẾN — không ai được sửa)        │
                    │   Mall_Customers.csv      (200×5, Kaggle)        │
                    │   segmentation_image.jpg  (800×600, Picsum)      │
                    └───────────────┬──────────────────────────────────┘
                                    │
  01_EDA ────────► khám phá: thiếu/outlier/phân bố/tương quan
                   │outputs: fig01–06, table01–02
                   ▼
  02_preprocessing ► clean + StandardScaler
                   │outputs: data/processed/*.csv (3 file), scaler.joblib,
                   │         fig07, table03–04
                   ▼
  03_kmeans ──────► K-Means k=2..10, chọn k, hồ sơ 6 phân khúc
                   │outputs: fig08–11, table05–06, nhan_kmeans.csv, kmeans_k6.joblib
                   ▼
  04_hierarchical ─► Hierarchical (3 linkage) + DBSCAN (84 cấu hình)
      _dbscan      │outputs: fig12–15, table07–08, ARI so với K-Means
                   ▼
  05_image ───────► K-Means TỰ CÀI trên ảnh, so với sklearn
                   │outputs: fig16–17, table09
                   ▼
  06_kmedoids ────► K-Medoids (sklearn-extra) + BẢNG SO SÁNH CHUNG
                    outputs: fig19–21, table10–11
                                    │
                                    ▼
             reports/BAO_CAO_LAB3.md  ← ghép từ reports/sections/
             outputs/logs/runs.jsonl  ← mỗi lần chạy ở MỌI notebook ghi 1 dòng JSON
```

**Tại sao thứ tự này không thể đảo:** notebook 03/04/06 đều đọc `data/processed/customers_scaled.csv` do notebook 02 tạo; notebook 04 và 06 đọc `nhan_kmeans.csv` của notebook 03 để tính ARI; notebook 06 đọc bảng của 03/04 để dựng bảng so sánh chung. Vì vậy phải chạy 01 → 06 đúng thứ tự.

**Mỗi bước đều ghi log:** bất kỳ lần fit nào (một bộ tham số) cũng ghi một dòng JSON vào `outputs/logs/runs.jsonl` — đây là "sổ tay thí nghiệm" máy đọc được, mục 7 giải thích chi tiết.

---

## 3. Kiến thức nền — đọc số liệu bằng gì?

Mục này giải thích **từng chỉ số** xuất hiện trong các bảng, để bất kỳ ai đọc bảng cũng hiểu con số nói lên điều gì.

### 3.1 Clustering là gì?

Phân nhóm **không nhãn**: không có đáp án đúng sẵn (khác classification); thuật toán tự tìm cấu trúc "điểm nào gần nhau thì cho cùng nhóm". Vì vậy đánh giá chất lượng dựa vào **hình học** (cụm càng gọn càng tách càng tốt) và **ý nghĩa nghiệp vụ** (cụm phải mô tả được thành "chân dung khách hàng"). Đó là lý do dự án dùng nhiều metric và luôn kèm diễn giải.

### 3.2 K-Means (dùng cho khách hàng và ảnh)

Thuật toán với số cụm `k` cho trước, 4 bước — chính là 4 bước đề bài yêu cầu tự cài cho ảnh:

1. **Khởi tạo:** chọn ngẫu nhiên k điểm làm centroid (tâm cụm).
2. **Gán:** mỗi điểm về centroid gần nhất (khoảng cách Euclid).
3. **Cập nhật:** centroid mới = trung bình các điểm trong cụm.
4. **Lặp 2–3** đến khi centroid gần như không dịch chuyển (`tol`) hoặc hết số vòng (`max_iter`).

Cài đặt dự án: `n_init=10` (chạy 10 lần khởi tạo khác nhau, giữ kết quả tốt nhất — chống dính "local optimum" do khởi tạo xui), `random_state=42` (tái lập được).

### 3.3 Các chỉ số — công thức, hướng đọc, lưu ý

| Chỉ số | Ý nghĩa | Hướng tốt | Lưu ý khi đọc |
|---|---|---|---|
| **Inertia (SSE)** | Tổng **bình phương** khoảng cách từ mỗi điểm đến centroid cụm của nó — đo "cụm có gọn không" | **Thấp** | Luôn giảm khi tăng k → không so inertia giữa các k khác nhau trực tiếp; chỉ dùng tìm "elbow" |
| **Silhouette** | Với mỗi điểm: `s = (b − a) / max(a, b)` với `a` = khoảng cách TB đến điểm cùng cụm, `b` = khoảng cách TB đến cụm lân cận gần nhất. s≈1: điểm nằm đúng chỗ; s≈0: nằm giữa hai cụm; s<0: gán sai | **Cao** (trong [−1, 1]) | Có xu hướng ưu tiên k=2; trong dự án là **metric chính** nhưng luôn đọc kèm DBI/CH và ý nghĩa nghiệp vụ |
| **Davies–Bouldin (DBI)** | Trung bình "tỷ lệ (bán kính cụm i + bán kính cụm j) / khoảng cách giữa hai tâm" trên mọi cặp cụm | **Thấp** | Nhạy outlier |
| **Calinski–Harabasz (CH)** | `(B Trace / (k−1)) / (W Trace / (n−k))` — tỷ lệ độ phân tán **giữa** cụm và **trong** cụm, đã hiệu chỉnh bậc tự do | **Cao** | Thiên về cụm có dạng khối cầu |
| **ARI** | Adjusted Rand Index — so **hai cách gán nhãn** (vd. K-Means vs Hierarchical): điểm cùng nhóm/nhóm khác nhau được xếp一致 đúng bao nhiêu sau khi hiệu chỉnh ngẫu nhiên | **Cao** (1 = giống hệt, ≈0 = như đoán ngẫu nhiên) | Không cần nhãn thật; dùng để đo độ đồng thuận giữa thuật toán và độ ổn định theo seed |
| **Noise %** (DBSCAN) | Tỷ lệ điểm bị gán nhãn −1 (không thuộc cụm nào) | Vừa phải (mục tiêu 5–20%) | Nhiễu 0% không phải là tốt — thường là eps quá lớn, gộp hết vào một cụm |

**Quy ước quan trọng trong code (`src/evaluation.py`):** khi có điểm nhiễu (nhãn −1), mọi metric **chỉ tính trên điểm non-noise** và kèm cột `noise_pct`. Vì vậy silhouette của DBSCAN **không so sánh trực tiếp** với K-Means (tính trên đủ 200 điểm) — đây là caveat được nhắc lại ở mọi bảng kết quả.

**Elbow method:** vẽ inertia theo k, tìm điểm "gập cánh tay" — sau điểm đó tăng k chỉ giảm inertia rất ít (thêm cụm không mua được nhiều "độ gọn").

### 3.4 Hierarchical clustering + dendrogram

Tạo cây phân cấp: bắt đầu 200 cụm (mỗi điểm một cụm), liên tục **gộp hai cụm gần nhất** cho tới còn 1. Ba cách đo "cụm nào gần cụm nào" (linkage) được thử:

- **Ward:** gộp cặp làm **tăng tổng phương sai trong cụm ít nhất** — hợp dữ liệu có cụm dạng khối đều.
- **Complete:** khoảng cách hai cụm = khoảng cách **xa nhất** giữa hai điểm — tạo cụm chặt.
- **Average:** khoảng cách trung bình — mềm hơn.

**Dendrogram** là cây vẽ ngược: trục dọc là "mức khoảng cách gộp"; cắt ngang cây ở một độ cao là lấy được k cụm. Với 200 điểm, notebook cắt 30 lần gộp cuối (`truncate_mode="lastp", p=30`) để cây đọc được, kèm đường cắt đỏ ứng k tốt nhất.

### 3.5 DBSCAN

Clustering theo **mật độ**: một điểm được coi là "lõi" nếu trong bán kính `eps` có ít nhất `min_samples` điểm lân cận; các điểm lõi nối nhau thành cụm; điểm không thuộc cụm nào = **nhiễu** (nhãn −1).

- Chọn `eps` bằng **k-distance plot**: khoảng cách từ mỗi điểm đến láng giềng thứ `min_samples`, sắp tăng dần; "gối" (knee) của đường này gợi ý eps.
- `min_samples` theo heuristic `2 × số đặc trưng = 6` (thử cả 4, 8, 10).
- Giá trị độc đáo: tự phát hiện điểm "lạ" (khách hàng bất thường) thay vì ép mọi điểm vào một cụm.

### 3.6 K-Medoids & thuật toán PAM

Giống K-Means nhưng **tâm cụm phải là một điểm dữ liệu thật** (medoid), thay vì điểm trung bình ảo:

- **BUILD:** chọn dần k medoid sao cho tổng khoảng cách mọi điểm tới medoid gần nhất nhỏ nhất (medoid đầu chọn theo seed).
- **SWAP:** thử đổi medoid ↔ điểm thường; giữ đổi nếu **giảm tổng khoảng cách**; lặp đến khi không cải thiện.

Ưu điểm: bền với outlier hơn, medoid dùng được làm "khách hàng đại diện". Nhược: chậm hơn — độ phức tạp O(k·n²)/vòng swap (với n=200 vẫn chỉ vài phần trăm giây).

**Cảnh báo đọc số:** `inertia_` của K-Medoids là **tổng khoảng cách** (không bình phương) tới medoid — khác bản chất với inertia của K-Means, nên **không đặt hai cột này cạnh nhau để so**. Trong dự án, cột của K-Medoids gọi đúng tên `medoid_distance_sum`.

### 3.7 Feature scaling — vì sao bắt buộc?

K-Means/DBSCAN/hierarchical dùng khoảng cách Euclid: nếu không scale, **thu nhập** (15–137, std ≈ 26) lấn át hoàn toàn **tuổi** (18–70, std ≈ 14) và điểm chi tiêu. `StandardScaler` đưa mỗi cột về mean=0, std=1: `z = (x − mean) / std`. `RobustScaler` dùng median/IQR (chịu ảnh hưởng outlier tốt hơn) — chỉ làm sensitivity vì dữ liệu gần như không có outlier.

**Không có train/test split:** clustering không có nhãn để đo "độ đúng", nên fit scaler + mô hình trên toàn bộ 200 điểm. Khi đem ra dùng cho khách hàng mới: chỉ transform bằng scaler đã lưu (`scaler_standard.joblib`), không fit lại.

---

## 4. Môi trường & công cụ

| Thành phần | Phiên bản đã kiểm chứng | Vai trò |
|---|---|---|
| Python | 3.13.5 | Thông dịch |
| pandas | 3.1.1 | Đọc/ghi CSV, xử lý bảng |
| numpy | 2.5.5 | Mảng, đại số tuyến tính |
| scikit-learn | 1.9.1 | KMeans, AgglomerativeClustering, DBSCAN, metrics, scaler |
| scikit-learn-extra | 0.3.0 | **KMedoids (PAM)** — đã cài thật |
| scipy | 1.18.1 | linkage/dendrogram, cdist cho PAM |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | Vẽ biểu đồ |
| opencv-python | 5.1.0.95 | Đọc/ghi ảnh (BGR↔RGB) |
| Pillow | 13.0.0 | Xử lý ảnh bổ trợ |
| joblib | 1.6.0 | Lưu scaler/model |
| notebook / ipykernel / nbconvert | 7.6.5 | Chạy notebook tự động |

`requirements.txt` — giải thích từng dòng:

```text
pandas>=2.0            # bảng dữ liệu
numpy>=1.26            # mảng số
scikit-learn>=1.3      # K-Means, Hierarchical, DBSCAN, metrics, scaler
scipy>=1.11            # dendrogram + PAM fallback
matplotlib>=3.7        # vẽ hình
seaborn>=0.13          # histogram/pairplot/heatmap đẹp
opencv-python>=4.9     # ảnh: imread/imdecode/resize
Pillow>=10.0           # ảnh bổ trợ
joblib>=1.3            # lưu .joblib
notebook>=7            # chạy .ipynb
ipykernel>=6.29        # kernel Python cho notebook
setuptools>=68         # shim distutils — bắt buộc để import scikit-learn-extra trên Python ≥ 3.12
scikit-learn-extra>=0.3.0; python_version < "3.13"
                       # K-Medoids; wheel chỉ tới cp311 nên trên 3.13 bị pip bỏ qua
                       # (máy này build sdist được nhờ MSVC — xem mục 8.6)
```

---

## 5. Cấu trúc thư mục — từng file để làm gì

Đây là "bản đồ" đầy đủ của repo. Quy ước đặt tên: file figure/bảng **tiếng Việt không dấu** (`fig10_cum_kmeans.png`) để an toàn khi nén/chia sẻ; tiêu đề **trong** hình và caption là tiếng Việt **có dấu** (font DejaVu của matplotlib hỗ trợ đủ); tên cột kỹ thuật trong CSV giữ tiếng Anh để code khớp.

### 5.1 Ở thư mục gốc

| File | Để làm gì |
|---|---|
| `TONG_QUAN_DU_AN.md` | Chính là file này — trình bày toàn bộ dự án |
| `README.md` | Hướng dẫn nhanh: cài đặt, chạy, kết quả tóm tắt |
| `requirements.txt` | Danh sách thư viện + phiên bản tối thiểu (mục 4) |
| `.gitignore` | Loại trừ `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.zip` khỏi git |
| `KE_HOACH_LAB3.md` | Kế hoạch chi tiết của nhóm (bản 1.2): phân công 7 người, interface contract, schema log (§7.1), tiêu chí nghiệm thu, timeline 7 ngày — "nguồn sự thật" của dự án |
| `AGENTS.md` | Quy ước bắt buộc cho bất kỳ ai (hoặc AI) sửa code: seed 42, số trong báo cáo phải từ CSV, data/raw bất biến, run log append-only… |

### 5.2 `data/` — dữ liệu

| File | Ý nghĩa | Ghi chú |
|---|---|---|
| `data/raw/Mall_Customers.csv` | Dataset gốc 200×5 từ Kaggle | **Bất biến** — không ai sửa; cột gốc `CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)` |
| `data/raw/segmentation_image.jpg` | Ảnh phân đoạn 800×600 | Nguồn Lorem Picsum id/237 (ảnh Unsplash, license miễn phí); chọn vì biến thiên màu cao nhất trong 4 ứng viên |
| `data/processed/customers_clean.csv` | Dữ liệu đã clean (200×5, tên cột chuẩn) | Notebook 02 tạo; notebook 03 dùng để lập hồ sơ cụm ở đơn vị gốc |
| `data/processed/customers_scaled.csv` | `customer_id` + 3 cột đã scale (`age_scaled`, `annual_income_scaled`, `spending_score_scaled`) | Đầu vào của notebook 03/04/06 |
| `data/processed/customers_scaled_with_gender.csv` | Như trên + `gender_male` (0/1) | Chỉ dùng cho phân tích độ nhạy — kết luận: thêm giới tính làm silhouette **giảm** |

### 5.3 `Task/` — đề bài

| File | Ý nghĩa |
|---|---|
| `ML_Chapter3_new.pdf` | Đề gốc (trang 30–31 có hai bài tập) |
| `Lab3_descript.md` | Tóm tắt đề bằng tiếng Việt + nguồn dataset + nguồn ảnh + ghi chú về scikit-learn-extra |

### 5.4 `src/` — thư viện dùng chung (9 module)

Tất cả notebook import từ đây — code không lặp, mỗi hàm có một chủ sở hữu (TV1–TV7 theo kế hoạch).

| Module | Các hàm chính | Làm gì |
|---|---|---|
| `config.py` | `RANDOM_STATE=42`, `ROOT`, các thư mục, `CUSTOMER_RAW`, `IMAGE_RAW`, `LOG_FILE`, `MAIN_FEATURES`, `K_RANGE=range(2,11)`, `IMAGE_MAX_SIDE=400` | **Một nơi duy nhất** chứa đường dẫn + hằng số. Đường dẫn neo vào `ROOT = Path(__file__).parents[1]` — tuyệt đối không hardcode `D:\...` vì thư mục chứa dấu tiếng Việt |
| `data_loader.py` | `load_customers()`, `load_image()` | Đọc CSV chuẩn hóa tên cột (map cả `Gender` lẫn `Genre` → `gender`); đọc ảnh RGB float [0,1] resize cạnh dài 400. **Bug đã sửa:** `cv2.imread` không mở được đường dẫn có dấu tiếng Việt → dùng `np.fromfile` + `cv2.imdecode` |
| `preprocessing.py` | `clean_customers()`, `add_gender_flag()`, `scale_features()` | Clean (dtype, strip, impute median nếu thiếu, bỏ trùng), thêm cột `gender_male`, scale standard/robust |
| `evaluation.py` | `evaluate_clustering()`, `adjusted_rand()` | Tính silhouette/DBI/CH/inertia/noise% — **tự loại nhiễu −1**; ARI hai bộ nhãn |
| `kmeans.py` | `fit_kmeans()`, `elbow_silhouette()`, `profile_clusters()` | Fit K-Means `n_init=10`; bảng k=2..10; hồ sơ cụm ở **đơn vị gốc** (mean/median/%nam) |
| `hierarchical_dbscan.py` | `fit_hierarchical()`, `linkage_matrix()`, `plot_dendrogram()`, `fit_dbscan()`, `k_distance()` | Hierarchical + dendrogram (cắt 30 lần gộp cuối), DBSCAN, dữ liệu cho k-distance plot |
| `image_segmentation.py` | `load_and_resize()`, `kmeans_from_scratch()`, `segment_image()`, `evaluate_image()`, `save_image()` | **Lõi bài 2**: 4 bước K-Means tự cài (init → gán → cập nhật → lặp; cụm rỗng giữ centroid cũ; lưu `inertia_history`); thay pixel bằng centroid; silhouette mẫu 5000 điểm; lưu ảnh an toàn Unicode |
| `kmedoids.py` | `fit_kmedoids()`, `pam()`, `KMedoidsResult` | Thử `sklearn_extra.cluster.KMedoids(method="pam")` trước; `ImportError` → PAM tự viết (BUILD + SWAP, seed 42). Kết quả thống nhất: `labels_`, `medoid_indices_`, `cluster_centers_`, `inertia_`, `engine` |
| `run_logger.py` | `log_run()`, `read_runs()` | Ghi 1 dòng JSON / lần chạy vào `runs.jsonl` (append-only); đọc lại thành DataFrame; tự lấy `git_commit` (nếu có), `package_versions`; xử lý numpy scalar khi serialize |

### 5.5 `notebooks/` — 6 notebook chạy đúng thứ tự

| Notebook | Chủ sở hữu | Làm gì (tóm tắt) | Đầu ra chính |
|---|---|---|---|
| `01_EDA.ipynb` | TV1 | Khám phá dữ liệu: thiếu/trùng, phân bố, outlier, tương quan | `fig01–06`, `table01–02` |
| `02_preprocessing.ipynb` | TV2 | Clean + scale + lưu processed CSV + scaler + 2 phân tích độ nhạy | 3 CSV, `scaler_standard.joblib`, `fig07`, `table03–04` |
| `03_kmeans.ipynb` | TV3 | K-Means k=2..10, chọn k, hồ sơ 6 phân khúc, ổn định seed | `fig08–11`, `table05–06`, `nhan_kmeans.csv`, `kmeans_k6.joblib` |
| `04_hierarchical_dbscan.ipynb` | TV4 | Hierarchical 3 linkage × 9 giá trị k + DBSCAN 84 cấu hình + ARI | `fig12–15`, `table07–08` |
| `05_image_segmentation.ipynb` | TV5 | K-Means tự cài trên ảnh, quét k, so sklearn | `fig16–17`, `table09` |
| `06_kmedoids.ipynb` | TV7 | K-Medoids k=2..10 + so K-Means + **bảng so sánh chung** | `fig19–21`, `table10–11` |

Mỗi notebook mở bằng một cell "bootstrap" tự tìm thư mục gốc (chứa `src/config.py`) rồi thêm vào `sys.path` — nhờ vậy chạy được dù kernel đứng ở thư mục nào. Mỗi lần fit trong notebook đều gọi `log_run(...)` — xem mục 7.

### 5.6 `outputs/` — sản phẩm tự sinh

- **`outputs/figures/`** — 20 hình, ý nghĩa từng hình ở mục 8 (đi kèm kết quả của từng bước).
- **`outputs/tables/`** — 12 bảng CSV, ý nghĩa + số liệu đầy đủ ở mục 8.
- **`outputs/models/`** — `scaler_standard.joblib` (chuẩn hóa khách hàng mới) và `kmeans_k6.joblib` (mô hình K-Means cuối cùng, 6 centroid).
- **`outputs/logs/`** — `runs.jsonl` (nhật ký, mục 7) + `README.md` (schema + cách kiểm tra).

### 5.7 `reports/` — báo cáo

| File | Ý nghĩa |
|---|---|
| `BAO_CAO_LAB3.md` | Báo cáo chính thức ghép từ 7 section + mục lục + tài liệu tham khảo + phụ lục |
| `sections/01_intro_data.md` | Mục 1–2 của báo cáo: giới thiệu + EDA (TV1) |
| `sections/02_preprocessing.md` | Mục 3: tiền xử lý + độ nhạy (TV2) |
| `sections/03_kmeans.md` | Mục 4: K-Means + phân khúc (TV3) |
| `sections/04_hier_dbscan.md` | Mục 5: Hierarchical & DBSCAN (TV4) |
| `sections/06_kmedoids.md` | Mục 6: K-Medoids + run log (TV7) |
| `sections/05_image.md` | Mục 7: phân đoạn ảnh (TV5) |
| `sections/07_conclusion.md` | Mục 8–9: so sánh & kết luận (TV6) |

---

## 6. Chuẩn dữ liệu (data contract)

Mọi module/notebook phải nói cùng một "tiếng" về dữ liệu. Đây là bản ánh xạ từ file Kaggle gốc sang dữ liệu làm việc:

| Cột gốc (Kaggle) | Cột chuẩn | Kiểu | Miền quan sát | Vai trò |
|---|---|---|---|---|
| `CustomerID` | `customer_id` | int | 1–200 | Chỉ định danh — **không** đưa vào clustering, dùng để ghép nhãn/profile |
| `Gender` | `gender` | category | Female (112) / Male (88) | Chỉ dùng profiling + phân tích độ nhạy |
| `Age` | `age` | int | 18–70 (TB 38.85, std 13.97) | Feature chính |
| `Annual Income (k$)` | `annual_income` | int | 15–137 (TB 60.56, std 26.27) | Feature chính |
| `Spending Score (1-100)` | `spending_score` | int | 1–99 (TB 50.20, std 25.82) | Feature chính |

**Ba feature chính:** `age`, `annual_income`, `spending_score`. **Giới tính không vào cụm** vì: (1) là biến nhị phân, sau khi scale có trọng số ngang 3 biến liên tục → cụm dễ bị cắt máy móc theo giới tính; (2) thử nghiệm thật (Bảng 4) chứng minh silhouette giảm rõ khi thêm nó. Giới tính vẫn được dùng để **mô tả** từng phân khúc (cột `male_pct`).

**Quy tắc xử lý** (cài trong `clean_customers`): strip khoảng trắng → ép dtype số → impute median nếu thiếu (thực tế 0 thiếu) → bỏ dòng trùng `customer_id` → bỏ dòng trùng toàn bộ. Outlier **giữ nguyên** (chỉ 2 điểm income ngoài 1.5×IQR) — chạy sensitivity RobustScaler thay vì xóa để "làm đẹp" số.

---

## 7. Nhật ký chạy mô hình runs.jsonl

### 7.1 Nguyên tắc

- Mỗi **lần fit / mỗi bộ tham số** = **một dòng JSON** append vào `outputs/logs/runs.jsonl` qua `log_run(...)` của `src/run_logger.py`.
- File **append-only**: không sửa, không xóa dòng — lịch sử thí nghiệm giữ nguyên vẹn; chạy lại chỉ thêm dòng mới.
- Đọc lại bằng `read_runs()` → `pandas.DataFrame`, lọc theo `notebook`/`algorithm` để dựng báo cáo.

### 7.2 Schema — giải thích từng trường

| Trường | Bắt buộc | Giải thích |
|---|---|---|
| `run_id` | ✔ | `<UTC timestamp>-<6 hex>`, định danh duy nhất mỗi lần chạy |
| `timestamp_utc` | ✔ | Thời điểm chạy (ISO-8601, UTC) — không phụ thuộc múi giờ máy |
| `notebook` | ✔ | Nguồn gốc: `01_EDA`, `03_kmeans`, `06_kmedoids`… |
| `algorithm` | ✔ | Tên thuật toán/bước: `kmeans`, `hierarchical`, `dbscan`, `kmedoids`, `kmeans_scratch`, `kmeans_sklearn`, `ari_vs_kmeans`, `standard_scaler`… |
| `params` | ✔ | Tham số **thực tế** đã dùng (`k`, `eps`, `min_samples`, `linkage`, `engine`…) — không phải tham số mặc định trên giấy |
| `random_state` | ✔ | Seed của bước này (luôn 42, trừ bài kiểm tra ổn định đã ghi chú) |
| `dataset` |  | `{name, n_samples, n_features}` — biết ngay chạy trên dữ liệu nào |
| `metrics` |  | Kết quả đo: silhouette, DBI, CH, inertia, noise_pct, ARI… |
| `runtime_sec` |  | Thời gian fit đo bằng `time.perf_counter()` |
| `artifacts` |  | Đường dẫn (tương đối) figure/table/model mà lần chạy này sinh ra |
| `git_commit` |  | Commit hash nếu repo là git (hiện `null` vì chưa init) |
| `package_versions` | ✔ | Version **thật** của môi trường chạy — phát hiện được mọi sai lệch môi trường |
| `status` | ✔ | `ok` hoặc `error` |
| `error` |  | Thông báo lỗi ngắn khi `status="error"` |

### 7.3 Một dòng thật từ lần chạy sạch cuối

```json
{
 "run_id": "20261122T165155Z-8880c5",
 "timestamp_utc": "2026-11-22T16:51:55+00:00",
 "notebook": "03_kmeans",
 "algorithm": "kmeans_final",
 "params": {"k": 6, "n_init": 10},
 "random_state": 42,
 "dataset": null,
 "metrics": {"n_clusters": 6, "noise_pct": 0.0, "silhouette": 0.42841677628925934,
             "davies_bouldin": 0.8253539040983219, "calinski_harabasz": 135.10210365783408,
             "inertia": 133.86842085478855},
 "runtime_sec": 0.0137193,
 "artifacts": ["outputs/models/kmeans_k6.joblib", "outputs/tables/nhan_kmeans.csv"],
 "git_commit": null,
 "package_versions": {"pandas": "3.1.1", "numpy": "2.5.5", "scikit-learn": "1.9.1",
                      "scipy": "1.18.1", "matplotlib": "3.11.2", "seaborn": "0.13.2",
                      "opencv-python": "5.1.0.95", "scikit-learn-extra": "0.3.0"},
 "status": "ok",
 "error": null
}
```

### 7.4 Thống kê lần chạy sạch cuối (160 dòng, tổng thời gian fit 8.48 giây)

| Thuộc | Số dòng | Nghĩa là gì |
|---|---|---|
| `dbscan` | 84 | Toàn bộ lưới eps × min_samples được log đầy đủ |
| `hierarchical` | 27 | 3 linkage × 9 giá trị k |
| `kmeans` | 14 | 9 (quét k ở notebook 03) + 5 (độ nhạy ở notebook 02) |
| `kmedoids` | 9 | k=2..10 |
| `kmeans_scratch` / `kmeans_sklearn` | 5 + 5 | Quét k trên ảnh, hai bản cài |
| `ari_vs_kmeans` | 2 | Đồng thuận Hierarchical/DBSCAN và K-Medoids với K-Means |
| Sự kiện pipeline | 14 | load data, clean, scaler, chọn k, final fit, stability, engine_probe, final_comparison… |
| **Tổng** | **160** | Phủ đủ 6 notebook, 100% `status="ok"` |

`package_versions` trong log chính là công cụ phát hiện sai môi trường: nhờ nó, dự án phát hiện notebook ban đầu chạy nhầm kernel Python global (pandas 3.0.6) thay vì `.venv` (pandas 3.1.1) — đã sửa bằng kernelspec `lab3` (mục 10).

---

## 8. Kết quả chi tiết theo từng bước (notebook 01 → 06)

> Quy ước: "Bảng n" = `table<n>_<tên>.csv` trong `outputs/tables/`; "Hình n" = `fig<n>_<tên>.png` trong `outputs/figures/`. Không có Hình 18 — số này để dành cho phần HSV/LAB (optional, chưa thực hiện, giữ số để không đánh lại).

### 8.1 Notebook 01 — EDA (`01_EDA.ipynb`)

**Mục tiêu:** hiểu dữ liệu trước khi mô hình hóa; xác nhận không cần "cứu" dữ liệu gì.

**Bảng 1** (`table01_tong_quan_du_lieu.csv`) — 12 dòng metric, giải thích từng nhóm:

| Metric | Giá trị | Giải thích |
|---|---|---|
| `n_rows` / `n_cols` | 200 / 5 | Đúng cấu trúc dataset Kaggle — assert trong notebook chặn mọi lệch schema |
| `n_missing` | 0 | Không có ô trống → không cần impute |
| `n_duplicate_rows` | 0 | Không có dòng trùng → không mất dữ liệu khi clean |
| `gender_female` / `gender_male` | 112 / 88 | 56%/44% — lệch nhẹ về nữ, đủ cân đối để phân tích |
| `age_min` / `age_max` | 18 / 70 | Khách từ sinh viên đến hưu trí |
| `income_min_k$` / `income_max_k$` | 15 / 137 | Biên độ thu nhập rất rộng (9 lần) → sẽ cần scale |
| `spending_min` / `spending_max` | 1 / 99 | Điểm chi tiêu trải gần hết thang |

**Bảng 2** (`table02_outlier.csv`) — đếm outlier theo hai tiêu chuẩn:

| feature | iqr_outliers | zscore_gt_3 |
|---|---|---|
| age | 0 | 0 |
| annual_income | 2 | 0 |
| spending_score | 0 | 0 |

`iqr_outliers` = số điểm ngoài `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` (tiêu chuẩn boxplot); `zscore_gt_3` = số điểm cách mean hơn 3 lần std. Kết luận: **2 điểm income nằm ngoài IQR nhưng không vượt z=3** → outlier nhẹ, giữ nguyên, chỉ kiểm tra lại với RobustScaler.

**Sáu hình EDA:**

| Hình | Vẽ gì | Cách đọc & rút ra |
|---|---|---|
| `fig01_phan_bo_dac_trung.png` | Histogram + đường KDE của tuổi / thu nhập / chi tiêu | Tuổi dày ở 25–40; thu nhập lệch phải nhẹ (đuôi phải dài tới 137); chi tiêu trải đều, hơi dày 35–60 |
| `fig02_boxplot.png` | Boxplot 3 đặc trưng | Xác nhận trực quan: chỉ 2 chấm outlier ở income; hộp chi tiêu đối xứng quanh ~50 |
| `fig03_so_luong_gioi_tinh.png` | Cột số lượng theo giới tính | 112 vs 88 — chênh 24 người, không nghiêm trọng |
| `fig04_thu_nhap_vs_chi_tieu.png` | Scatter thu nhập–chi tiêu, tô màu giới tính | Thấy "m Polish mây" cấu trúc nhóm: góc thu nhập cao–chi tiêu cao và thu nhập cao–chi tiêu thấp tách rõ; giới tính **không** tách dữ liệu → gợi ý không đưa gender vào clustering |
| `fig05_bieu_do_cap.png` | Pairplot mọi cặp đặc trưng theo giới tính | Không có cặp nào tương quan mạnh; đám đông giữa hình gợi ý nhiều cụm chồng lấn → cần thuật toán + scale |
| `fig06_ma_tran_tuong_quan.png` | Heatmap tương quan 3×3 | \|r\| ≤ 0.25: các chiều thông tin độc lập → clustering 3 chiều đáng tin, không cần giảm chiều |

**Log:** 2 dòng (`load_customers`, `eda_report`).

### 8.2 Notebook 02 — Tiền xử lý (`02_preprocessing.ipynb`)

**Mục tiêu:** tạo ma trận đặc trưng sạch, chuẩn hóa, dùng chung cho 4 thuật toán; chứng minh các quyết định (giữ outlier, bỏ gender) bằng số liệu.

**Quy trình clean** (mỗi thao tác đều có lý do):

1. `gender` → strip + Title-case + category (dữ liệu thật đã sạch, phòng hờ).
2. Ép dtype số cho 3 feature; impute median nếu thiếu (thực tế không có).
3. Bỏ trùng `customer_id`, rồi bỏ trùng toàn dòng (thực tế 0).
4. Thêm cột `gender_male` (0/1) — **chỉ** cho bảng độ nhạy.

**Bảng 3** (`table03_tong_ket_chuan_hoa.csv`) — giải thích từng cột:

| feature | raw_mean | raw_std | standard_mean | standard_std | robust_median | robust_iqr |
|---|---|---|---|---|---|---|
| age | 38.85 | 13.97 | −0.0 | 1.0 | 0.0 | 1.0 |
| annual_income | 60.56 | 26.27 | −0.0 | 1.0 | 0.0 | 1.0 |
| spending_score | 50.20 | 25.82 | −0.0 | 1.0 | 0.0 | 1.0 |

- `raw_mean/raw_std`: thang đo gốc lệch nhau (std 13.97 vs 26.27) — chính là lý do phải scale.
- `standard_*`: sau `StandardScaler`, mean ≈ 0 và std = 1 (assert sai số 1e-8 pass) — dùng cho mọi thuật toán chính.
- `robust_median/robust_iqr`: sau `RobustScaler`, median = 0, IQR = 1 — phiên bản "chịu nhiễu", chỉ dùng sensitivity.

**Hình 7** (`fig07_so_sanh_chuan_hoa.png`): 2 hàng × 3 cột — hàng trên phân bố gốc, hàng dưới sau scale. Đọc: **hình dạng không đổi**, chỉ trục thay đổi → scale không bóp méo thông tin.

**Bảng 4** (`table04_do_nhay_gioi_tinh.csv`) — trả lời "có nên thêm giới tính?":

| feature_set | k | silhouette | davies_bouldin | calinski_harabasz | ari_vs_without_gender |
|---|---|---|---|---|---|
| without_gender | 3 | 0.3578 | 1.0503 | 101.69 | — |
| with_gender | 3 | 0.2595 | 1.3574 | 66.77 | 0.320 |
| without_gender | 5 | **0.4166** | **0.8746** | **125.10** | — |
| with_gender | 5 | 0.3041 | 1.1672 | 68.96 | 0.685 |

- Thêm `gender_male`: silhouette **rơi từ 0.4166 xuống 0.3041** (k=5), cả 3 metric đều xấu đi.
- ARI 0.320 (k=3) nghĩa là cách gán nhãn gần như hoàn toàn khác → cụm bị chia theo giới tính thay vì theo hành vi chi tiêu.
- **Kết luận có số liệu:** giữ 3 feature chính; gender chỉ dùng mô tả.

**Độ nhạy RobustScaler** (K-Means k=5): silhouette 0.4150 vs 0.4166 của Standard — chênh 0.0016, không đổi kết luận. Nhờ vậy tự tin: outlier nhẹ không bóp méo cụm.

**Log:** 8 dòng (`clean_customers`, `standard_scaler`, 5×`kmeans` độ nhạy, các sự kiện). Sản phẩm: 3 CSV processed + `scaler_standard.joblib`.

### 8.3 Notebook 03 — K-Means (`03_kmeans.ipynb`)

**Mục tiêu:** tìm số cụm k hợp lý bằng số liệu (không mặc định k=5), mô tả từng phân khúc bằng ngôn ngữ kinh doanh.

**Bảng 5** (`table05_chon_k_kmeans.csv`) — đủ 9 giá trị k:

| k | inertia | silhouette | davies_bouldin | calinski_harabasz | min_cluster_pct | runtime_sec |
|---|---|---|---|---|---|---|
| 2 | 389.39 | 0.3355 | 1.2607 | 107.10 | 48.5 | 0.090 |
| 3 | 295.21 | 0.3578 | 1.0503 | 101.69 | 20.5 | 0.015 |
| 4 | 205.23 | 0.4040 | 0.9308 | 125.68 | 19.0 | 0.014 |
| 5 | 168.25 | 0.4166 | 0.8746 | 125.10 | 10.0 | 0.014 |
| **6** | **133.87** | **0.4284** | 0.8254 | **135.10** | 10.5 | 0.015 |
| 7 | 117.01 | 0.4172 | **0.7935** | 132.77 | 10.0 | 0.015 |
| 8 | 103.87 | 0.4082 | 0.8918 | 131.00 | 7.5 | 0.016 |
| 9 | 93.09 | 0.4177 | 0.8198 | 130.00 | **4.5** ❌ | 0.018 |
| 10 | 82.39 | 0.4066 | 0.8678 | 132.64 | **3.5** ❌ | 0.018 |

- Cột `min_cluster_pct` là **van an toàn nghiệp vụ**: k=9 và k=10 tạo ra cụm nhỏ hơn 5% dữ liệu (chỉ 9–7 khách) — quá mỏng để xây chiến lược → bị loại khỏi shortlist dù silhouette không tệ.
- Trong các k hợp lệ: k=6 **đứng đầu silhouette (0.4284)**, đứng đầu CH (135.10), DBI gần tốt nhất (0.8254 so với 0.7935 của k=7 — chênh nhỏ).
- Elbow (Hình 8): inertia giảm mạnh 389→134 (k=2→6), sau đó giảm chậm 134→82 (k=6→10) — "gập" đúng quanh k=5–6.
- **Chọn k=6**, không phải k=5 "nổi tiếng": k=5 thua k=6 ở silhouette, CH và inertia elbow.

**Bốn hình:**

- `fig08_phuong_phap_elbow.png` — đường inertia theo k, mỗi điểm ghi số inertia; gập tại k≈5–6.
- `fig09_cac_metric_theo_k.png` — 3 subplot silhouette/DBI/CH; đọc cả 3 cùng lúc: k=6 tốt ở 2/3, sát nhất ở DBI.
- `fig10_cum_kmeans.png` — scatter thu nhập × chi tiêu, màu theo 6 cụm, ❌ đen là centroid (đã inverse_transform về đơn vị gốc k$). Chú ý: clustering chạy 3 chiều — hình chỉ là **phép chiếu 2D**, cụm 0/1 trông chồng nhau vì tách nhau ở trục tuổi.
- `fig11_heatmap_ho_so_cum.png` — mean của từng cụm quy z-score so với trung bình chung: ô đỏ = trên trung bình, xanh = dưới; đọc nhanh đặc trưng nào "định nghĩa" cụm nào.

**Bảng 6** (`table06_ho_so_cum.csv`) — hồ sơ 6 phân khúc (đơn vị gốc):

| Cụm | n (%) | Tuổi TB | Thu nhập TB | Chi tiêu TB | % nam | Tên phân khúc |
|---|---|---|---|---|---|---|
| 0 | 45 (22.5%) | 56.3 | 54.3 | 49.1 | 42.2 | thu nhập trung bình / chi tiêu trung bình / lớn tuổi |
| 1 | 39 (19.5%) | 26.8 | 57.1 | 48.1 | 35.9 | thu nhập trung bình / chi tiêu trung bình / trẻ |
| 2 | 33 (16.5%) | 41.9 | 88.9 | 17.0 | 57.6 | thu nhập cao / chi tiêu thấp / trung niên |
| 3 | 39 (19.5%) | 32.7 | 86.5 | 82.1 | 46.2 | thu nhập cao / chi tiêu cao / trẻ |
| 4 | 23 (11.5%) | 25.0 | 25.3 | 77.6 | 43.5 | thu nhập thấp / chi tiêu cao / trẻ |
| 5 | 21 (10.5%) | 45.5 | 26.3 | 19.4 | 38.1 | thu nhập thấp / chi tiêu thấp / trung niên |

Tên sinh tự động: mức thu nhập/chi tiêu so với **tercile giữa các cụm** (thấp/trung bình/cao — tránh 3 cụm trùng tên như khi dùng median), tuổi: trẻ <35, trung niên 35–50, lớn tuổi ≥50. Ý nghĩa & hành động:

- **Cụm 3 — "VIP trẻ"** (86.5 k$, chi 82.1): nhóm mục tiêu loyalty cao cấp; giữ chân bằng quyền lợi cá nhân hóa.
- **Cụm 2 — "tiềm năng tiết kiệm"** (88.9 k$ nhưng chi 17.0): có tiền, chưa chi → gợi ý đúng sản phẩm, không nên giảm giá vô tội vạ.
- **Cụm 4 — "trẻ chi tiêu mạnh"** (25.3 k$, chi 77.6): nhạy cảm giá, phù hợp voucher/trả góp; rủi ro tín dụng cần kiểm soát.
- **Cụm 0 — "trung niên tầng trung"** (56 tuổi): ưu tiên gói gia đình/sức khỏe, kênh offline.
- **Cụm 1 — "trẻ tầng trung"**: chuyển đổi số, app/thẻ tích điểm.
- **Cụm 5 — "thu nhập và chi tiêu thấp"**: kênh giá rẻ, tự động hóa để giảm chi phí phục vụ.

Tổng size = 200 (assert trong notebook) — không mất ai.

**Độ ổn định:** chạy lại với 10 seed khác nhau (0–9 — cố tình khác 42 để thử độ nhạy): **ARI trung bình 0.9923, min 0.9876** → K-Means k=6 gần như cho cùng phân khúc bất kể seed. Đây là căn cứ quan trọng khi đề xuất triển khai.

**Sản phẩm:** `kmeans_k6.joblib` (model), `nhan_kmeans.csv` (customer_id + cluster — dùng chung cho ARI của notebook 04/06).

**Log:** 13 dòng (9 quét k + choose_k + kmeans_final + kmeans_stability).

### 8.4 Notebook 04 — Hierarchical & DBSCAN (`04_hierarchical_dbscan.ipynb`)

**Mục tiêu:** so K-Means với hai họ thuật toán khác và kiểm tra xem cấu trúc cụm có "thật" không (hai cách tiếp cận khác nhau phải nhìn thấy cùng cấu trúc).

**Bảng 7** (`table07_so_sanh_phan_cap.csv`) — 27 dòng (3 linkage × k=2..10). Điểm nhấn:

| linkage | k tốt nhất | silhouette tại đó | Nhận xét |
|---|---|---|---|
| **ward** | **6** | **0.4201** | Tốt nhất toàn bảng; DBI 0.8521 |
| complete | 5 | 0.4000 | Tốt thứ hai |
| average | 5 | 0.4096 | Sát complete |

- Ward thắng ở mọi k trong vùng 4–6 → dữ liệu có cụm dạng "khối" đồng nhất phương sai (đúng giả định Ward).
- **Ward k=6 ≈ K-Means k=6** (0.4201 vs 0.4284) — hai cách tiếp cận hoàn toàn khác nhau converge cùng cấu trúc, tín hiệu rất tốt.
- Cột `runtime_sec` ~0.001s: hierarchical trên 200 điểm gần như tức thời.

**Hình 12** (`fig12_dendrogram.png`): dendrogram Ward cắt 30 lần gộp cuối; đường đỏ = mức cắt lấy 6 cụm. Đọc: 3 nhánh lớn tách ở khoảng cách cao (nhóm thu nhập thấp / trung bình / cao), mỗi nhánh lại tách nhỏ ở khoảng cách thấp (theo tuổi/chi tiêu) — cấu trúc phân cấp có thật, không phải "bóp" k=6.

**Hình 13** (`fig13_cum_phan_cap.png`): cụm Ward k=6 trên hình chiếu — trông rất giống Hình 10 của K-Means.

**Hình 14** (`fig14_k_distance.png`): khoảng cách tới láng giềng thứ 6, sắp tăng dần. Số liệu: 50% điểm ≤ 0.52, 95% điểm ≤ 1.07 → "gối" quanh 0.5–0.8, gợi ý eps ban đầu.

**Bảng 8** (`table08_luoi_dbscan.csv`) — 84 cấu hình (eps 0.30→1.30 bước 0.05 × min_samples {4,6,8,10}). Thống kê:

- 31/84 cấu hình cho ≥ 2 cụm; chỉ **13** cấu hình giữ nhiễu ≤ 30%; **6** cấu hình nằm trong dải mục tiêu 5–20% nhiễu và ≥ 3 cụm.
- **Bẫy silhouette cao:** cấu hình tốt nhất bảng theo silhouette là eps=0.35/ms=8 với **0.7970** — nhưng **87.5% dữ liệu bị coi là nhiễu** (chỉ còn 25 điểm thành 2 cụm)! Đó là lý do quy tắc chọn ưu tiên **nhiễu 5–20%** trước, silhouette sau: DBSCAN "đẹp số liệu" bằng cách đuổi gần hết điểm ra ngoài là vô dụng nghiệp vụ.
- **Cấu hình chọn: eps=0.5, min_samples=4** → **8 cụm, 19.5% nhiễu, silhouette 0.2815** (chỉ tính 161 điểm non-noise), CH 35.19.

**Hình 15** (`fig15_cum_dbscan.png`): 8 cụm + 39 điểm nhiễu (× xám) — DBSCAN cắt vùng dày đặc thành nhiều cụm nhỏ và "tách" các khách hàng lạ ra ngoài.

**Đồng thuận với K-Means:**

- ARI (Hierarchical Ward k=6 vs K-Means k=6) = **0.8914** — gần như cùng quan điểm.
- ARI (DBSCAN non-noise vs K-Means) = **0.6046** — DBSCAN chia nhỏ hơn (8 cụm) ở vùng rìa; chính là giá trị "khám phá" của nó.

**Log:** 115 dòng (27 hierarchical + 84 dbscan + 2 final + 2 ari). **Lưu ý đọc lại caveat:** mọi silhouette của DBSCAN tính trên non-noise → không đặt cạnh silhouette K-Means mà không chú thích.

### 8.5 Notebook 05 — Phân đoạn ảnh (`05_image_segmentation.ipynb`)

**Mục tiêu:** chứng minh bản cài K-Means từ đầu (không dùng sklearn cho lõi) đúng 4 bước của đề và hoạt động trên dữ liệu thật (ảnh).

**Ảnh:** `data/raw/segmentation_image.jpg` — Lorem Picsum id/237 (ảnh Unsplash, license miễn phí), 800×600, resize về 400×300 = **120.000 pixel × 3 kênh**, RGB float32 [0,1].

**Self-check trước khi chạy thật** (6 pixel, k=2 — như yêu cầu tự kiểm của đề): assert số nhãn = 2, inertia không tăng, ảnh phân đoạn cùng shape. Inertia history in ra: `[2.3, 1.38, 1.38]` — giảm rồi đứng → hội tụ đúng cơ chế.

**Bảng 9** (`table09_phan_doan_anh_theo_k.csv`) — quét k = {2,3,5,8,10}:

| k | Inertia tự cài | Inertia sklearn | Sil tự cài | Sil sklearn | Vòng lặp tự cài | T (s) tự cài | T (s) sklearn |
|---|---|---|---|---|---|---|---|
| 2 | 4628.6 | 4628.6 | **0.6904** | **0.6904** | 11 | 0.11 | 0.16 |
| 3 | 2040.6 | 2040.9 | 0.6374 | 0.6375 | 19 | 0.26 | 0.18 |
| 5 | 789.8 | 789.8 | 0.5855 | 0.5854 | 40 | 0.73 | 0.30 |
| 8 | 349.4 | 349.5 | 0.5359 | 0.5322 | 55 | 1.48 | 0.53 |
| 10 | 242.6 | 241.9 | 0.5092 | 0.5080 | **100** ⚠️ | 3.26 | 0.64 |

- Inertia hai bản cài **trùng khớp** (chênh ≤ 0.03% mọi k) → bản tự cài đúng bản chất thuật toán.
- Silhouette **giảm khi k tăng** (0.69 → 0.51): với ảnh, ít màu hơn = các "cụm màu" tách bạch hơn. Theo quy tắc silhouette mẫu 5000 điểm, **k=2 được chọn** cho Hình 16.
- ⚠️ k=10 **chạm trần 100 vòng** (max_iter): khởi tạo ngẫu nhiên + k lớn hội tụ chậm — ghi nhận trung thực thay vì giấu; khắc phục bằng tăng `max_iter` hoặc init k-means++.
- Tự cài chậm hơn sklearn 2–5 lần (sklearn tối ưu C + k-means++) — chấp nhận được ở 120k pixel.

**Hình 16** (`fig16_anh_goc_vs_phan_doan.png`): ảnh gốc cạnh ảnh phân đoạn k=2 — tách bạch đối tượng (chó) khỏi nền thành 2 gam màu.
**Hình 17** (`fig17_anh_phan_doan_theo_k.png`): lưới 6 ô (gốc + k=2,3,5,8,10) — k càng lớn chi tiết màu càng nhiều, dần từ "poster hóa" về gần ảnh gốc; minh họa trực quan vai trò của k.

**Log:** 12 dòng (load_image + 5 scratch + 5 sklearn + final).

### 8.6 Notebook 06 — K-Medoids & bảng so sánh chung (`06_kmedoids.ipynb`)

**Câu chuyện cài đặt (quan trọng, đề yêu cầu thử K-Medoids):**

- `scikit-learn-extra` 0.3.0 trên PyPI chỉ phát hành **wheel tới cp311**; Python 3.13.5 phải **build từ sdist** — đã build thành công (máy có MSVC, Cython compile OK) và cài vào `.venv`.
- Python ≥ 3.12 đã xóa module `distutils` → import `sklearn_extra` lỗi `ModuleNotFoundError`. Sửa tận gốc bằng `setuptools>=68` trong `requirements.txt` (setuptools cung cấp shim `distutils`).
- Kết quả: `engine = "sklearn-extra"` trong log (không phải fallback). Nếu máy khác build lỗi, `src/kmedoids.py` tự dùng PAM tự viết (BUILD + SWAP, seed 42) — engine luôn được ghi rõ để ai đọc log cũng biết kết quả đến từ đâu.

**Bảng 10** (`table10_so_sanh_kmedoids.csv`) — k=2..10:

| k | silhouette | davies_bouldin | calinski_harabasz | medoid_distance_sum | runtime_sec |
|---|---|---|---|---|---|
| 2 | 0.3161 | 1.3072 | 97.96 | 261.54 | 0.005 |
| 3 | 0.3588 | 1.0485 | 101.66 | 220.78 | 0.008 |
| 4 | 0.4004 | 0.9422 | 124.42 | 187.61 | 0.011 |
| 5 | 0.3667 | 1.0218 | 113.71 | 172.02 | 0.013 |
| 6 | 0.3795 | 0.9460 | 118.80 | 152.10 | 0.022 |
| 7 | 0.4137 | 0.7861 | 131.39 | 138.91 | 0.019 |
| **8** | **0.4222** | **0.7885** | 126.67 | 132.00 | 0.038 |
| 9 | 0.3902 | 0.8634 | 123.35 | 125.15 | 0.047 |
| 10 | 0.3805 | 0.8954 | 126.31 | 119.85 | 0.049 |

- Silhouette **và** DBI cùng chỉ **k=8** là tốt nhất cho K-Medoids.
- Tại **cùng k=6** với K-Means: 0.3795 vs 0.4284; **ARI = 0.7084** — đồng thuận ~71%, K-Medoids "cắt" ranh giới theo điểm dữ liệu thật nên khác K-Means một phần.
- `medoid_distance_sum` = **tổng khoảng cách** (không bình phương) tới medoid — tuyệt đối không đặt cạnh inertia của K-Means để so (khác bản chất). Chỉ dùng so K-Medoids với K-Medoids (luôn giảm khi k tăng).
- Runtime 0.005–0.049s: PAM vẫn rất rẻ ở n=200, nhưng cẩn thận khi n lớn (O(k·n²)/vòng swap).

**Hình 19** (`fig19_chon_k_kmedoids.png`): silhouette + tổng khoảng cách theo k (engine ghi ngay trên tiêu đề).
**Hình 20** (`fig20_so_sanh_kmeans_kmedoids.png`): hai đường silhouette K-Means vs K-Medoids theo k + đường dọc k=6.

**Medoid = khách hàng thật** (bảng trong notebook, k=8, đơn vị gốc) — giá trị lớn nhất của K-Medoids: mỗi cụm có một "người đại diện" có thật, ví dụ cụm thu nhập cao/chi tiêu cao có medoid là khách hàng **#176 — 30 tuổi, thu nhập 88 k$, chi tiêu 86 điểm**.

**Bảng 11** (`table11_so_sanh_cuoi_cung.csv`) — tổng hợp cấu hình tốt nhất của 4 thuật toán (ghép tự Bảng 5/7/8/10 — xem mục 9). **Hình 21** (`fig21_so_sanh_thuat_toan.png`): cột silhouette 4 thuật toán, ghi số trên đầu cột.

**Log:** 15 dòng (engine_probe + 9 kmedoids + ari + medoid_profile + final_comparison).

---

## 9. So sánh 4 thuật toán & khuyến nghị

**Bảng 11** — cấu hình tốt nhất của từng loại (đơn vị đã nói ở mục 3.3):

| Thuật toán | Cấu hình | Số cụm | Nhiễu (%) | Silhouette ↑ | DBI ↓ | CH ↑ | Ghi chú |
|---|---|---|---|---|---|---|---|
| **K-Means** ⭐ | k=6, n_init=10 | 6 | 0 | **0.4284** | 0.8254 | **135.10** | inertia = tổng bình phương khoảng cách |
| Hierarchical | Ward, k=6 | 6 | 0 | 0.4201 | 0.8521 | 127.99 | dễ giải thích bằng dendrogram |
| K-Medoids | PAM (sklearn-extra), k=8 | 8 | 0 | 0.4222 | **0.7885** | 126.67 | tổng khoảng cách medoid — KHÔNG so với inertia K-Means |
| DBSCAN | eps=0.5, ms=4 | 8 | 19.5 | 0.2815 ⚠️ | 0.8918 | 35.19 | silhouette chỉ tính non-noise |

**Đọc bảng này thế nào?**

- **K-Means k=6 là lựa chọn đề xuất**: silhouette + CH cao nhất, chạy nhanh, model + scaler lưu sẵn để gán nhãn khách hàng mới, 6 phân khúc đều đủ lớn (>10%) và có câu chuyện kinh doanh, độ ổn định seed ARI 0.99.
- **Hierarchical** là "bằng chứng độc lập" rằng cấu trúc 6 cụm có thật (ARI 0.8914) — dùng khi cần trình bày dendrogram với sếp/khách.
- **K-Medoids** có DBI tốt nhất và medoid là khách hàng thật (đơn vị dễ diễn giải); đổi lại silhouette tại k=6 thấp hơn và chậm hơn khi dữ liệu lớn.
- **DBSCAN** không phải để "thắng metric" — giá trị ở **19.5% điểm nhiễu**: danh sách khách hàng "không giống ai" để đội ngũ xem xét riêng. Chỉ số thấp của nó là hệ quả của phép tính trên non-noise + 8 cụm nhỏ, không phải thuật toán "tệ".

**Câu trả lời cuối cho đề bài:** phân khúc khách hàng = **K-Means k=6**; dendrogram = Hierarchical; khách hàng đại diện = medoid của K-Medoids; danh sách khách bất thường = nhiễu của DBSCAN. Bốn thuật toán, bốn vai trò khác nhau — không ai "thắng tuyệt đối".

---

## 10. Cách chạy & tái lập

### 10.1 Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# đăng ký kernel của venv (một lần) để notebook chạy đúng môi trường:
.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"
```

### 10.2 Chạy toàn bộ

```powershell
Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace `
        --ExecutePreprocessor.timeout=600 `
        --ExecutePreprocessor.kernel_name=lab3 $_.FullName
}
```

**Vì sao có cờ `--ExecutePreprocessor.kernel_name=lab3`:** mặc định Jupyter chọn kernel `python3`, và trên máy này `python3` trỏ vào **Python global** (không phải `.venv`) — lỗi chỉ phát hiện nhờ cột `package_versions` trong `runs.jsonl` ghi pandas 3.0.6 trong khi `.venv` là 3.1.1. Sau khi đăng ký kernel `lab3` (trỏ tuyệt đối vào `.venv\Scripts\python.exe`), toàn bộ notebook đã chạy lại sạch với đúng môi trường.

### 10.3 Kiểm tra hạ tầng (chạy trước khi nộp)

```powershell
python -m src.run_logger          # self-check ghi/đọc JSONL
python -m src.kmedoids            # self-check PAM + engine
python -m src.data_loader         # self-check đọc CSV + ảnh
python -c "import json,pathlib; p=pathlib.Path('outputs/logs/runs.jsonl'); rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]; print(len(rows), sorted({r['notebook'] for r in rows}))"
```

Kỳ vọng lần chạy sạch cuối: **160 dòng log**, đủ 6 notebook, 100% `status="ok"`; **20 hình** (`fig01–fig21`, thiếu 18 do bỏ optional); **12 bảng** (`table01–table11` + `nhan_kmeans.csv`); 2 model; spot-check số liệu trong báo cáo khớp CSV (đã pass: silhouette K-Means k=6 = 0.4284, Ward k=6 = 0.4201, DBSCAN eps=0.5 = 8 cụm/19.5%/0.2815, K-Medoids k=8 = 0.4222, ảnh k=2 = 0.6904).

### 10.4 Điều kiện tái lập

- `random_state=42` ở mọi bước ngẫu nhiên (khởi tạo K-Means, PAM, silhouette sample, chia ảnh…); ngoại lệ có chủ đích: bài kiểm tra ổn định chạy 10 seed 0–9 và đã ghi chú trong notebook 03.
- Thư viện đúng version như mục 4 — log `package_versions` cho phép đối chiếu mọi lúc.
- Thứ tự notebook 01 → 06 bắt buộc (phụ thuộc dữ liệu, xem mục 2).

---

## 11. Hạn chế & hướng phát triển

**Hạn chế (nói thẳng):**

1. Các scatter là **phép chiếu 2D** của không gian 3 chiều — cụm có thể trông chồng lên nhau trong hình nhưng tách nhau ở trục tuổi (vd. cụm 0 và 1).
2. Silhouette của DBSCAN tính trên non-noise; `medoid_distance_sum` khác bản chất với inertia — mọi bảng so sánh đã kèm caveat, nhưng người đọc vội vẫn có thể so sai.
3. K=10 ở phần ảnh chạm trần `max_iter=100` (khởi tạo ngẫu nhiên hội tụ chậm) — bản tự cài chưa có k-means++.
4. Dataset 200 điểm: PAM/DBSCAN đều nhanh; với n lớn PAM O(k·n²) sẽ chậm — khi đó nên dùng k-medoids dạng variation (CLARA) hoặc K-Means.
5. Silhouette trung bình toàn cục của dữ liệu chỉ ~0.43 (cụm thực tế chồng lấn) — đây là đặc tính dữ liệu, không phải lỗi cài đặt; đã giảm kỳ vọng bằng cách kết hợp nhiều metric + diễn giải nghiệp vụ.
6. Repo chưa init git nên `git_commit=null` trong log.

**Hướng phát triển:**

1. Thêm init k-means++ cho bản tự cài (số `fig18` còn trống sẵn cho phần màu HSV/LAB).
2. Thử GMM (Gaussian Mixture) cho cụm mềm; so thêm với K-Prototypes nếu giữ gender dạng category.
3. Đưa pipeline thành API: khách hàng mới → transform bằng `scaler_standard.joblib` → `kmeans_k6.joblib` dự đoán phân khúc.
4. Phân tích RFM nếu có dữ liệu giao dịch theo thời gian; hiện chỉ có snapshot.
5. Giữ nguyên nhánh PAM fallback như "máy dự phòng" — engine luôn được log nên kết quả luôn truy được nguồn.

---

## 12. Phụ lục

### 12.1 Phân công (7 thành viên)

| Mã | Vai trò | Sở hữu chính |
|---|---|---|
| TV1 | Data & EDA | dataset, `config.py`, `data_loader.py`, notebook 01 |
| TV2 | Preprocessing | `preprocessing.py`, notebook 02, scaler, 3 CSV processed |
| TV3 | K-Means | `kmeans.py`, `evaluation.py`, notebook 03 |
| TV4 | Hierarchical & DBSCAN | `hierarchical_dbscan.py`, notebook 04 |
| TV5 | Image segmentation | `image_segmentation.py`, notebook 05, ảnh |
| TV6 | Report & QA | gộp báo cáo, Bảng 11, `fig21`, README |
| TV7 | Run log & K-Medoids | `run_logger.py`, `kmedoids.py`, notebook 06, kernelspec |

Review chéo theo vòng TV1→TV2→…→TV7→TV1; người kế tiếp nhận backup khi ai đó vắng.

### 12.2 Quy ước đặt tên

- Figure/bảng: `fig<n>_<ten>.png` / `table<n>_<ten>.csv` — tiếng Việt **không dấu**, đánh số theo thứ tự xuất hiện trong báo cáo; phần optional bị bỏ vẫn **giữ số** (fig18 trống do bỏ HSV).
- Tiêu đề **trong** hình + caption: tiếng Việt **có dấu** (font DejaVu hỗ trợ đầy đủ).
- Tên cột kỹ thuật trong CSV: tiếng Anh (`silhouette`, `min_cluster_pct`…) để code khớp tuyệt đối.

### 12.3 Các lỗi đã gặp & cách xử lý (bài học thực chiến)

| Lỗi | Triệu chứng | Nguyên nhân | Cách sửa tận gốc |
|---|---|---|---|
| `cv2.imread` trả None | Notebook 05 chết `FileNotFoundError` dù file có thật | Đường dẫn tuyệt đối chứa **dấu tiếng Việt** ("Chuyên Ngành") — fopen ANSI của OpenCV không mã hóa được | Đọc bytes bằng `np.fromfile` rồi `cv2.imdecode`; ghi ảnh bằng `cv2.imencode(...).tofile()` |
| `ModuleNotFoundError: distutils` | Import `sklearn_extra` chết dù wheel build xong | Python ≥ 3.12 xóa `distutils`; `sklearn_extra/_commonnn.py` import `LooseVersion` | Thêm `setuptools>=68` vào `requirements.txt` (setuptools nạp shim distutils) |
| Assert "inertia không tăng" fail | Notebook 05 chết ở k=3, lệch +0.00012 | Cộng dồn 120k số float32 làm tròn sai số khi đã hội tụ | Dùng dung sai **tương đối** `1e-4 × (1+|inertia|)` — không đổi thuật toán |
| Notebook chạy nhầm môi trường | `package_versions` trong log = pandas 3.0.6 khác `.venv` (3.1.1) | Kernel `python3` của Jupyter trỏ vào Python global | Đăng ký kernelspec `lab3` từ `.venv` + chạy nbconvert với `--ExecutePreprocessor.kernel_name=lab3` |

Bốn lỗi trên đều được phát hiện nhờ **run log + self-check** — đúng mục đích của hạ tầng tái lập mà nhóm xây ngay từ ngày 1.

### 12.4 Lịch sử phiên bản kế hoạch

| Ngày | Bản | Nội dung |
|---|---|---|
| 18/11/2026 | 1.0 | Kế hoạch khởi tạo (6 người, K-Medoids optional) |
| 18/11/2026 | 1.1 | 7 người; thêm TV7 (run log + K-Medoids); JSON log; K-Medoids bắt buộc thử |
| 19/11/2026 | 1.2 | Tên file/ghi chú tiếng Việt; scikit-learn-extra cài thật; hoàn thiện toàn bộ dự án |
| 23/11/2026 | — | Sửa kernel `lab3`, chạy lại sạch toàn bộ, tài liệu tổng quan này |

---

*Hết tài liệu. Mọi câu hỏi "con số này ở đâu ra?" — tra `outputs/tables/` và `outputs/logs/runs.jsonl`; câu hỏi "cái này chạy thế nào?" — tra notebook tương ứng và mục 10.*

