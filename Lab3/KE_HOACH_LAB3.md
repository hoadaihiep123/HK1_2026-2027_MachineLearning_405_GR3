# KẾ HOẠCH THỰC HIỆN LAB 3
## Phân khúc khách hàng & Phân đoạn ảnh bằng K-Means

**Nhóm:** 7 thành viên  
**Thời gian:** 7 ngày làm việc (ngày 7 là buffer)  
**Nguồn đề:** `ML_Chapter3_new.pdf`, trang 30–31 (Practice Exercise 3 và Practice Exercise 3 – additional)  
**Ngày lập:** 18/11/2026  
**Trạng thái:** Bản 1.1 — chờ nhóm điền tên/MSSV và xác nhận dữ liệu thực tế

> **Bản 1.1 (18/11/2026):** mở rộng lên 7 thành viên; thêm **TV7** phụ trách **JSON run log** và **K-Medoids**; K-Medoids chuyển từ optional sang **bắt buộc thử** (`scikit-learn-extra`, fallback PAM).

> **Cách dùng:** Mỗi thành viên đọc mục 4 (phân công) và mục 6 (work package của mình). Tick `[ ]` khi hoàn thành. Không sửa file của người khác; mọi thay đổi phạm vi ghi vào mục 13.

---

## 0. Tóm tắt

Lab 3 gồm hai bài độc lập nhưng cùng chủ đề clustering:

1. **Customer segmentation (bắt buộc):** dùng bộ dữ liệu Mall Customers, khám phá dữ liệu, chuẩn hóa, chạy **K-Means + Hierarchical + DBSCAN + K-Medoids**, đánh giá bằng silhouette/DBI/CH, chọn số cụm và mô tả các chân dung khách hàng.
2. **Image segmentation (bắt buộc):** chọn một ảnh, resize, flatten pixel, **tự cài K-Means from scratch** đúng 4 bước đề bài, so sánh với `sklearn.cluster.KMeans`, xuất ảnh gốc và ảnh phân đoạn cạnh nhau.

**Sản phẩm cuối:** repo chạy được từ đầu đến cuối, `reports/BAO_CAO_LAB3.md` có số liệu thật, `README.md` hướng dẫn chạy, `requirements.txt`.

**Nguyên tắc chung:**
- Một người sở hữu một file/notebook; review chéo theo vòng (mục 4).
- Mọi con số trong báo cáo lấy từ `outputs/tables/*.csv`, không gõ tay.
- Mỗi lần chạy mô hình ghi **một dòng JSON** vào `outputs/logs/runs.jsonl` (schema ở mục 7.1).
- `random_state=42` cho mọi bước có randomness.
- Không dùng đường dẫn tuyệt đối (repo nằm trong thư mục có dấu tiếng Việt).
- Quyết định bằng metric **và** khả năng diễn giải, không chỉ nhìn silhouette.

### Quick start ngày 1

1. TV1 tạo skeleton, copy PDF, tải dataset, chốt `src/config.py`.
2. Cả nhóm đọc mục 3 (data contract) và mục 7 (interface code).
3. Mỗi TV tạo branch theo mục 12, bắt đầu work package của mình.

---

## 1. Yêu cầu gốc & cách đáp ứng

| Yêu cầu trong đề | Work package | Minh chứng |
|---|---|---|
| Data exploration: missing, outliers, distributions | TV1 | `notebooks/01_EDA.ipynb`, `table01`, `table02` |
| Visualize scatter plots / histograms | TV1 | `fig01`–`fig06` |
| Feature scaling: age, annual income, spending score | TV2 | `notebooks/02_preprocessing.ipynb`, `customers_scaled.csv` |
| Choose clustering algorithm; experiment parameters | TV3, TV4 | `notebooks/03_kmeans.ipynb`, `notebooks/04_hierarchical_dbscan.ipynb` |
| Evaluate with silhouette coefficient | TV3, TV4, TV7 | `table05`, `table07`, `table08`, `table10`, `table11` |
| Visualize clusters / dendrogram | TV3, TV4 | `fig08`–`fig15` |
| Thử K-Medoids (đề gợi ý) | TV7 | `notebooks/06_kmedoids.ipynb`, `table10`, `fig19`–`fig20` |
| Ghi log mọi lần chạy bằng JSON | TV7 | `src/run_logger.py`, `outputs/logs/runs.jsonl` |
| Image: load, convert color space | TV5 | `notebooks/05_image_segmentation.ipynb` |
| Image: resize, flatten to 2D pixels | TV5 | `src/image_segmentation.py` |
| Image: init K centroids, assign, update, repeat to convergence | TV5 | `kmeans_from_scratch()` + `inertia_history` |
| Image: replace pixels by centroid, reshape | TV5 | `segment_image()` |
| Image: original vs segmented side-by-side | TV5 | `fig16`, `fig17` |
| Report + reproducibility | TV6 + TV7 + cả nhóm | `reports/BAO_CAO_LAB3.md`, `README.md` |

**Ghi chú về thuật toán:**
- Đề ghi "e.g., K-means, K-medoids, DBSCAN, Hierarchical" — không bắt buộc chạy tất cả.
- Nhóm chọn **4 thuật toán**: K-Means, Hierarchical (Ward + so sánh linkage), DBSCAN, K-Medoids.
- **K-Medoids là bắt buộc thử.** Ưu tiên `scikit-learn-extra`; nếu không cài/import được thì dùng **PAM fallback** trong `src/kmedoids.py`. Báo cáo ghi rõ engine đã dùng (`sklearn-extra` hay `pam-fallback`) và lỗi cài đặt (nếu có).
- Bằng chứng đã kiểm tra ngày 18/11/2026: PyPI `scikit-learn-extra` 0.3.0 chỉ phát hành wheel tới **cp311**; Python 3.13.5 phải build từ sdist (cần Cython + MSVC) nên khả năng cao sẽ fail → fallback PAM là đường chính, không phải phương án dự phòng hiếm dùng.

---

## 2. Cấu trúc thư mục mục tiêu

Tham khảo cấu trúc LAB1, rút gọn `outputs/` (không tách thêm `results/`) và tách `reports/sections/` để tránh conflict khi 7 người cùng viết.

```text
Lab3/
├── data/
│   ├── raw/
│   │   ├── Mall_Customers.csv              # TV1 tải về, giữ nguyên
│   │   └── segmentation_image.jpg          # TV5 chọn ảnh
│   └── processed/
│       ├── customers_clean.csv             # TV2
│       ├── customers_scaled.csv            # TV2
│       └── customers_scaled_with_gender.csv # TV2 (sensitivity)
├── notebooks/
│   ├── 01_EDA.ipynb                        # TV1
│   ├── 02_preprocessing.ipynb              # TV2
│   ├── 03_kmeans.ipynb                     # TV3
│   ├── 04_hierarchical_dbscan.ipynb        # TV4
│   ├── 05_image_segmentation.ipynb         # TV5
│   └── 06_kmedoids.ipynb                   # TV7
├── src/
│   ├── __init__.py
│   ├── config.py                           # TV1 — paths + constants
│   ├── data_loader.py                      # TV1
│   ├── preprocessing.py                    # TV2
│   ├── evaluation.py                       # TV3 — metrics dùng chung
│   ├── kmeans.py                           # TV3
│   ├── hierarchical_dbscan.py              # TV4
│   ├── image_segmentation.py               # TV5
│   ├── kmedoids.py                         # TV7 — sklearn-extra + PAM fallback
│   └── run_logger.py                       # TV7 — JSON run log
├── outputs/
│   ├── figures/                            # fig01..fig21
│   ├── tables/                             # table01..table11
│   ├── models/                             # scaler, kmeans .joblib
│   └── logs/
│       ├── runs.jsonl                      # TV7 — append-only, 1 dòng/lần chạy
│       └── README.md                       # TV7 — schema + ví dụ
├── reports/
│   ├── BAO_CAO_LAB3.md                     # TV6 merge
│   └── sections/
│       ├── 01_intro_data.md                # TV1
│       ├── 02_preprocessing.md             # TV2
│       ├── 03_kmeans.md                    # TV3
│       ├── 04_hier_dbscan.md               # TV4
│       ├── 05_image.md                     # TV5
│       ├── 06_kmedoids.md                  # TV7
│       └── 07_conclusion.md                # TV6
├── Task/
│   ├── ML_Chapter3_new.pdf                 # TV1 copy đề gốc
│   └── Lab3_descript.md                    # TV1 tóm tắt đề
├── README.md
├── requirements.txt
├── .gitignore
└── KE_HOACH_LAB3.md                        # file này
```

**Quy ước tên file:**
- Figure đánh số theo thứ tự xuất hiện trong báo cáo: `fig01_...png` → `fig21_...png`. Nếu bỏ phần optional thì **giữ số**, không đánh lại, để tránh broken reference.
- Table: `table01_...csv` → `table11_...csv`.
- **Tên file tiếng Việt không dấu** (vd. `fig10_cum_kmeans.png`, `table06_ho_so_cum.csv`) — an toàn khi zip/chia sẻ; **tiêu đề trong hình và ghi chú tiếng Việt có dấu** (font DejaVu của matplotlib hỗ trợ đủ tiếng Việt); caption trong báo cáo tiếng Việt.
- Tên cột kỹ thuật trong CSV (silhouette, davies_bouldin, k...) giữ tiếng Anh để code khớp; báo cáo diễn giải bằng tiếng Việt.

**`requirements.txt` tối thiểu:**

```text
pandas>=2.0
numpy>=1.26
scikit-learn>=1.3
scipy>=1.11
matplotlib>=3.7
seaborn>=0.13
opencv-python>=4.9
Pillow>=10.0
joblib>=1.3
notebook>=7
ipykernel>=6.29
# Optional: K-Medoids. Wheel chỉ có tới cp311 nên trên Python 3.13 sẽ bị bỏ qua.
scikit-learn-extra>=0.3.0; python_version < "3.13"
```

Nếu pip không resolve được trên Python 3.13, nâng version của package lỗi; ghi lại version thực tế đã cài trong README. TV7 thử cài `scikit-learn-extra` thủ công một lần và ghi kết quả (version hoặc lỗi build) vào `reports/sections/06_kmedoids.md`.

---

## 3. Dữ liệu & data contract

### 3.1 Customer dataset

**Nguồn chuẩn của bài:** Mall Customer Segmentation Data (Kaggle)  
`https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python`

- File: `Mall_Customers.csv`
- Kích thước: **200 dòng × 5 cột**
- Cột gốc (file Kaggle đã tải ngày 18/11/2026): `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`
- Một số mirror dùng `Genre` thay cho `Gender`; `load_customers()` map cả hai về `gender`.

Nếu giảng viên phát dataset khác: giữ nguyên pipeline, cập nhật data contract và chạy lại EDA; không hardcode tên cột trong code.

**Chuẩn hóa tên cột:**

| Cột gốc | Cột chuẩn | Kiểu | Miền giá trị tham khảo | Ghi chú |
|---|---|---|---|---|
| `CustomerID` | `customer_id` | int | 1–200 | ID, không dùng làm feature |
| `Gender` (`Genre` ở mirror) | `gender` | category | Female / Male | Chỉ dùng profiling + sensitivity |
| `Age` | `age` | int | 18–70 | Feature chính |
| `Annual Income (k$)` | `annual_income` | float | 15–137 | Đơn vị **k$**, feature chính |
| `Spending Score (1-100)` | `spending_score` | int | 1–99 | Feature chính |

**Feature chính cho clustering:** `age`, `annual_income`, `spending_score`.

**Vì sao không đưa `gender` vào cụm chính:**
- `gender` là biến nhị phân; sau khi scale, khoảng cách Euclid sẽ cho nó trọng số ngang với 3 biến liên tục, dễ làm cụm bị chia theo giới tính một cách máy móc.
- Dùng `gender` để **mô tả** tỷ lệ nam/nữ trong từng cụm và chạy **sensitivity analysis** (có/không có gender) ở TV2/TV3.
- Nếu kết quả có gender tốt hơn rõ rệt, ghi thành phát hiện trong báo cáo; không âm thầm đổi feature set.

**Quy tắc dữ liệu:**
- `data/raw/` là **bất biến**; mọi file dẫn xuất ghi vào `data/processed/`.
- Missing: kỳ vọng 0. Nếu có, impute median và ghi log số dòng.
- Duplicate: kiểm tra theo `customer_id`; chỉ xóa duplicate toàn dòng, ghi log.
- Outlier: phát hiện bằng IQR và z-score; **giữ lại** mặc định, chạy sensitivity với RobustScaler/winsorize 1%–99%. Không xóa outlier chỉ để silhouette đẹp hơn.
- Gender encoding: TV2 tạo `gender_male` (0/1) **chỉ cho sensitivity**; không đưa vào ma trận feature chính.
- Scaling: `StandardScaler` là chính; `RobustScaler` là sensitivity. Bài này **không có train/test split** vì clustering không có nhãn; scaler fit trên toàn bộ 200 điểm để mô tả cụm. Nếu triển khai cho khách hàng mới, phải fit scaler trên tập huấn luyện và lưu lại.

### 3.2 Image dataset

- TV5 tự chọn ảnh: ảnh tự chụp hoặc ảnh miễn phí bản quyền (Unsplash/Pexels).
- Lưu: `data/raw/segmentation_image.jpg`; ghi nguồn + license trong báo cáo.
- Kích thước tối thiểu 600 px cạnh dài; resize về **max side = 400 px** trước khi cluster để chạy nhanh.
- Không gian màu: **RGB là bắt buộc**; HSV/LAB là optional. Nếu làm HSV, ghi chú hue có tính vòng tròn (0° và 360° gần nhau) nên kết quả có thể kém ổn định.

### 3.3 Fixture/self-check tối thiểu

Không cần pytest cho lab này; dùng assert trong notebook hoặc một cell `self-check`:

```python
assert df.shape == (200, 5)
assert df["customer_id"].is_unique
assert X_scaled.shape == (200, 3)
assert not np.isnan(X_scaled).any()
assert len(set(labels)) == k
assert segmented.shape == image.shape
```

Kiểm tra run log (dùng chung cho mọi notebook):

```python
import json
from src.config import LOG_FILE
from src.run_logger import read_runs

lines = [l for l in LOG_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
assert lines and all(json.loads(l)["run_id"] for l in lines)
assert {"run_id", "algorithm", "status"} <= set(read_runs().columns)
```

---

## 4. Phân công tổng quan

Khối lượng tính theo **deliverable**, không theo số dòng code. Mỗi người ~2 người-ngày; TV3/TV4 nặng về thí nghiệm, TV6/TV7 nặng về tích hợp, TV1/TV2 có việc nền và hỗ trợ sau khi xong.

| Mã | Vai trò | File sở hữu chính | Bàn giao | Review chéo |
|---|---|---|---|---|
| **TV1** | Nền dữ liệu & EDA | `src/config.py`, `src/data_loader.py`, `notebooks/01_EDA.ipynb`, `README.md`, `requirements.txt`, `Task/` | Dataset, data dictionary, EDA figures/tables, README skeleton | TV2 |
| **TV2** | Tiền xử lý & scaling | `src/preprocessing.py`, `notebooks/02_preprocessing.ipynb`, `data/processed/*` | Clean/scaled CSV, scaler, outlier report, gender sensitivity | TV3 |
| **TV3** | K-Means & profiling | `src/kmeans.py`, `src/evaluation.py`, `notebooks/03_kmeans.ipynb`, `outputs/models/kmeans_*.joblib` | Chọn k, profiles, segment names, model | TV4 |
| **TV4** | Hierarchical & DBSCAN | `src/hierarchical_dbscan.py`, `notebooks/04_hierarchical_dbscan.ipynb` | Dendrogram, linkage comparison, DBSCAN tuning, noise analysis | TV5 |
| **TV5** | Image segmentation | `src/image_segmentation.py`, `notebooks/05_image_segmentation.ipynb`, `data/raw/segmentation_image.jpg` | K-Means from scratch, sklearn comparison, ảnh side-by-side | TV6 |
| **TV6** | Tích hợp, báo cáo, QA | `reports/BAO_CAO_LAB3.md`, `outputs/tables/table11_so_sanh_cuoi_cung.csv` | Báo cáo hoàn chỉnh, QA pass, README final, zip nộp | TV7 |
| **TV7** | Run log & K-Medoids | `src/run_logger.py`, `src/kmedoids.py`, `notebooks/06_kmedoids.ipynb`, `outputs/logs/*`, `outputs/tables/table10_so_sanh_kmedoids.csv` | Schema log + `runs.jsonl`, wrapper sklearn-extra/PAM, so sánh K-Medoids vs K-Means | TV1 |

**Vòng review chéo:** TV1 → TV2 → TV3 → TV4 → TV5 → TV6 → TV7 → TV1 (mỗi người review file của người kế tiếp trong vòng).  
**Backup khi vắng:** người kế tiếp trong vòng nhận work package; riêng TV6 vắng thì TV7 merge báo cáo, TV7 vắng thì TV6 giữ log.

**Cân bằng tải:** TV1/TV2 sau khi xong work package chuyển sang hỗ trợ TV3/TV4 (kiểm tra số liệu, viết caption, review); TV5/TV6/TV7 hỗ trợ QA toàn bộ. Không ai ngồi chờ.

**Điền tên nhóm:**

| Mã | Họ tên | MSSV | Email/chat | Vai trò |
|---|---|---|---|---|
| TV1 |  |  |  | Data & EDA |
| TV2 |  |  |  | Preprocessing |
| TV3 |  |  |  | K-Means |
| TV4 |  |  |  | Hierarchical & DBSCAN |
| TV5 |  |  |  | Image segmentation |
| TV6 |  |  |  | Report & QA |
| TV7 |  |  |  | Run log & K-Medoids |

---

## 5. Timeline 7 ngày

| Ngày | Track dữ liệu (TV1–TV2) | Track mô hình (TV3–TV4) | Track ảnh, log & báo cáo (TV5–TV7) | Gate |
|---|---|---|---|---|
| **1** | TV1: skeleton, copy PDF, tải data, `config.py`, README skeleton. TV2: đọc data contract, outline notebook. | TV3/TV4: đọc lý thuyết, chốt metric + ma trận thí nghiệm. | TV5: chọn ảnh, prototype resize/flatten. TV6: report skeleton + registry figure/table. TV7: chốt schema log, viết `run_logger.py` + `outputs/logs/README.md`. | **G1:** data 200×5, schema chuẩn, `config.py` chốt, `runs.jsonl` ghi/đọc được 1 dòng test |
| **2** | TV1: EDA đầy đủ. TV2: clean + scale, lưu processed CSV + scaler. | TV3: viết `evaluate_clustering`, test trên sample. TV4: viết khung hierarchical/DBSCAN. | TV5: K-Means from scratch trên mảng 6 pixel. TV6: merge section 1–2. TV7: thử cài `scikit-learn-extra`, ghi kết quả; viết `kmedoids.py` + PAM fallback + self-check. | **G2:** processed CSV + EDA figures; assert shape/no NaN; log schema pass self-check |
| **3** | TV1: hỗ trợ EDA, viết data dictionary. TV2: sensitivity RobustScaler + gender. | TV3: K-Means k=2..10. TV4: dendrogram + DBSCAN baseline. | TV5: segmentation ảnh thật, k sweep. TV6: merge draft, kiểm tra tên figure. TV7: gửi snippet `log_run` cho từng owner tự chèn; chạy K-Medoids baseline k=5. | **G3:** mỗi thuật toán có labels + metrics + ít nhất 1 figure; mỗi notebook có ≥1 dòng log |
| **4** | TV2: chốt bảng sensitivity. TV1: review figures. | TV3: chốt k, profiles, lưu model. TV4: chốt linkage/eps, noise analysis. | TV5: so sánh from-scratch vs sklearn, runtime. TV6: chốt `table11`. TV7: K-Medoids k=2..10, `table10`, `fig19`–`fig20`. | **G4:** `table11_so_sanh_cuoi_cung.csv` đủ dòng/cột (gồm K-Medoids); chọn được mô hình |
| **5** | TV1/TV2: viết section báo cáo của mình. | TV3/TV4: viết section + kiểm tra số liệu. | TV5: viết section ảnh. TV6: merge toàn bộ, sửa numbering/captions. TV7: viết section K-Medoids + log. | **G5:** draft báo cáo đầy đủ, không còn `[TODO]` |
| **6** | TV1/TV2: Restart & Run All, fix lỗi. | TV3/TV4: Restart & Run All, fix lỗi. | TV5/TV6: QA checklist, spot-check số, clean repo. TV7: QA log (parse toàn bộ JSONL, đủ notebook, đúng seed). | **G6:** clean run pass; không còn absolute path/cache; `runs.jsonl` parse 100% |
| **7** | Buffer: fix lỗi còn lại, final review. |  |  | **G7:** xuất PDF/zip, mock demo (nếu có), nộp |

**Nếu deadline dài hơn 7 ngày:** giữ nguyên thứ tự gate, giãn ngày 3–6. Không đảo thứ tự vì TV3/TV4 cần dữ liệu đã scale từ TV2.

---

## 6. Chi tiết work package

### 6.1 TV1 — Nền dữ liệu & EDA

**Mục tiêu:** mọi người có thể load dữ liệu bằng một dòng code và hiểu rõ dữ liệu trước khi mô hình hóa.

**Các bước:**
- [ ] Tạo skeleton theo mục 2; thêm `.gitignore` (`.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`).
- [ ] Copy `ML_Chapter3_new.pdf` vào `Task/`; viết `Task/Lab3_descript.md` tóm tắt đề + link nguồn.
- [ ] Tải dataset; verify `shape == (200, 5)`; lưu `data/raw/Mall_Customers.csv`.
  - Nếu có Kaggle CLI: `kaggle datasets download -d vjchoudhary7/customer-segmentation-tutorial-in-python -p data/raw --unzip`; nếu không, tải thủ công từ trang Kaggle.
- [ ] Viết `src/config.py`: `ROOT`, các thư mục, `RANDOM_STATE=42`, `MAIN_FEATURES`, `K_RANGE=range(2,11)`, `IMAGE_MAX_SIDE=400`.
- [ ] Viết `src/data_loader.py`: `load_customers()` trả DataFrame đã chuẩn hóa tên cột; `load_image()` trả RGB array.
- [ ] `notebooks/01_EDA.ipynb`: shape/dtypes/head, missing, duplicates, describe, histogram từng feature, boxplot, countplot gender, scatter income vs spending, pairplot, correlation heatmap.
- [ ] Lưu `fig01_phan_bo_dac_trung.png`, `fig02_boxplot.png`, `fig03_so_luong_gioi_tinh.png`, `fig04_thu_nhap_vs_chi_tieu.png`, `fig05_bieu_do_cap.png`, `fig06_ma_tran_tuong_quan.png`.
- [ ] Lưu `table01_tong_quan_du_lieu.csv`, `table02_outlier.csv`.
- [ ] Viết `README.md` skeleton + data dictionary.
- [ ] Viết `reports/sections/01_intro_data.md`: nguồn, mô tả, 3–5 insight từ EDA.

**Bàn giao:** dataset raw, `config.py`, `data_loader.py`, notebook 01, 6 figures, 2 tables, README skeleton, report section 1.

**Tiêu chí hoàn thành:**
- `df.shape == (200, 5)` và `df.isna().sum().sum() == 0` (hoặc bảng missing có giải thích).
- `customer_id` unique; không có duplicate toàn dòng.
- Mỗi figure có title, axis label, đơn vị; lưu đúng tên.
- EDA nêu được: phân bố income có skew/lệch, spending score phân bố thế nào, tỷ lệ gender, outlier ở đâu.

**Review chéo:** TV2 kiểm tra schema, missing/outlier, tên figure.

---

### 6.2 TV2 — Tiền xử lý & scaling

**Mục tiêu:** tạo ma trận feature sạch, scaled, dùng được cho cả 4 thuật toán; có sensitivity để bảo vệ quyết định.

**Các bước:**
- [ ] `clean_customers(df)`: nhận DataFrame đã chuẩn hóa tên cột từ `load_customers()`; strip khoảng trắng, map gender, chuẩn hóa dtype, impute missing bằng median (nếu có), xóa duplicate toàn dòng, giữ `customer_id` riêng.
- [ ] `scale_features(df, method="standard", features=MAIN_FEATURES)`: trả `(X_scaled, scaler, feature_names)`; `StandardScaler` chính, `RobustScaler` khi `method="robust"`.
- [ ] Lưu `data/processed/customers_clean.csv`, `customers_scaled.csv` (gồm `customer_id` + 3 cột scaled), `customers_scaled_with_gender.csv` (dùng `features=MAIN_FEATURES + ["gender_male"]`).
- [ ] Giữ nguyên thứ tự dòng giữa clean và scaled (hoặc merge lại theo `customer_id`) để labels của TV3 khớp profile.
- [ ] Lưu `outputs/models/scaler_standard.joblib`.
- [ ] `notebooks/02_preprocessing.ipynb`: so sánh phân bố trước/sau scale, bảng mean/std, outlier IQR/z-score, RobustScaler sensitivity, gender-inclusion matrix.
- [ ] Lưu `fig07_so_sanh_chuan_hoa.png`, `table03_tong_ket_chuan_hoa.csv`, `table04_do_nhay_gioi_tinh.csv`.
- [ ] Assert: `X_scaled.shape == (200, 3)`, `np.allclose(mean, 0, atol=1e-8)`, `np.allclose(std, 1, atol=1e-8)`, không NaN.
- [ ] Viết `reports/sections/02_preprocessing.md`.

**Interface:**
```python
def clean_customers(df: pd.DataFrame) -> pd.DataFrame: ...
def scale_features(df: pd.DataFrame, method: str = "standard", features: list[str] = MAIN_FEATURES) -> tuple[np.ndarray, object, list[str]]: ...
```

**Bàn giao:** processed CSV, scaler, notebook 02, figure/table, report section 2.

**Tiêu chí hoàn thành:**
- Người khác import `scale_features` và nhận đúng shape/không NaN.
- Bảng outlier ghi rõ số điểm ngoài IQR/z>3; quyết định giữ/xử lý có lý do.
- Sensitivity gender có kết luận rõ: có đổi cụm không, silhouette chênh bao nhiêu.
- Không có data leakage: ghi rõ clustering dùng toàn bộ 200 điểm, không có train/test.

**Review chéo:** TV1 kiểm tra lại missing/outlier và tính tái lập.

---

### 6.3 TV3 — K-Means & profiling

**Mục tiêu:** tìm k hợp lý, mô tả cụm bằng ngôn ngữ kinh doanh, lưu model tái sử dụng.

**Các bước:**
- [ ] `src/evaluation.py`: `evaluate_clustering(X, labels)` trả `silhouette`, `davies_bouldin`, `calinski_harabasz`, `inertia`, `noise_pct`; `inertia` (SSE) quy ước chỉ điền cho K-Means, trả `np.nan` cho thuật toán khác; `adjusted_rand(labels_a, labels_b)`.
- [ ] `src/kmeans.py`: `fit_kmeans(X, k)` với `n_init=10, random_state=42`; `elbow_silhouette(X, k_range)`; `profile_clusters(df, labels)`.
- [ ] `notebooks/03_kmeans.ipynb`: chạy k=2..10, lưu `table05_chon_k_kmeans.csv`, vẽ `fig08_phuong_phap_elbow.png`, `fig09_cac_metric_theo_k.png`.
- [ ] Chọn k: shortlist top-3 silhouette + elbow + diễn giải; ghi lý do 3–5 câu. Không mặc định k=5 nếu số liệu không ủng hộ.
- [ ] Profile cụm trên **đơn vị gốc** (`customers_clean.csv`, merge theo `customer_id`): size, mean/median, %male; lưu `table06_cluster_profiles.csv`.
- [ ] Đặt tên segment dựa trên số liệu thực (ví dụ: "thu nhập cao / chi tiêu thấp / trung niên"...), kèm 1–2 gợi ý hành động.
- [ ] Vẽ `fig10_cum_kmeans.png` (income vs spending, centroid đánh dấu) và `fig11_heatmap_ho_so_cum.png`.
- [ ] Lưu model `outputs/models/kmeans_k<k>.joblib`.
- [ ] Lưu labels `outputs/tables/nhan_kmeans.csv` (`customer_id`, `cluster`) để TV4/TV7 tính ARI.
- [ ] Gửi dòng K-Means (k, silhouette, DBI, CH, runtime) cho TV6 để điền `table11`.
- [ ] Optional: stability 10 seed, ARI trung bình; nếu < 0.9, ghi chú.
- [ ] Viết `reports/sections/03_kmeans.md`.

**Lưu ý visualization:** clustering dùng 3 feature; scatter income vs spending chỉ là **projection 2D**. Ghi rõ trong caption/report để tránh hiểu nhầm.

**Bàn giao:** metrics k selection, profiles, figures, model, report section 3.

**Tiêu chí hoàn thành:**
- `table05` có 9 dòng (k=2..10), không NaN.
- `table06` tổng size = 200.
- Figure có centroid và legend rõ.
- Kết luận chọn k có cả metric + diễn giải, không chỉ "silhouette cao nhất".

**Review chéo:** TV4 kiểm tra metric, thử tái lập kết quả bằng seed 42.

---

### 6.4 TV4 — Hierarchical & DBSCAN

**Mục tiêu:** so sánh hai họ thuật toán với K-Means, hiểu dendrogram và hành vi noise của DBSCAN.

**Các bước:**
- [ ] `src/hierarchical_dbscan.py`: `fit_hierarchical(X, k, linkage="ward")`, `plot_dendrogram(X, ...)`, `fit_dbscan(X, eps, min_samples)`, `k_distance(X, k=5)`.
- [ ] Hierarchical: chạy Ward, complete, average; lưu `table07_so_sanh_phan_cap.csv` (linkage, k, silhouette, DBI, CH, runtime_sec); vẽ dendrogram `fig12_dendrogram.png` (200 điểm nên dùng `truncate_mode="lastp", p=30` để đọc được, kèm đường cắt k).
- [ ] Vẽ `fig13_cum_phan_cap.png` cho linkage tốt nhất.
- [ ] DBSCAN: vẽ k-distance `fig14_k_distance.png` để chọn eps; grid `eps` và `min_samples`; lưu `table08_luoi_dbscan.csv` gồm `eps`, `min_samples`, `n_clusters`, `noise_pct`, silhouette (loại noise), DBI, CH, `runtime_sec`.
- [ ] Chọn cấu hình DBSCAN hợp lý: ưu tiên noise 5–20%, không phải 0% bằng mọi giá; nếu all-noise hoặc 1 cluster, chỉnh eps và ghi lại các lần thử.
- [ ] Vẽ `fig15_cum_dbscan.png`.
- [ ] Tính ARI giữa K-Means và hierarchical/DBSCAN (dùng `outputs/tables/nhan_kmeans.csv` hoặc refit `fit_kmeans` với seed 42; chỉ tính trên các điểm không noise) để so sánh mức đồng thuận.
- [ ] Gửi số liệu hierarchical/DBSCAN cho TV6 để điền `table11`; không tự sửa `table11`.
- [ ] Viết `reports/sections/04_hier_dbscan.md`.

**Bàn giao:** notebook 04, 4 figures, 2 tables, ARI, report section 4.

**Tiêu chí hoàn thành:**
- Ít nhất 2 linkage được so sánh bằng metric.
- Dendrogram có đường cắt k và giải thích cách chọn.
- DBSCAN có bảng grid + lý do chọn eps/min_samples + noise %.
- Nêu rõ silhouette của DBSCAN chỉ tính trên non-noise, nên **không so sánh trực tiếp** với K-Means mà không có caveat.

**Review chéo:** TV3 kiểm tra metric/ARI và tính tái lập.

---

### 6.5 TV5 — Image segmentation

**Mục tiêu:** tự cài K-Means đúng các bước đề bài, chứng minh hoạt động, so sánh với sklearn và trực quan hóa.

**Các bước:**
- [ ] Chọn ảnh, lưu `data/raw/segmentation_image.jpg`, ghi nguồn/license.
- [ ] `src/image_segmentation.py`:
  - `load_and_resize(path, max_side=400) -> np.ndarray` (RGB, float32 [0,1]).
  - `kmeans_from_scratch(pixels, k, max_iter=100, tol=1e-4, random_state=42) -> (centroids, labels, inertia_history)`.
  - `segment_image(image, labels, centroids) -> np.ndarray`.
  - `evaluate_image(pixels, labels, sample_size=5000) -> dict`.
- [ ] Cài from scratch đúng 4 bước: init K centroid ngẫu nhiên từ pixel → gán pixel gần nhất (Euclid) → cập nhật centroid = mean → lặp đến khi centroid shift < `tol` hoặc `max_iter`; xử lý cụm rỗng; lưu `inertia_history`.
- [ ] Self-check trên mảng 6 pixel, k=2: assert shape, label range, inertia không tăng, ảnh segmented cùng shape.
- [ ] `notebooks/05_image_segmentation.ipynb`: load ảnh (OpenCV BGR → RGB), resize, flatten `(N,3)`, chạy k={2,3,5,8,10}, so sánh với `sklearn.cluster.KMeans(n_clusters=k, n_init=10, random_state=42)`.
- [ ] Khi lưu ảnh bằng OpenCV: clip về [0,1] → uint8 → RGB→BGR trước `cv2.imwrite`, nếu không màu sẽ sai.
- [ ] Lưu `fig16_anh_goc_vs_phan_doan.png`, `fig17_anh_phan_doan_theo_k.png`, `table09_phan_doan_anh_theo_k.csv` (k, inertia, silhouette sample, runtime, ghi chú).
- [ ] Optional: HSV/LAB; nếu làm, thêm `fig18_image_color_space.png` và ghi caveat.
- [ ] Viết `reports/sections/05_image.md`.

**Lưu ý:**
- sklearn mặc định dùng k-means++ nên kết quả có thể khác from-scratch (random init). So sánh **inertia + hình ảnh + runtime**, không so sánh labels từng pixel.
- Silhouette trên toàn bộ ảnh rất tốn bộ nhớ; dùng `sample_size=5000, random_state=42`.
- Ảnh 400×400 = 160.000 pixel; dùng float32 và vector hóa, không loop từng pixel.

**Bàn giao:** ảnh gốc, module, notebook 05, 2–3 figures, table09, report section 5.

**Tiêu chí hoàn thành:**
- Hàm from-scratch được dùng để tạo ảnh cuối (không chỉ sklearn).
- `segmented.shape == image.shape`.
- `inertia_history` không tăng; số iteration < `max_iter` (hoặc ghi rõ nếu chạm trần).
- Figure side-by-side có title rõ; runtime mỗi k < 60 giây.

**Review chéo:** TV6 kiểm tra code, figure, số liệu; TV3 review phần K-Means.

---

### 6.6 TV7 — Run log & K-Medoids

**Mục tiêu:** mọi lần chạy mô hình để lại một bản ghi JSON tái lập được; thử K-Medoids và so sánh công bằng với K-Means.

**Các bước:**
- [ ] `src/run_logger.py`:
  - `log_run(notebook, algorithm, params=None, metrics=None, runtime_sec=None, artifacts=None, dataset=None, status="ok", error=None, path=LOG_FILE) -> dict`: append **một dòng JSON** vào `outputs/logs/runs.jsonl`, trả lại record.
  - `read_runs(path=LOG_FILE) -> pd.DataFrame`: đọc lại toàn bộ log để làm bảng so sánh.
  - Tự sinh `run_id` (`<UTC timestamp>-<6 hex>`), `timestamp_utc`, `package_versions`, `git_commit` (nếu có), xử lý numpy scalar khi serialize.
  - Không ghi đè, không sửa dòng cũ: file là **append-only**.
- [ ] Viết `outputs/logs/README.md`: schema từng field, ví dụ 1 dòng, quy ước "không sửa tay", cách đọc bằng `read_runs()`.
- [ ] Gửi snippet `log_run` cho TV1–TV5; **owner tự chèn** vào notebook của mình (TV7 không sửa notebook người khác). Mỗi lần fit hoặc mỗi bộ tham số = 1 dòng log, có `runtime_sec`.
- [ ] Thử cài `scikit-learn-extra` đúng một lần, ghi lại kết quả thật (version hoặc traceback ngắn) để đưa vào báo cáo. Không đưa vào `requirements.txt` bắt buộc.
- [ ] `src/kmedoids.py`:
  - `fit_kmedoids(X, k, random_state=RANDOM_STATE)`: thử `sklearn_extra.cluster.KMedoids(method="pam", random_state=...)`; nếu `ImportError`/`ModuleNotFoundError` thì gọi `pam()` fallback.
  - `pam(X, k, max_iter=100, random_state=RANDOM_STATE) -> (medoid_indices, labels, inertia)`: BUILD (chọn medoid đầu theo seed, thêm dần medoid giảm tổng khoảng cách nhiều nhất) + SWAP (đổi medoid ↔ non-medoid khi giảm inertia), dừng khi không cải thiện.
  - Kết quả trả về thống nhất: `labels_`, `medoid_indices_`, `cluster_centers_` (toạ độ medoid), `inertia_`, `engine` (`"sklearn-extra"` hoặc `"pam-fallback"`).
- [ ] Self-check PAM trên 6 điểm, 2 cụm rõ ràng: `assert len(set(labels)) == 2`, `assert set(medoid_indices) <= set(range(len(X)))`, inertia sau SWAP ≤ inertia khởi tạo, `assert medoid_indices` là chỉ số hợp lệ.
- [ ] `notebooks/06_kmedoids.ipynb`: chạy k=2..10 trên `customers_scaled.csv`; lưu `table10_so_sanh_kmedoids.csv` (`engine, k, silhouette, davies_bouldin, calinski_harabasz, inertia, runtime_sec, notes`); vẽ `fig19_chon_k_kmedoids.png` (silhouette + inertia theo k) và `fig20_so_sanh_kmeans_kmedoids.png` (silhouette/ARI giữa K-Medoids và K-Means tại k đã chọn).
- [ ] Log mọi cấu hình k bằng `log_run` (kèm `engine` trong `params`).
- [ ] Gửi dòng K-Medoids cho TV6 điền `table11_so_sanh_cuoi_cung.csv`; không tự sửa `table11`.
- [ ] Viết `reports/sections/06_kmedoids.md`: engine đã dùng, lỗi cài đặt (nếu có), so sánh với K-Means, nhận xét ưu/nhược (medoid là điểm thật → dễ diễn giải; chậm hơn K-Means).

**Bàn giao:** `run_logger.py`, `outputs/logs/runs.jsonl` + README, `kmedoids.py`, notebook 06, `table10`, `fig19`–`fig20`, report section 6.

**Tiêu chí hoàn thành:**
- `runs.jsonl` có ≥ 1 dòng cho mỗi notebook 01–06; 100% dòng parse được bằng `json.loads`; mỗi dòng có `run_id`, `timestamp_utc`, `algorithm`, `status`.
- `read_runs()` trả DataFrame và lọc được theo `notebook`/`algorithm`.
- K-Medoids có kết quả cho k=2..10, hoặc ghi rõ lý do không chạy được (kèm log lỗi) — không được im lặng bỏ qua.
- Báo cáo nêu rõ `engine` và so sánh có caveat (medoid vs centroid, cùng seed, cùng feature set).

**Review chéo:** TV1 kiểm tra schema log; TV3 review phần K-Medoids và cách so sánh với K-Means.

---

### 6.7 TV6 — Tích hợp, báo cáo, QA

**Mục tiêu:** biến 6 phần rời thành một báo cáo mạch lạc, kiểm tra số liệu và reproducibility.

**Các bước:**
- [ ] Ngày 1: tạo `reports/BAO_CAO_LAB3.md` skeleton với heading và registry figure/table.
- [ ] Chốt schema `table11_so_sanh_cuoi_cung.csv`: `algorithm, engine, params, n_clusters, noise_pct, silhouette, davies_bouldin, calinski_harabasz, runtime_sec, notes`.
- [ ] Merge 7 section (01–07); chuẩn hóa heading, numbering, caption, đơn vị; mọi figure/table phải được reference trong text.
- [ ] Spot-check 5 con số bất kỳ giữa report và CSV.
- [ ] Chạy QA checklist mục 10; ghi lại lỗi và người fix.
- [ ] Finalize `README.md`: overview, dataset, structure, install, run, results, team table.
- [ ] Vẽ `fig21_so_sanh_thuat_toan.png` từ `table11` (ưu tiên silhouette; nếu vẽ nhiều metric, tách subplot hoặc chuẩn hóa để không so sánh sai thang đo).
- [ ] Viết `reports/sections/07_conclusion.md`: so sánh 4 thuật toán, recommendation, hạn chế, hướng phát triển.
- [ ] Tạo zip nộp bài theo mục 11.

**Bàn giao:** report hoàn chỉnh, `table11`, README final, QA log, zip.

**Tiêu chí hoàn thành:**
- Report không còn `[TODO]`, không còn placeholder.
- Tất cả figure/table trong registry đều tồn tại và được reference.
- Clean run pass; số liệu khớp CSV; zip mở được.

**Review chéo:** TV7 kiểm tra section ảnh + log; TV1 kiểm tra README.

---

## 7. Interface contract (code)

Chốt từ ngày 1 để 7 người không chờ nhau. Chỉ **signature**, không cần body trong plan.

```python
# src/config.py
RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"
TABLES_DIR = ROOT / "outputs" / "tables"
MODELS_DIR = ROOT / "outputs" / "models"
LOGS_DIR = ROOT / "outputs" / "logs"
LOG_FILE = LOGS_DIR / "runs.jsonl"
CUSTOMER_RAW = RAW_DIR / "Mall_Customers.csv"
IMAGE_RAW = RAW_DIR / "segmentation_image.jpg"
MAIN_FEATURES = ["age", "annual_income", "spending_score"]
K_RANGE = range(2, 11)
IMAGE_MAX_SIDE = 400

# src/data_loader.py
def load_customers(path: Path = CUSTOMER_RAW) -> pd.DataFrame: ...
def load_image(path: Path = IMAGE_RAW) -> np.ndarray: ...

# src/preprocessing.py
def clean_customers(df: pd.DataFrame) -> pd.DataFrame: ...
def scale_features(df: pd.DataFrame, method: str = "standard", features: list[str] = MAIN_FEATURES) -> tuple[np.ndarray, object, list[str]]: ...

# src/evaluation.py
def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict[str, float]: ...
def adjusted_rand(labels_a: np.ndarray, labels_b: np.ndarray) -> float: ...

# src/kmeans.py
def fit_kmeans(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> KMeans: ...
def elbow_silhouette(X: np.ndarray, k_range=K_RANGE) -> pd.DataFrame: ...
def profile_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame: ...

# src/hierarchical_dbscan.py
def fit_hierarchical(X: np.ndarray, k: int, linkage: str = "ward") -> np.ndarray: ...
def fit_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray: ...

# src/image_segmentation.py
def kmeans_from_scratch(
    pixels: np.ndarray,
    k: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, list[float]]: ...
def segment_image(image: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> np.ndarray: ...

# src/run_logger.py
def log_run(
    notebook: str,
    algorithm: str,
    params: dict | None = None,
    metrics: dict | None = None,
    runtime_sec: float | None = None,
    artifacts: list[str] | None = None,
    dataset: dict | None = None,
    status: str = "ok",
    error: str | None = None,
    path: Path = LOG_FILE,
) -> dict: ...
def read_runs(path: Path = LOG_FILE) -> pd.DataFrame: ...

# src/kmedoids.py
def fit_kmedoids(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> object: ...
def pam(
    X: np.ndarray,
    k: int,
    max_iter: int = 100,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, float]: ...
```

**Quy ước dữ liệu:**
- `X` là ma trận đã scale, `float64`, shape `(N, 3)`.
- `labels` là mảng 1D `int`, length `N`; DBSCAN noise = `-1`.
- `evaluate_clustering` tự loại `-1` khi tính silhouette/DBI/CH và trả thêm `noise_pct`; trả `np.nan` cho metric không xác định (ví dụ DBSCAN all-noise).
- `fit_kmedoids` trả object có `labels_`, `medoid_indices_`, `cluster_centers_`, `inertia_`, `engine` — dùng chung được với `evaluate_clustering`.
- Không đổi signature mà không cập nhật mục này + báo TV6/TV7 và người bị ảnh hưởng.

### 7.1 Schema `outputs/logs/runs.jsonl`

Một dòng = một lần chạy mô hình (một bộ tham số). File **append-only**, không sửa tay.

| Field | Kiểu | Bắt buộc | Ghi chú |
|---|---|---|---|
| `run_id` | str | ✔ | `<YYYYMMDDTHHMMSSZ>-<6 hex>`, duy nhất |
| `timestamp_utc` | str | ✔ | ISO-8601 UTC |
| `notebook` | str | ✔ | `01_EDA`, `03_kmeans`, ... |
| `algorithm` | str | ✔ | `kmeans`, `hierarchical`, `dbscan`, `kmedoids`, `kmeans_scratch`, `standard_scaler`... |
| `params` | object | ✔ | tham số thật đã dùng (`k`, `eps`, `min_samples`, `linkage`, `engine`...) |
| `random_state` | int | ✔ | luôn 42 |
| `dataset` | object |  | `{"name": "mall_customers", "n_samples": 200, "n_features": 3}` |
| `metrics` | object |  | silhouette, DBI, CH, inertia, noise_pct, ARI... |
| `runtime_sec` | float |  | đo bằng `time.perf_counter()` |
| `artifacts` | list[str] |  | đường dẫn tương đối tới figure/table/model |
| `git_commit` | str/null |  | `null` nếu không phải git repo |
| `package_versions` | object | ✔ | pandas, numpy, scikit-learn, scipy, scikit-learn-extra (nếu có) |
| `status` | str | ✔ | `ok` hoặc `error` |
| `error` | str/null |  | traceback ngắn khi `status="error"` |

Ví dụ:

```json
{"run_id":"20261118T031500Z-a1b2c3","timestamp_utc":"2026-11-18T03:15:00+00:00","notebook":"03_kmeans","algorithm":"kmeans","params":{"k":5,"n_init":10},"random_state":42,"dataset":{"name":"mall_customers","n_samples":200,"n_features":3},"metrics":{"silhouette":0.55,"davies_bouldin":0.78,"calinski_harabasz":120.4,"inertia":160.2},"runtime_sec":0.03,"artifacts":["outputs/figures/fig10_cum_kmeans.png"],"git_commit":null,"package_versions":{"scikit-learn":"1.5.2"},"status":"ok","error":null}
```

---

## 8. Metrics & decision rules

| Metric | Miền | Hướng tốt | Dùng khi nào | Lưu ý |
|---|---|---|---|---|
| Inertia / SSE | ≥ 0 | Thấp | Elbow method | Luôn giảm khi tăng k; không so sánh trực tiếp giữa các k |
| Silhouette | [-1, 1] | Cao | Metric chính | Có thể thiên vị k=2; chỉ tính trên feature đã scale |
| Davies–Bouldin | ≥ 0 | Thấp | Đo độ tách/gọn | Nhạy outlier |
| Calinski–Harabasz | ≥ 0 | Cao | So sánh nhanh | Thiên về cụm lồi |
| ARI | [-1, 1] | Cao | So sánh 2 cách gán nhãn | Không cần ground truth |
| Noise % | [0, 100] | Thấp | DBSCAN | Đừng tối ưu về 0 bằng cách gộp cụm |

**Decision rules:**

1. **K-Means k:**
   - Lập bảng k=2..10 với silhouette, DBI, CH, inertia.
   - Shortlist top-3 silhouette; loại k có cụm < 5% dữ liệu hoặc profile không diễn giải được.
   - Nếu silhouette các k sát nhau (chênh < 0.02), ưu tiên k có câu chuyện kinh doanh rõ hơn; ghi rõ đây là heuristic.
   - Không mặc định k=5 chỉ vì dataset nổi tiếng thường dùng 5.

2. **Hierarchical:**
   - So sánh Ward, complete, average bằng silhouette/DBI/CH.
   - Ward mặc định nếu cụm compact; complete nếu có noise; average nếu cụm không cầu.
   - Cắt dendrogram tại k đã chọn; vẽ đường cắt.

3. **DBSCAN:**
   - Chọn `eps` từ knee của k-distance plot (k = `min_samples`).
   - `min_samples` gợi ý `2 * n_features = 6`; thử 4–10.
   - Mục tiêu noise 5–20%; nếu > 30% hoặc chỉ 1 cluster, chỉnh và ghi lại.
   - Silhouette chỉ tính trên non-noise; ghi caveat khi so với K-Means.

4. **K-Medoids:**
   - Cùng `k` với K-Means tại k đã chọn để so sánh công bằng; cùng feature set, cùng seed.
   - Silhouette/DBI/CH tính trên labels như K-Means; thêm ARI với K-Means.
   - Ghi rõ `engine` (`sklearn-extra`/`pam-fallback`); nếu fallback, nêu giới hạn (PAM O(k·n²) mỗi vòng swap → chỉ hợp n=200).
   - Medoid là khách hàng thật → dùng để diễn giải "khách hàng đại diện"; K-Means centroid là điểm trung bình, không có thật.

5. **Chọn mô hình cuối:**
   - K-Means: nhanh, dễ scale, dễ diễn giải → đề xuất cho "deployment"/mô tả segment.
   - K-Medoids: bền outlier hơn, medoid có thật; chậm hơn khi n lớn.
   - Hierarchical: tốt cho khám phá, dendrogram dễ giải thích.
   - DBSCAN: tốt nếu cần phát hiện noise/outlier; nhưng nhạy tham số.
   - Kết luận phải nêu trade-off, không tuyên bố "thuật toán X tốt nhất" mà không bối cảnh.

---

## 9. Report outline

| # | Section | Owner | Nội dung bắt buộc | Hình/bảng |
|---|---|---|---|---|
| 1 | Giới thiệu | TV1 | Mục tiêu, phạm vi, nguồn dataset, cấu trúc báo cáo | `table01` |
| 2 | Dữ liệu & EDA | TV1 | Missing, duplicate, outlier, phân bố, insight | `fig01`–`fig06`, `table01`–`table02` |
| 3 | Tiền xử lý | TV2 | Clean, scale, outlier decision, sensitivity | `fig07`, `table03`–`table04` |
| 4 | K-Means | TV3 | Chọn k, profiles, segment names, recommendation | `fig08`–`fig11`, `table05`–`table06` |
| 5 | Hierarchical & DBSCAN | TV4 | Dendrogram, linkage, eps/min_samples, noise | `fig12`–`fig15`, `table07`–`table08` |
| 6 | K-Medoids & run log | TV7 | Cài đặt/fallback, so sánh với K-Means, schema JSON log | `fig19`–`fig20`, `table10`, `runs.jsonl` |
| 7 | Image segmentation | TV5 | From-scratch, sklearn comparison, k sweep | `fig16`–`fig17` (+`fig18` nếu làm HSV), `table09` |
| 8 | So sánh & chọn mô hình | TV3 + TV4 + TV6 + TV7 | Bảng so sánh 4 thuật toán, trade-off, recommendation | `table11`, `fig21` |
| 9 | Kết luận | TV6 | Tóm tắt, hạn chế, hướng phát triển | — |
| 10 | Tài liệu tham khảo | TV6 | Kaggle, sklearn, scipy, bài giảng | — |
| 11 | Phụ lục | TV6 | Phân công, cách chạy, caveat DBSCAN, engine K-Medoids | — |

**Quy tắc viết:**
- Mỗi hình/bảng có số + caption + 1–2 câu nhận xét ngay dưới.
- Không dán code dài vào report; link tới notebook/module.
- Số liệu làm tròn 2 chữ số thập phân; phần trăm 1 chữ số thập phân.
- Tiếng Việt trong report; tên biến/cột/code giữ tiếng Anh.
- Figure label dùng tiếng Anh để tránh lỗi font; caption tiếng Việt.

---

## 10. QA & Definition of Done

### 10.1 Clean run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# một lần: đăng ký kernel của venv (kernel python3 mặc định có thể trỏ vào Python global)
.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"

Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace `
        --ExecutePreprocessor.timeout=600 `
        --ExecutePreprocessor.kernel_name=lab3 $_.FullName
}
```

**Kỳ vọng:** exit code 0, không `CellExecutionError`, output trong notebook được cập nhật. Lần chạy sạch cuối: 160 dòng log, 20 hình, 12 bảng, 100% `status="ok"`.

### 10.2 Checklist

- [ ] Fresh venv cài `requirements.txt` không lỗi.
- [ ] 6 notebook chạy đúng thứ tự 01 → 06.
- [ ] `outputs/figures/` có đủ `fig01`–`fig21` (hoặc ghi rõ optional bị bỏ).
- [ ] `outputs/tables/` có đủ `table01`–`table11`, không file rỗng.
- [ ] `outputs/logs/runs.jsonl` parse 100%, có dòng cho mỗi notebook 01–06:
  ```powershell
  python -c "import json,pathlib; p=pathlib.Path('outputs/logs/runs.jsonl'); rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]; print(len(rows), sorted({r['notebook'] for r in rows}))"
  ```
- [ ] Self-check logger chạy được: `python -m src.run_logger`.
- [ ] Report spot-check 5 số bất kỳ khớp CSV.
- [ ] Không còn đường dẫn tuyệt đối trong `src/`:
  ```powershell
  Select-String -Path src\*.py -Pattern '[A-Z]:\\'
  ```
- [ ] Không còn `[TODO]` trong report:
  ```powershell
  Select-String -Path reports\BAO_CAO_LAB3.md -Pattern '\[TODO\]'
  ```
- [ ] Không có `.venv`, `__pycache__`, `.ipynb_checkpoints` trong gói nộp.
- [ ] `README.md` hướng dẫn chạy được trên máy sạch.
- [ ] Vòng review chéo đã ký xác nhận (comment/commit message).

**Definition of Done cho mỗi WP:** file bàn giao tồn tại, notebook chạy, tiêu chí ở mục 6 đạt, reviewer đồng ý.

---

## 11. Rủi ro & phương án

| Rủi ro | Khả năng | Ảnh hưởng | Phương án | Owner |
|---|---|---|---|---|
| Kaggle login/download lỗi | Trung bình | Chặn TV2–TV4 | Tải thủ công, dùng mirror, hỏi giảng viên; chỉ dùng synthetic để test pipeline, không dùng cho kết quả cuối | TV1 |
| Dataset giảng viên khác schema | Trung bình | Code gãy | Cập nhật data contract, chạy lại EDA; không hardcode tên cột | TV1, TV2 |
| `scikit-learn-extra` không cài được trên Python 3.13 (chỉ có wheel tới cp311) | Cao | K-Medoids | Dùng `pam()` fallback trong `src/kmedoids.py`; ghi rõ engine + lỗi build trong report. Core K-Means/Hier/DBSCAN không bị ảnh hưởng | TV7 |
| PAM fallback chạy chậm với n lớn | Thấp | Notebook 06 timeout | n=200 nên chấp nhận được; giới hạn `max_iter`, log `runtime_sec`; ghi caveat O(k·n²) | TV7 |
| `runs.jsonl` bị sửa tay/ghi đè | Thấp | Mất dấu vết thí nghiệm | Append-only, TV7 review diff, QA parse 100% dòng | TV7, TV6 |
| DBSCAN all-noise hoặc 1 cluster | Trung bình | Không có kết quả hợp lệ | Tune eps/min_samples, vẽ k-distance, ghi lại các lần thử; so sánh với K-Means | TV4 |
| K-Means local optimum/không ổn định | Trung bình | Segment thay đổi | `n_init=10`, seed 42, stability check; báo cáo nếu ARI thấp | TV3 |
| Ảnh quá lớn, notebook chậm | Trung bình | Timeout | Resize max side 400, float32, sample silhouette 5000 | TV5 |
| Lỗi font tiếng Việt trong matplotlib | Thấp | Figure xấu | Dùng label tiếng Anh; caption tiếng Việt trong report | Tất cả |
| Conflict khi merge | Trung bình | Mất code | File ownership + `reports/sections/` + PR review | Tất cả |
| Số trong report lệch CSV | Cao | Mất điểm | Sinh số từ CSV, TV6 spot-check, không gõ tay | TV6 |
| Trễ deadline | Trung bình | Thiếu phần | Cắt optional (HSV, stability, 3D); K-Medoids chỉ cần k đã chọn nếu gấp | TV6 |

---

## 12. Quy ước làm việc nhóm

### 12.1 Git (khuyến nghị)

- `main` = bản ổn định, chỉ merge qua PR.
- Branch:
  - `feat/tv1-eda`
  - `feat/tv2-preprocessing`
  - `feat/tv3-kmeans`
  - `feat/tv4-hier-dbscan`
  - `feat/tv5-image`
  - `feat/tv6-report`
  - `feat/tv7-logging-kmedoids`
- PR cần 1 reviewer theo vòng chéo; merge khi notebook chạy và không conflict.
- Commit message:
  - `feat(tv3): add kmeans k selection`
  - `fix(tv2): handle missing values`
  - `docs(tv6): merge report`
- Không commit `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, file > 50 MB.

### 12.2 Nếu không dùng Git

- Dùng thư mục chia sẻ; mỗi người chỉ sửa file mình sở hữu.
- Cuối mỗi ngày TV6 snapshot zip để có bản rollback.
- Vẫn dùng `reports/sections/` để tránh 7 người sửa cùng một file.

### 12.3 Communication

- Standup 15 phút mỗi ngày: hôm qua / hôm nay / blocker.
- Blocked > 2 giờ: báo nhóm, không tự sửa file người khác.
- Mọi thay đổi scope: ghi vào mục 13, TV6 cập nhật plan.

---

## 13. Change log

| Ngày | Người | Thay đổi | Lý do |
|---|---|---|---|
| 18/11/2026 | TV6 | Tạo bản 1.0 | Kế hoạch khởi tạo |
| 18/11/2026 | TV6 | Bản 1.1: 7 thành viên, thêm TV7 (run log + K-Medoids), JSON log, K-Medoids bắt buộc thử với fallback PAM, đánh số lại figure/table | Nhóm tăng lên 7 người; yêu cầu log JSON và thử K-Medoids |
| 19/11/2026 | TV7 | Bản 1.2: tên file figure/table chuyển sang tiếng Việt không dấu (tiêu đề trong hình + ghi chú tiếng Việt có dấu); `scikit-learn-extra` cài thật (build sdist trên 3.13, cần setuptools shim); segment name theo tercile tiếng Việt; hoàn thiện toàn bộ dự án (9 module src, 6 notebook, 20 figure, 12 table, 160 dòng log, báo cáo + README) | Yêu cầu tên/ghi chú tiếng Việt + hoàn thiện dự án |

---

## 14. Checklist nộp bài

- [ ] `README.md`: overview, dataset, structure, install, run, results, team.
- [ ] `requirements.txt` đủ và cài được trên venv sạch.
- [ ] `data/raw/`: `Mall_Customers.csv` + `segmentation_image.jpg`.
- [ ] `data/processed/`: `customers_clean.csv`, `customers_scaled.csv`, `customers_scaled_with_gender.csv`.
- [ ] `notebooks/`: 01–06 chạy được.
- [ ] `src/`: đủ module, không hardcode path.
- [ ] `outputs/figures/`: `fig01`–`fig21` (hoặc ghi rõ optional).
- [ ] `outputs/tables/`: `table01`–`table11`.
- [ ] `outputs/logs/`: `runs.jsonl` + `README.md`, parse 100%.
- [ ] `reports/BAO_CAO_LAB3.md`: hoàn chỉnh, không `[TODO]`.
- [ ] `Task/`: PDF đề + `Lab3_descript.md`.
- [ ] Xóa `.venv`, `__pycache__`, `.ipynb_checkpoints`.
- [ ] Zip tên theo quy định giảng viên: `Lab3_<Nhóm>_<HK>_<Năm>.zip`.
- [ ] Mở thử file nộp trên máy khác (hoặc ít nhất giải nén và chạy README).
