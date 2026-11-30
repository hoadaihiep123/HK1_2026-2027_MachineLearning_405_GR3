# Lab 3 — Phân khúc khách hàng & Phân đoạn ảnh bằng K-Means

Lab 3 môn Machine Learning: phân khúc khách hàng bằng 4 thuật toán clustering (K-Means, Hierarchical, DBSCAN, K-Medoids) và phân đoạn ảnh bằng K-Means **tự cài** đúng 4 bước của đề bài.

- Đề bài: `Task/ML_Chapter3_new.pdf` (trang 30–31) + tóm tắt `Task/Lab3_descript.md`
- Kế hoạch & phân công: `KE_HOACH_LAB3.md` · Quy ước repo: `AGENTS.md`
- **Báo cáo đầy đủ: `reports/BAO_CAO_LAB3.md`** · Trình bày toàn bộ dự án (từng file, từng số liệu): **`TONG_QUAN_DU_AN.md`**

## Kết quả nhanh

| Thuật toán | Cấu hình tốt nhất | Silhouette | Ghi chú |
|---|---|---|---|
| **K-Means** ⭐ | k=6, n_init=10 | **0.4284** | 6 phân khúc có ý nghĩa kinh doanh, ổn định seed (ARI 0.99) |
| Hierarchical | Ward, k=6 | 0.4201 | ARI 0.89 với K-Means, có dendrogram |
| K-Medoids | PAM (sklearn-extra), k=8 | 0.4222 | medoid = khách hàng thật; engine ghi trong Bảng 10 |
| DBSCAN | eps=0.5, ms=4 | 0.2815 | 8 cụm + 19.5% nhiễu; silhouette chỉ tính non-noise |

Phân đoạn ảnh (ảnh 400×300, 120k pixel): bản tự cài cho inertia trùng khớp sklearn (< 0.03% mọi k); k=2 tách bạch nhất theo silhouette mẫu (`table09_phan_doan_anh_theo_k.csv`).

## Cấu trúc

```text
data/raw/          # Mall_Customers.csv, segmentation_image.jpg (bất biến)
data/processed/    # customers_clean.csv, customers_scaled.csv, ...
notebooks/         # 01_EDA → 06_kmedoids (chạy đúng thứ tự)
src/               # config, data_loader, preprocessing, evaluation, kmeans,
                   # hierarchical_dbscan, image_segmentation, kmedoids, run_logger
outputs/figures/   # fig01..fig21 — tên tiếng Việt không dấu, tiêu đề trong hình tiếng Việt
outputs/tables/    # table01..table11 + nhan_kmeans.csv
outputs/models/    # scaler_standard.joblib, kmeans_k6.joblib
outputs/logs/      # runs.jsonl — nhật ký JSON mỗi lần chạy (append-only)
reports/           # BAO_CAO_LAB3.md + sections/
Task/              # PDF đề + tóm tắt
```

Quy ước tên: file ảnh/bảng tiếng Việt **không dấu** (`fig10_cum_kmeans.png`, `table06_ho_so_cum.csv`); tiêu đề trong hình và caption tiếng Việt **có dấu** (font DejaVu hỗ trợ đầy đủ); tên cột kỹ thuật trong CSV giữ tiếng Anh.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# đăng ký kernel của venv (một lần) để notebook chạy đúng môi trường:
.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"
```

Môi trường đã kiểm chứng: Python 3.13.5, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, scikit-learn-extra 0.3.0.

**Về `scikit-learn-extra` (K-Medoids):** PyPI chỉ có wheel tới cp311; trên Python ≥ 3.12 pip sẽ build từ sdist (cần MSVC/Cython) và cần `setuptools` để có shim `distutils` (đã có trong `requirements.txt`). Nếu build lỗi trên máy khác, `src/kmedoids.py` tự fallback sang PAM nội bộ — engine được ghi trong Bảng 10 và log.

## Chạy

```powershell
Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace `
        --ExecutePreprocessor.timeout=600 `
        --ExecutePreprocessor.kernel_name=lab3 $_.FullName
}
```

> Cờ `--ExecutePreprocessor.kernel_name=lab3` bắt buộc: kernel mặc định `python3` có thể trỏ vào Python global thay vì `.venv` (lỗi này được phát hiện nhờ cột `package_versions` trong run log).

Kiểm tra nhanh hạ tầng:

```powershell
python -m src.run_logger
python -m src.kmedoids
python -m src.data_loader
```

## Run log (JSONL)

Mỗi lần fit ghi một dòng JSON vào `outputs/logs/runs.jsonl`:

```python
from src.run_logger import log_run, read_runs

log_run("03_kmeans", "kmeans", params={"k": 6, "n_init": 10},
        metrics={"silhouette": 0.4284}, runtime_sec=0.015,
        dataset={"name": "mall_customers", "n_samples": 200, "n_features": 3})
read_runs()   # đọc lại thành DataFrame
```

Schema chi tiết: `outputs/logs/README.md` và `KE_HOACH_LAB3.md` mục 7.1. Lần chạy sạch cuối: 160 dòng phủ 6 notebook.

## Nhóm

| Mã | Họ tên | Vai trò |
|---|---|---|
| TV1 |  | Data & EDA |
| TV2 |  | Preprocessing |
| TV3 |  | K-Means |
| TV4 |  | Hierarchical & DBSCAN |
| TV5 |  | Image segmentation |
| TV6 |  | Report & QA |
| TV7 |  | Run log & K-Medoids |
