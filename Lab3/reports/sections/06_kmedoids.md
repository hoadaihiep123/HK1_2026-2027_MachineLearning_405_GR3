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
