# Run log

`runs.jsonl` là log **append-only**: mỗi dòng là một JSON object cho một lần chạy mô hình (một bộ tham số).

- Ghi bằng `src.run_logger.log_run(...)`, không sửa tay.
- Đọc bằng `src.run_logger.read_runs()` → `pandas.DataFrame`.
- Không xóa dòng cũ; nếu chạy lại thì thêm dòng mới (giữ lịch sử thí nghiệm).
- Schema đầy đủ: `KE_HOACH_LAB3.md` mục 7.1.

## Field

| Field | Bắt buộc | Ghi chú |
|---|---|---|
| `run_id` | ✔ | `<YYYYMMDDTHHMMSSZ>-<6 hex>` |
| `timestamp_utc` | ✔ | ISO-8601 UTC |
| `notebook` | ✔ | `01_EDA`, `03_kmeans`, ... |
| `algorithm` | ✔ | `kmeans`, `hierarchical`, `dbscan`, `kmedoids`, ... |
| `params` | ✔ | tham số thật đã dùng |
| `random_state` | ✔ | luôn 42 |
| `dataset` |  | `{name, n_samples, n_features}` |
| `metrics` |  | silhouette, DBI, CH, inertia, noise_pct, ARI... |
| `runtime_sec` |  | `time.perf_counter()` |
| `artifacts` |  | đường dẫn tương đối tới figure/table/model |
| `git_commit` |  | `null` nếu không phải git repo |
| `package_versions` | ✔ | version thật của môi trường |
| `status` | ✔ | `ok` / `error` |
| `error` |  | traceback ngắn khi lỗi |

## Ví dụ một dòng

```json
{"run_id":"20261118T031500Z-a1b2c3","timestamp_utc":"2026-11-18T03:15:00+00:00","notebook":"03_kmeans","algorithm":"kmeans","params":{"k":5,"n_init":10},"random_state":42,"dataset":{"name":"mall_customers","n_samples":200,"n_features":3},"metrics":{"silhouette":0.55,"davies_bouldin":0.78,"calinski_harabasz":120.4,"inertia":160.2},"runtime_sec":0.03,"artifacts":["outputs/figures/fig10_kmeans_clusters.png"],"git_commit":null,"package_versions":{"scikit-learn":"1.5.2"},"status":"ok","error":null}
```

## Kiểm tra

```powershell
python -m src.run_logger
python -c "import json,pathlib; p=pathlib.Path('outputs/logs/runs.jsonl'); rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]; print(len(rows), sorted({r['notebook'] for r in rows}))"
```
