# 🏠 Practice Exercise 4 — Dự đoán giá nhà bằng MLP

Dự án so sánh **mạng nơ-ron đa tầng (Multilayer Perceptron — MLP)** với ba mô hình hồi quy truyền thống (**Linear Regression, Decision Tree, Random Forest**) trên bộ dữ liệu **Boston Housing** (506 mẫu, 13 đặc trưng).

## 📊 Kết quả nổi bật

| Hạng | Mô hình | MSE | RMSE | MAE | R² test | R² train |
|---|---|---|---|---|---|---|
| 1 | **Random Forest** | **7.89** | **2.81** | **2.04** | **0.8924** | 0.9774 |
| 2 | MLP | 12.62 | 3.55 | 2.45 | 0.8280 | 0.8888 |
| 3 | Decision Tree | 17.82 | 4.22 | 2.72 | 0.7571 | 1.0000 |
| 4 | Linear Regression | 24.29 | 4.93 | 3.19 | 0.6688 | 0.7509 |

> Đơn vị: `MEDV` tính bằng **nghìn USD**. RMSE 2.81 nghĩa là sai số trung bình khoảng **2,810 USD**.

**Kết luận:** Random Forest tốt nhất nhờ học quan hệ phi tuyến và bagging giảm phương sai. MLP đứng nhì (R² = 0.8280) nhưng chưa tinh chỉnh. Decision Tree overfit rõ rệt (train 1.0 → test 0.757; CV 0.700), Linear Regression underfit (R² test 0.669; CV 0.715).

### Kiểm chứng 5-fold cross-validation

| Mô hình | MSE (mean ± std) | RMSE | MAE | R² (mean ± std) |
|---|---|---|---|---|
| **Random Forest** | **10.76 ± 3.53** | **3.25 ± 0.50** | **2.20 ± 0.23** | **0.8710 ± 0.0363** |
| MLP | 13.83 ± 4.00 | 3.69 ± 0.52 | 2.60 ± 0.26 | 0.8318 ± 0.0501 |
| Linear Regression | 23.49 ± 2.06 | 4.84 ± 0.21 | 3.39 ± 0.21 | 0.7152 ± 0.0419 |
| Decision Tree | 24.66 ± 7.07 | 4.93 ± 0.70 | 3.18 ± 0.40 | 0.7003 ± 0.0977 |

> CV xác nhận thứ hạng. MLP cho kết quả gần holdout nhất (0.8318 vs 0.8280); Decision Tree dao động mạnh nhất (std R² 0.0977) — cây đơn lẻ không đáng tin.

## 📁 Cấu trúc dự án

```
Practice_Exercise_4_MLP_House_Prices/
├── data/
│   └── raw/
│       └── boston_housing.csv          # Dữ liệu gốc (506 × 14)
├── notebooks/
│   └── Practice_Exercise_4_MLP_House_Prices.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                       # Đường dẫn, seed, hyperparameters
│   ├── data_loader.py                  # Tải dữ liệu + split + scaling
│   ├── models.py                       # MLP + 3 baseline
│   ├── evaluation.py                   # MSE, RMSE, MAE, R²
│   ├── run_logger.py                   # Ghi log JSONL
│   └── train.py                        # Pipeline huấn luyện đầy đủ
├── outputs/
│   ├── figures/
│   │   ├── fig01_learning_curves.png
│   │   ├── fig02_actual_vs_predicted.png
│   │   └── fig03_model_comparison.png
│   ├── models/
│   │   ├── mlp_house_price.keras
│   │   ├── scaler_standard.joblib
│   │   ├── linear_regression.joblib
│   │   ├── decision_tree.joblib
│   │   └── random_forest.joblib
│   ├── logs/
│   │   ├── runs.jsonl                  # Log từng lần train model
│   │   └── mlp_training_history.csv    # Loss/MAE theo từng epoch
│   └── tables/
│       ├── table01_mlp_sample_predictions.csv
│       ├── table02_model_comparison.csv
│       ├── table03_kfold_folds.csv      # Metric từng fold
│       └── table04_kfold_summary.csv    # Mean ± std qua 5 fold
├── reports/
│   └── BAO_CAO.md                      # Báo cáo đầy đủ
├── Task/
│   └── Practice exercise 4.pdf         # Đề bài gốc
├── .gitignore
├── README.md
└── requirements.txt
```

## 🚀 Cách chạy

### Google Colab

1. Mở [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → chọn `notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb`.
2. Chọn **Runtime → Run all**. Colab đã có sẵn TensorFlow, scikit-learn, pandas, matplotlib; không cần cài thêm.

### Local (Windows / macOS / Linux)

```bash
cd "D:\Chuyên Ngành\Machine Learning\Practice_Exercise_4_MLP_House_Prices"

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
jupyter lab notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb
```

### Chạy pipeline train bằng CLI

Chạy từ **thư mục gốc dự án** để import được package `src`:

```bash
# Mặc định: 100 epochs, batch 32, seed 42, 5-fold CV
python -m src.train

# Tùy chỉnh
python -m src.train --epochs 150 --batch-size 16 --seed 42
python -m src.train --cv 0        # tắt K-fold, chỉ chạy holdout
python -m src.train --cv 10       # 10-fold CV
```

Pipeline sẽ:

1. Tải dữ liệu (cache → OpenML → mirror → California).
2. Chia 80/20 và chuẩn hóa (fit trên train).
3. Huấn luyện MLP + 3 baseline.
4. Lưu model, scaler, hình, bảng vào `outputs/`.
5. Ghi log vào `outputs/logs/runs.jsonl` và `outputs/logs/mlp_training_history.csv`.
6. Chạy K-fold CV (mặc định 5 fold): scaler fit lại từng fold, log từng fold và bản tổng hợp mean ± std.

## 🧪 Kiểm tra nhanh từng module

```bash
python -m src.data_loader
python -m src.evaluation
python -m src.run_logger
python -m src.models
```

Mỗi module có self-check nhỏ (assert) ở cuối file.

## 🪵 Log huấn luyện

`outputs/logs/runs.jsonl` là **append-only**, mỗi dòng là một model run:

```json
{
  "run_id": "20261126T...-abc123",
  "timestamp_utc": "2026-11-26T...",
  "script": "src/train.py",
  "algorithm": "MLP",
  "params": {"hidden_units": [32, 16], "epochs": 100, "batch_size": 32},
  "metrics": {"mse": 12.6169, "rmse": 3.5520, "mae": 2.4526, "r2": 0.8280, "r2_train": 0.8888},
  "runtime_sec": 8.1,
  "artifacts": [".../mlp_house_price.keras", ".../scaler_standard.joblib"],
  "dataset": {"name": "Boston Housing (local cache)", "n_samples": 506, "n_features": 13},
  "package_versions": {"tensorflow": "2.21.0", "scikit-learn": "1.9.1"},
  "status": "ok"
}
```

`outputs/logs/mlp_training_history.csv` ghi loss/MSE/MAE của train và validation theo từng epoch — dùng để vẽ learning curves hoặc phân tích hội tụ.

Nếu chạy lại từ log rỗng, `runs.jsonl` có **28 dòng**: 4 holdout + 20 fold (5 fold × 4 mô hình) + 4 bản tổng hợp CV (`algorithm` có hậu tố `(5-fold CV)`, metrics dạng `mse_mean`, `mse_std`, ...).

> Muốn reset log: xóa `outputs/logs/runs.jsonl` rồi chạy lại pipeline.

## 🔧 Ghi chú kỹ thuật

- **Không còn `load_boston()`:** hàm đã bị gỡ từ scikit-learn 1.2. Dùng 4 tầng dự phòng: cache `data/raw/boston_housing.csv` → OpenML → GitHub mirror → California Housing.
- **Chống data leakage:** `StandardScaler` chỉ `fit` trên train, sau đó `transform` test.
- **Sửa lỗi cú pháp đề gốc:** `activation='relu'` (thiếu dấu `=`), `Input(shape=(13,))` thay cho `input_dim`, bổ sung metric `mae`.
- **Tái lập:** seed 42 bằng `tf.keras.utils.set_random_seed` (Python, NumPy, TensorFlow, Keras). Notebook và pipeline cho cùng kết quả MLP.
- **Validation:** dùng `validation_data=(X_test_scaled, y_test)` theo đúng yêu cầu bài tập. Trong thực tế nên tách validation set riêng để kết quả test khách quan hơn.
- **K-fold CV:** `KFold(shuffle=True, random_state=42)`, mặc định 5 fold; `StandardScaler` fit lại trên từng fold train; metric tổng hợp dạng mean ± std.
- **Tự lưu sản phẩm:** notebook và pipeline đều ghi hình/bảng/model vào `outputs/`.

## 📦 Sản phẩm chính

- **Notebook đã chạy kèm output:** `notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb`
- **Báo cáo:** [`reports/BAO_CAO.md`](reports/BAO_CAO.md)
- **Pipeline train:** `src/train.py` (chạy `python -m src.train`)
- **Log model runs:** `outputs/logs/runs.jsonl`
- **Log từng epoch:** `outputs/logs/mlp_training_history.csv`
- **Learning curves:** `outputs/figures/fig01_learning_curves.png`
- **Actual vs Predicted:** `outputs/figures/fig02_actual_vs_predicted.png`
- **So sánh 4 mô hình:** `outputs/figures/fig03_model_comparison.png`
- **Bảng so sánh:** `outputs/tables/table02_model_comparison.csv`
- **Bảng K-fold từng fold:** `outputs/tables/table03_kfold_folds.csv`
- **Bảng K-fold tổng hợp:** `outputs/tables/table04_kfold_summary.csv`
- **MLP đã huấn luyện:** `outputs/models/mlp_house_price.keras`
- **3 baseline đã huấn luyện:** `outputs/models/*.joblib`
