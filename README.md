<div align="center">
  <img src="assets/banner.svg" alt="Machine Learning Labs — HK1 2026–2027" width="100%">
  <br><br>
  <p><strong>Bốn dự án học máy end-to-end:</strong> phân loại văn bản · dự báo chuỗi thời gian · phân khúc khách hàng · mạng nơ-ron đa tầng</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
    <img src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
    <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter">
    <img src="https://img.shields.io/badge/Status-Ho%C3%A0n%20th%C3%A0nh-22c55e?style=flat-square" alt="Status">
  </p>
</div>

---

## Mục lục

- [Tổng quan](#tong-quan)
- [Kết quả nổi bật](#ket-qua)
- [Cấu trúc repository](#cau-truc)
- [Lab 1 — Phân loại Email Spam](#lab1)
- [Lab 2 — Dự báo lượng bán sản phẩm](#lab2)
- [Lab 3 — Phân khúc khách hàng & phân đoạn ảnh](#lab3)
- [Practice 4 — Dự đoán giá nhà bằng MLP](#practice4)
- [Chạy nhanh](#chay-nhanh)
- [Tài liệu & báo cáo](#tai-lieu)
- [Quy ước kỹ thuật](#quy-uoc)
- [Nhóm thực hiện](#nhom)
- [Ghi chú & nguồn dữ liệu](#ghi-chu)

<a id="tong-quan"></a>
## 🗂️ Tổng quan

Repository tập hợp **4 bài thực hành Machine Learning** của học phần Machine Learning (HK1 2026–2027, lớp 405, nhóm 3). Mỗi bài là một pipeline hoàn chỉnh từ dữ liệu thô đến mô hình, báo cáo và sản phẩm chạy được — không chỉ notebook minh họa.

| # | Dự án | Bài toán | Dữ liệu | Phương pháp chính | Kết quả nổi bật |
|---|---|---|---|---|---|
| 01 | [LAB1 — Email Spam](#lab1) | Phân loại nhị phân | Spam Mails Dataset (Kaggle) · 5.171 email | TF-IDF + Naive Bayes, Logistic Regression, Linear SVM | Linear SVM · Accuracy **98,60%** · F1 **97,62%** |
| 02 | [Lab 2 — Product Sales](#lab2) | Hồi quy chuỗi thời gian | UCI Online Retail · 541.909 giao dịch | Linear Regression, Decision Tree, Random Forest, Gradient Boosting + Streamlit | Linear Regression · CV RMSE **156,47** · demo 6 trang |
| 03 | [Lab 3 — Clustering](#lab3) | Phân cụm không giám sát | Mall Customers 200×5 + ảnh 800×600 | K-Means, Hierarchical, DBSCAN, K-Medoids; K-Means tự cài | K-Means k=6 · Silhouette **0,4284** · ARI 0,9923 |
| 04 | [Practice 4 — MLP](#practice4) | Hồi quy | Boston Housing 506×13 | MLP (TensorFlow/Keras) + 3 baseline | Random Forest · R² **0,8924** · MLP R² **0,8280** |

**Quy mô hiện có:** 4 dự án · 16 notebook · 54 hình · 36 bảng/CSV · 4 báo cáo đầy đủ.

<a id="ket-qua"></a>
## 🏆 Kết quả nổi bật

<table>
  <tr>
    <td align="center" width="25%"><strong>Phân loại văn bản</strong><br><sub>TF-IDF + Linear SVM</sub><br><br><strong>98,60%</strong><br><sub>Accuracy</sub></td>
    <td align="center" width="25%"><strong>Dự báo chuỗi thời gian</strong><br><sub>Linear Regression</sub><br><br><strong>156,47</strong><br><sub>CV RMSE</sub></td>
    <td align="center" width="25%"><strong>Phân khúc khách hàng</strong><br><sub>K-Means, k = 6</sub><br><br><strong>0,4284</strong><br><sub>Silhouette</sub></td>
    <td align="center" width="25%"><strong>Hồi quy phi tuyến</strong><br><sub>Random Forest</sub><br><br><strong>0,8924</strong><br><sub>R² test</sub></td>
  </tr>
</table>

> Các chỉ số thuộc bốn bài toán khác nhau nên **không so sánh trực tiếp** với nhau. Mỗi con số được lấy từ artifact thực tế trong `outputs/` hoặc `results/`, không nhập tay.

<a id="cau-truc"></a>
## 🧭 Cấu trúc repository

```text
HK1_2026-2027_MachineLearning_405_GR3/
├── assets/
│   └── banner.svg                         # Banner SVG của README
├── LAB1_Kaggle_Email_Spam/
│   └── LAB1_Kaggle_Email_Spam/            # Dự án Lab 1
│       ├── data/
│       │   ├── raw/                       # spam_ham_dataset.csv (Kaggle gốc)
│       │   ├── processed/                 # emails_clean.csv
│       │   └── data_processed/            # train_tfidf.csv, test_tfidf.csv
│       ├── notebooks/                     # EDA, 3 mô hình, kết quả, visualization
│       ├── src/                           # tiền xử lý, train, predict, export
│       ├── models/                        # tfidf + 3 mô hình .pkl
│       ├── outputs/                       # hình, metrics, spam_models.joblib
│       ├── results/                       # confusion matrix, so sánh mô hình
│       ├── reports/                       # báo cáo Lab 1
│       ├── Task/                          # PDF đề bài + mô tả
│       └── requirements.txt
├── Lab2/
│   └── lab2/
│       ├── Predicting_Product_Sales/      # Dự án Lab 2
│       │   ├── app.py                     # Streamlit — 6 trang
│       │   ├── src/                       # data, feature, train, evaluate, predict
│       │   ├── data/
│       │   │   ├── raw/                   # Online Retail.xlsx (UCI)
│       │   │   └── processed/             # panel, history, catalog, template
│       │   ├── models/                    # best_model.joblib
│       │   ├── results/                   # metrics, CV, audit, figures/
│       │   ├── notebooks/                 # analysis.ipynb
│       │   ├── docs/                      # report, slide, Q&A, checklist
│       │   ├── tests/                     # pytest
│       │   └── requirements*.txt
│       └── Predicting_Product_Sales_submission.zip
├── Lab3/
│   ├── data/
│   │   ├── raw/                           # Mall_Customers.csv, segmentation_image.jpg
│   │   └── processed/                     # customers_clean/scaled/*.csv
│   ├── notebooks/                         # 01_EDA → 06_kmedoids
│   ├── src/                               # 9 module: config, loader, preprocessing,
│   │                                      # evaluation, kmeans, hierarchical_dbscan,
│   │                                      # image_segmentation, kmedoids, run_logger
│   ├── outputs/
│   │   ├── figures/                       # fig01..fig21
│   │   ├── tables/                        # table01..table11 + nhan_kmeans.csv
│   │   ├── models/                        # scaler + kmeans_k6.joblib
│   │   └── logs/                          # runs.jsonl (append-only)
│   ├── reports/                           # BAO_CAO_LAB3.md/.pdf + LaTeX + sections/
│   ├── Task/                              # PDF đề bài + tóm tắt
│   ├── KE_HOACH_LAB3.md                   # kế hoạch & phân công
│   ├── TONG_QUAN_DU_AN.md                 # tổng quan chi tiết toàn dự án
│   └── requirements.txt
├── Practice_Exercise_4_MLP_House_Prices/
│   ├── data/raw/                          # boston_housing.csv (506×14)
│   ├── notebooks/                         # notebook đã chạy kèm output
│   ├── src/                               # config, loader, models, train, evaluation
│   ├── outputs/
│   │   ├── figures/                       # fig01..fig11
│   │   ├── tables/                        # table01..table05
│   │   ├── models/                        # MLP .keras + 3 baseline .joblib
│   │   └── logs/                          # runs.jsonl, training history
│   ├── reports/                           # BAO_CAO.md + LaTeX
│   ├── Task/                              # PDF đề bài
│   └── requirements.txt
├── .gitignore                             # bỏ qua .venv, cache, artifact tạm
└── README.md
```

### Kiến trúc tổng quát

```mermaid
flowchart LR
    subgraph D["Dữ liệu"]
        D1["Văn bản<br/>Spam Mails"]
        D2["Chuỗi thời gian<br/>UCI Online Retail"]
        D3["Bảng<br/>Mall Customers"]
        D4["Ảnh<br/>800×600"]
        D5["Bảng<br/>Boston Housing"]
    end

    subgraph P["Pipeline"]
        P1["Tiền xử lý<br/>TF-IDF · Scaling · Feature engineering"]
        P2["Huấn luyện<br/>Classification · Regression · Clustering · MLP"]
        P3["Đánh giá<br/>Accuracy/F1 · RMSE/R² · Silhouette"]
        P4["Đóng gói<br/>joblib · Keras · JSONL logs"]
    end

    subgraph O["Sản phẩm"]
        O1["Báo cáo<br/>Markdown · PDF · LaTeX"]
        O2["Hình & bảng"]
        O3["Demo Streamlit"]
        O4["Notebook tái lập"]
    end

    D --> P1 --> P2 --> P3 --> P4 --> O
```

---

<a id="lab1"></a>
## 📧 Lab 1 — Phân loại Email Spam

> Xây dựng bộ lọc email **Spam / Not Spam** bằng TF-IDF và ba thuật toán phân loại, kèm đóng gói mô hình để dự đoán email mới.

| Hạng mục | Chi tiết |
|---|---|
| **Dữ liệu** | [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) — 5.171 email; sau làm sạch còn 4.993 (3.531 ham / 1.462 spam) |
| **Chia tập** | 80/20 phân tầng, `random_state=42` — 3.994 train / 999 test |
| **Đặc trưng** | TF-IDF 5.000 chiều, loại English stop words, **fit chỉ trên train** |
| **Mô hình** | Multinomial Naive Bayes · Logistic Regression · Linear SVM |
| **Tinh chỉnh** | GridSearchCV (`cv=3`, `scoring="f1"`) |
| **Đánh giá** | Accuracy · Precision · Recall · F1-score · Confusion Matrix |
| **Triển khai** | `outputs/spam_models.joblib` + `predict_email()` trong `src/proc_data.py` |

**Kết quả trên tập test:**

| Thuật toán | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 95,30% | 88,92% | 95,90% | 92,28% |
| Logistic Regression | 97,90% | 94,44% | 98,63% | 96,49% |
| **Linear SVM** | **98,60%** | **97,29%** | **97,95%** | **97,62%** |

<p align="center">
  <img src="LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/outputs/figure_02_model_comparison.png" alt="So sánh 3 mô hình Lab 1" width="760">
</p>

**Cấu trúc chính:**

```text
LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/
├── data/          # raw, processed, data_processed (TF-IDF)
├── notebooks/     # EDA, Naive Bayes, Logistic Regression, Linear SVM, results
├── src/           # LAB1_code.ipynb, proc_data.py, train.py, predict.py, export_*.py
├── models/        # tfidf.pkl, naive_bayes.pkl, logistic_regression.pkl, linear_svm.pkl
├── outputs/       # figure_01..03, metrics, predictions, spam_models.joblib
├── results/       # confusion matrices, model_comparison
├── reports/       # BAO_CAO_LAB1.md
└── Task/          # LAB1.pdf, Lab1_descript.md
```

**Chạy:**

```powershell
cd LAB1_Kaggle_Email_Spam\LAB1_Kaggle_Email_Spam
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Mở src/LAB1_code.ipynb và Run All
```

📄 [README Lab 1](LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/README.md) · [Báo cáo Lab 1](LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/reports/BAO_CAO_LAB1.md) · [Tài liệu dataset](LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/DATASET_DOCUMENTATION.md)

---

<a id="lab2"></a>
## 📈 Lab 2 — Dự báo lượng bán sản phẩm

> Dự đoán **số lượng sản phẩm bán trong một ngày** cho từng mã hàng từ dữ liệu giao dịch UCI Online Retail, kèm website Streamlit 6 trang tiếng Việt.

| Hạng mục | Chi tiết |
|---|---|
| **Dữ liệu** | [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online-retail) — 541.909 dòng × 8 cột, giấy phép CC BY 4.0 |
| **Phạm vi** | Giao dịch tại Anh; 20 mã hàng bán chạy trong 60 ngày đầu |
| **Mẫu** | 6.260 product-day; train 5.000 (2011-01-30 → 2011-10-06), test 1.260 (2011-10-07 → 2011-12-08) |
| **Đặc trưng** | `PriceHistory`, `Lag1`, `Lag7`, `Mean7`, `Mean28` + biến lịch |
| **Mô hình** | Linear Regression · Decision Tree · Random Forest · Gradient Boosting · baseline mean |
| **Đánh giá** | Rolling one-day-ahead; 3 fold expanding-window; chọn theo **CV RMSE** |
| **Triển khai** | `models/best_model.joblib` + Streamlit (`app.py`) |

**Kết quả test:**

| Mô hình | CV RMSE | Test RMSE | Test R² | MAE |
|---|---:|---:|---:|---:|
| **Linear Regression** ⭐ | **156,47** | 220,15 | 0,0741 | 69,13 |
| Baseline mean | 158,64 | 230,64 | −0,0162 | 78,79 |
| Random Forest | 173,41 | 216,53 | 0,1043 | 67,84 |
| Decision Tree | 174,21 | 218,86 | 0,0849 | 68,09 |
| Gradient Boosting | 192,07 | 226,02 | 0,0241 | 77,86 |

> Mô hình được chọn theo **CV RMSE thấp nhất**. R² test còn thấp vì dữ liệu chỉ khoảng một năm, thiếu biến tồn kho/khuyến mãi và bài toán dự báo theo ngày có nhiều nhiễu — báo cáo giữ nguyên kết quả thực, không tô hồng.

<p align="center">
  <img src="Lab2/lab2/Predicting_Product_Sales/results/figures/comparison_RMSE.png" alt="So sánh RMSE các mô hình Lab 2" width="760">
</p>

**Website Streamlit gồm 6 trang:** Tổng quan · Phân tích dữ liệu · So sánh mô hình · Dự đoán đơn · Dự đoán hàng loạt · Thuật toán.

**Cấu trúc chính:**

```text
Lab2/lab2/Predicting_Product_Sales/
├── app.py                  # Streamlit 6 trang
├── src/                    # config, data_loader, feature_engineering,
│                           # preprocessing, train, evaluate, predict, verify
├── data/                   # raw/Online Retail.xlsx + processed/panel, catalog
├── models/                 # best_model.joblib
├── results/                # metrics, CV, audit, predictions, figures/
├── notebooks/              # analysis.ipynb
├── docs/                   # report.md/.docx, presentation, Q&A, checklist
├── tests/                  # test_project.py
└── requirements*.txt
```

**Chạy:**

```powershell
cd Lab2\lab2\Predicting_Product_Sales
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m src.data_loader
python -m src.train
python -m streamlit run app.py
# Mở http://localhost:8501
```

📄 [README Lab 2](Lab2/lab2/Predicting_Product_Sales/README.md) · [Báo cáo Lab 2](Lab2/lab2/Predicting_Product_Sales/docs/report.md) · [Mô tả dataset](Lab2/lab2/Predicting_Product_Sales/docs/dataset_description.md) · [Hướng dẫn demo](Lab2/lab2/Predicting_Product_Sales/docs/demo_guide.md)

---

<a id="lab3"></a>
## 🧩 Lab 3 — Phân khúc khách hàng & phân đoạn ảnh

> Hai bài clustering: phân khúc 200 khách hàng bằng **4 thuật toán** và phân đoạn ảnh bằng **K-Means tự cài** đúng 4 bước của đề bài.

| Hạng mục | Chi tiết |
|---|---|
| **Dữ liệu** | Mall Customers — 200 khách hàng × 5 cột; ảnh 800×600 (resize cạnh dài 400 → 400×300, 120.000 pixel) |
| **Đặc trưng** | `age`, `annual_income`, `spending_score` (chuẩn hóa StandardScaler); `gender` chỉ dùng phân tích |
| **Thuật toán** | K-Means · Hierarchical (Ward) · DBSCAN · K-Medoids (PAM) |
| **Chỉ số** | Silhouette · Davies–Bouldin · Calinski–Harabasz · ARI ổn định seed |
| **Ảnh** | K-Means tự cài (khởi tạo → gán pixel → cập nhật centroid → lặp) + so sánh sklearn |
| **Sản phẩm** | 6 notebook, 20 hình, 12 bảng, 160 dòng run log, báo cáo MD/PDF |

**Kết quả phân khúc khách hàng:**

| Thuật toán | Cấu hình tốt nhất | Số cụm | Nhiễu | Silhouette | DBI | CH |
|---|---|---:|---:|---:|---:|---:|
| **K-Means** ⭐ | k=6, n_init=10 | 6 | 0% | **0,4284** | 0,8254 | **135,10** |
| Hierarchical | Ward, k=6 | 6 | 0% | 0,4201 | 0,8521 | 127,99 |
| K-Medoids | PAM, k=8 | 8 | 0% | 0,4222 | **0,7885** | 126,67 |
| DBSCAN | eps=0.5, min_samples=4 | 8 | 19,5% | 0,2815 ⚠️ | 0,8918 | 35,19 |

> ⚠️ Silhouette của DBSCAN chỉ tính trên điểm non-noise nên không so trực tiếp với 3 thuật toán còn lại.

<table>
  <tr>
    <td align="center" width="50%"><strong>Phân khúc khách hàng — K-Means k=6</strong><br><img src="Lab3/outputs/figures/fig10_cum_kmeans.png" alt="K-Means k=6" width="420"></td>
    <td align="center" width="50%"><strong>Phân đoạn ảnh — K-Means tự cài</strong><br><img src="Lab3/outputs/figures/fig16_anh_goc_vs_phan_doan.png" alt="Ảnh gốc và ảnh phân đoạn" width="420"></td>
  </tr>
</table>

**Cấu trúc chính:**

```text
Lab3/
├── data/                   # raw (bất biến) + processed
├── notebooks/              # 01_EDA → 06_kmedoids (chạy đúng thứ tự)
├── src/                    # 9 module: config, loader, preprocessing, evaluation,
│                           # kmeans, hierarchical_dbscan, image_segmentation,
│                           # kmedoids, run_logger
├── outputs/                # figures/, tables/, models/, logs/runs.jsonl
├── reports/                # BAO_CAO_LAB3.md/.pdf + LaTeX + sections/
├── Task/                   # ML_Chapter3_new.pdf + Lab3_descript.md
├── KE_HOACH_LAB3.md        # kế hoạch, phân công, data contract
└── TONG_QUAN_DU_AN.md      # giải thích toàn bộ số liệu & từng file
```

**Chạy toàn bộ notebook:**

```powershell
cd Lab3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name lab3 --display-name "Python 3 (Lab3)"

Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace `
        --ExecutePreprocessor.timeout=600 `
        --ExecutePreprocessor.kernel_name=lab3 $_.FullName
}
```

📄 [README Lab 3](Lab3/README.md) · [Báo cáo Lab 3](Lab3/reports/BAO_CAO_LAB3.md) · [Tổng quan dự án](Lab3/TONG_QUAN_DU_AN.md) · [Kế hoạch](Lab3/KE_HOACH_LAB3.md) · [Run log](Lab3/outputs/logs/README.md)

---

<a id="practice4"></a>
## 🏠 Practice 4 — Dự đoán giá nhà bằng MLP

> So sánh **mạng nơ-ron đa tầng (MLP)** với ba mô hình hồi quy truyền thống trên bộ dữ liệu Boston Housing.

| Hạng mục | Chi tiết |
|---|---|
| **Dữ liệu** | Boston Housing — 506 mẫu × 13 đặc trưng; mục tiêu `MEDV` (nghìn USD) |
| **Chia tập** | 80/20; `StandardScaler` fit trên train, transform test |
| **MLP** | 13 → 32 → 16 → 1; ReLU; Adam; MSE; 100 epoch; batch 32; seed 42 |
| **Baseline** | Linear Regression · Decision Tree · Random Forest |
| **Kiểm chứng** | Holdout + 5-fold cross-validation (scaler fit lại từng fold) |
| **Sản phẩm** | Notebook đã chạy, 11 hình, 5 bảng, 5 mô hình, log JSONL |

**Kết quả holdout:**

| Hạng | Mô hình | MSE | RMSE | MAE | R² test | R² train |
|---|---|---:|---:|---:|---:|---:|
| 1 | **Random Forest** | **7,89** | **2,81** | **2,04** | **0,8924** | 0,9774 |
| 2 | MLP | 12,62 | 3,55 | 2,45 | 0,8280 | 0,8888 |
| 3 | Decision Tree | 17,82 | 4,22 | 2,72 | 0,7571 | 1,0000 |
| 4 | Linear Regression | 24,29 | 4,93 | 3,19 | 0,6688 | 0,7509 |

> RMSE 2,81 ≈ sai số trung bình **2.810 USD**. Random Forest dẫn đầu nhờ học quan hệ phi tuyến + bagging; MLP đứng nhì và còn dư địa tinh chỉnh; Decision Tree overfit rõ rệt.

<p align="center">
  <img src="Practice_Exercise_4_MLP_House_Prices/outputs/figures/fig01_learning_curves.png" alt="Learning curves của MLP" width="760">
</p>

**Cấu trúc chính:**

```text
Practice_Exercise_4_MLP_House_Prices/
├── data/raw/               # boston_housing.csv (506×14)
├── notebooks/              # notebook đã chạy kèm output
├── src/                    # config, data_loader, models, evaluation,
│                           # run_logger, train, report_figures
├── outputs/                # figures/, tables/, models/, logs/
├── reports/                # BAO_CAO.md + LaTeX
├── Task/                   # Practice exercise 4.pdf
└── requirements.txt
```

**Chạy:**

```powershell
cd Practice_Exercise_4_MLP_House_Prices
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
# hoặc mở notebook:
jupyter lab notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb
```

📄 [README Practice 4](Practice_Exercise_4_MLP_House_Prices/README.md) · [Báo cáo Practice 4](Practice_Exercise_4_MLP_House_Prices/reports/BAO_CAO.md)

---

<a id="chay-nhanh"></a>
## ⚡ Chạy nhanh

Mỗi dự án có môi trường riêng — **không cài chung một venv** vì Lab 2 dùng Python 3.12, Lab 3 dùng Python 3.13, Practice 4 cần TensorFlow.

| Dự án | Thư mục | Điểm vào |
|---|---|---|
| Lab 1 | `LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam` | `src/LAB1_code.ipynb` → Run All |
| Lab 2 | `Lab2/lab2/Predicting_Product_Sales` | `python -m src.train` → `python -m streamlit run app.py` |
| Lab 3 | `Lab3` | 6 notebook `01_EDA` → `06_kmedoids` (xem lệnh nbconvert bên trên) |
| Practice 4 | `Practice_Exercise_4_MLP_House_Prices` | `python -m src.train` hoặc notebook |

**Yêu cầu chung:** Python 3.12/3.13, Git, Jupyter Notebook/Lab. Trên Windows dùng PowerShell; nếu `Activate.ps1` bị chặn, gọi trực tiếp `.\venv\Scripts\python.exe`.

<a id="tai-lieu"></a>
## 📚 Tài liệu & báo cáo

| Tài liệu | Đường dẫn |
|---|---|
| Báo cáo Lab 1 | [`reports/BAO_CAO_LAB1.md`](LAB1_Kaggle_Email_Spam/LAB1_Kaggle_Email_Spam/reports/BAO_CAO_LAB1.md) |
| Báo cáo Lab 2 (Markdown) | [`docs/report.md`](Lab2/lab2/Predicting_Product_Sales/docs/report.md) |
| Báo cáo Lab 2 (Word) | [`docs/report.docx`](Lab2/lab2/Predicting_Product_Sales/docs/report.docx) |
| Báo cáo Lab 3 (Markdown) | [`reports/BAO_CAO_LAB3.md`](Lab3/reports/BAO_CAO_LAB3.md) |
| Báo cáo Lab 3 (PDF) | [`reports/BAO_CAO_LAB3.pdf`](Lab3/reports/BAO_CAO_LAB3.pdf) |
| Tổng quan Lab 3 | [`TONG_QUAN_DU_AN.md`](Lab3/TONG_QUAN_DU_AN.md) |
| Báo cáo Practice 4 | [`reports/BAO_CAO.md`](Practice_Exercise_4_MLP_House_Prices/reports/BAO_CAO.md) |
| Kế hoạch & phân công Lab 3 | [`KE_HOACH_LAB3.md`](Lab3/KE_HOACH_LAB3.md) |
| Câu hỏi thường gặp Lab 2 | [`docs/questions_answers.md`](Lab2/lab2/Predicting_Product_Sales/docs/questions_answers.md) |
| Checklist yêu cầu Lab 2 | [`docs/requirements_checklist.md`](Lab2/lab2/Predicting_Product_Sales/docs/requirements_checklist.md) |

<a id="quy-uoc"></a>
## ✅ Quy ước kỹ thuật

- **Tái lập:** mọi bước ngẫu nhiên dùng `random_state=42`; notebook và pipeline cho cùng kết quả.
- **Chống rò rỉ dữ liệu:** TF-IDF/Scaler/Imputer chỉ `fit` trên train (hoặc train fold), sau đó `transform` test.
- **Số liệu có nguồn:** báo cáo lấy từ `outputs/tables/*.csv`, `results/*.csv` và `runs.jsonl`, không gõ tay.
- **Artifact tự sinh:** hình, bảng, mô hình được tạo bởi code; không chỉnh sửa thủ công.
- **Run log append-only:** mỗi lần fit ghi một dòng JSON vào `runs.jsonl`, không sửa/xóa.
- **Dữ liệu thô bất biến:** không sửa file trong `data/raw/`; mọi biến đổi ghi vào `data/processed/`.
- **Đường dẫn tương đối:** dùng `pathlib.Path` từ gốc dự án, không hardcode đường dẫn tuyệt đối.

<a id="nhom"></a>
## 👥 Nhóm thực hiện

**Machine Learning — HK1 2026–2027**  
Lớp **405** · Nhóm **3** · Repository: [`hoadaihiep123/HK1_2026-2027_MachineLearning_405_GR3`](https://github.com/hoadaihiep123/HK1_2026-2027_MachineLearning_405_GR3)

Phân công chi tiết cho Lab 3 nằm trong [`Lab3/KE_HOACH_LAB3.md`](Lab3/KE_HOACH_LAB3.md); thông tin sinh viên/MSSV được điền trong báo cáo từng bài.

<a id="ghi-chu"></a>
## ⚠️ Ghi chú & nguồn dữ liệu

- **Lab 1:** [Spam Mails Dataset](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) (Kaggle) — tuân thủ điều khoản của nguồn.
- **Lab 2:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online-retail) — Chen (2015), giấy phép **CC BY 4.0**.
- **Lab 3:** Mall Customers (Kaggle) và ảnh minh họa từ Picsum/Unsplash (giấy phép tự do).
- **Practice 4:** Boston Housing — bộ dữ liệu công khai, dùng cho mục đích học tập.
- Đây là **đồ án học phần**, không phải hệ thống production. Các mô hình chưa được triển khai công khai, chưa có giám sát drift hay cập nhật dữ liệu mới.
- Kết quả giữa các bài **không so sánh trực tiếp** vì khác bài toán, dữ liệu và độ đo.
- File môi trường (`.venv/`, `venv/`, `.tools/`), cache Python và artifact LaTeX tạm đã được bỏ qua bởi [`.gitignore`](.gitignore).

---

<div align="center">
  <sub>Được xây dựng với Python · scikit-learn · TensorFlow/Keras · Streamlit · Jupyter</sub>
</div>
