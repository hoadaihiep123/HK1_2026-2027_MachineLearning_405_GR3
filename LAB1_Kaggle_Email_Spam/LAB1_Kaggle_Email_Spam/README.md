# Machine Learning – LAB1: Email Spam Classification

## Overview
Phân loại email **Spam / Not Spam** từ bộ dữ liệu Kaggle (Spam Mails Dataset, 5.171 email) bằng TF-IDF và 3 thuật toán: Multinomial Naive Bayes, Logistic Regression, Linear SVM.
Link: https://www.kaggle.com/datasets/venky73/spam-mails-dataset

## Dataset
`data/raw/spam_ham_dataset.csv` — cột `text` (nội dung email) và `label` (ham/spam).
Sau tiền xử lý còn 4.993 email; chia 80/20 phân tầng (3.994 train / 999 test).

## Analysis
- **Data Preprocessing**: bỏ thẻ HTML, dấu câu, stop words — `src/proc_data.py`
- **TF-IDF**: 5.000 đặc trưng, fit chỉ trên tập train (tránh rò rỉ dữ liệu)
- **Model Training / Evaluation**: 3 thuật toán, đo Accuracy / Precision / Recall / F1-score + Confusion Matrix
- **Hyperparameter Tuning**: GridSearchCV (cv=3, scoring=F1)
- **Model Deployment**: đóng gói `outputs/spam_models.joblib` + hàm `predict_email()` phân loại email mới

Kết quả tốt nhất: **Linear SVM — Accuracy 98,60%, F1-score 97,62%**.

## Project Structure
- `data/raw` — dữ liệu Kaggle gốc; `data/processed` — dữ liệu đã làm sạch
- `outputs/` — biểu đồ, bảng metrics, mô hình joblib
- `src/` — chứa code: `LAB1_code.ipynb`, `proc_data.py`
- `Task/` — `LAB1.pdf` (đề bài), `Lab1_descript.md` (mô tả), `BAO_CAO_LAB1.md` (báo cáo)
- `Temporary/` — phiên bản code cũ, chỉ để tham khảo

## Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Instructions for use
Open `src/LAB1_code.ipynb`
and run all cells.

Kết quả được lưu vào `outputs/`; báo cáo: `Task/BAO_CAO_LAB1.md`.
