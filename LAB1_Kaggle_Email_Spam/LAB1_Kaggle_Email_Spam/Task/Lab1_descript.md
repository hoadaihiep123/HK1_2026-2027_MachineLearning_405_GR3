# Describe Lab 1

## Introduce dataset

"Practice 1: Classifying Spam Emails" — bài cho một bộ dữ liệu email từ Kaggle: mỗi email gồm nội dung `text` và nhãn `label` (spam / ham).

- Link: https://www.kaggle.com/datasets/venky73/spam-mails-dataset
- Trong repo: `data/raw/spam_ham_dataset.csv` (5.171 email)
- Đề bài gốc: `Task/LAB1.pdf`

## Describe

Nhiệm vụ: xác định mỗi email là **spam** hay **not spam**, theo quy trình 4 bước:

1. **Data Preprocessing** — bỏ stop words, dấu câu, thẻ HTML; biểu diễn văn bản bằng TF-IDF; chia tập train/test.
2. **Model Training** — Logistic Regression, Support Vector Machines (SVM), Naive Bayes.
3. **Model Evaluation** — Accuracy, Precision, Recall, F1-score.
4. **Model Deployment** — dùng mô hình đã huấn luyện để phân loại email mới.

Yêu cầu mở rộng (khuyến nghị, không bắt buộc): feature engineering, hyperparameter tuning, ensemble methods.

## Files

```text
LAB1_Kaggle_Email_Spam/
├── data/
│   ├── raw/
│   │   └── spam_ham_dataset.csv   # Dữ liệu Kaggle gốc
│   └── processed/
│       └── emails_clean.csv       # Dữ liệu đã làm sạch (notebook tạo ra)
├── outputs/                       # Biểu đồ, bảng metrics, mô hình joblib
├── src/
│   ├── LAB1_code.ipynb            # Nơi code (Run All)
│   └── proc_data.py               # Làm sạch văn bản + dự đoán email mới
├── Task/
│   ├── LAB1.pdf                   # Đề bài gốc
│   ├── Lab1_descript.md           # Mô tả Lab1 (file này)
│   └── BAO_CAO_LAB1.md            # Báo cáo kết quả
├── Temporary/                     # Phiên bản code cũ (tham khảo)
├── README.md
└── requirements.txt
```

## Jobs

- Build Model: chạy `src/LAB1_code.ipynb` (Run All) — kết quả ghi vào `outputs/`.
- Report: `Task/BAO_CAO_LAB1.md`.
