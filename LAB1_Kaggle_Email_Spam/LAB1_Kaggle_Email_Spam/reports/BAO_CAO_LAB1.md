# BÁO CÁO LAB1: PHÂN LOẠI EMAIL SPAM VÀ NOT SPAM

**Sinh viên:** [Điền tên]  
**MSSV:** [Điền MSSV]  
**Lớp/Nhóm:** [Điền]  

## 1. Mục tiêu
Xây dựng mô hình phân loại email spam/ham từ dữ liệu Kaggle.

## 2. Dữ liệu
Nguồn: https://www.kaggle.com/datasets/venky73/spam-mails-dataset. File `spam_ham_dataset.csv`, hai trường sử dụng là `text`, `label`. Số lượng mẫu và phân bố nhãn: **điền sau khi chạy**.

## 3. Phương pháp
Làm sạch HTML và khoảng trắng; chia tập train/test 80/20 có phân tầng; TF-IDF (fit chỉ trên train); so sánh Multinomial Naive Bayes, Logistic Regression và Linear SVM.

## 4. Đánh giá
Các chỉ số: Accuracy, Precision, Recall, F1-score, confusion matrix. Chạy `python src/train.py`, sao chép kết quả từ `results/model_comparison.csv` và các biểu đồ vào báo cáo. **Chưa có số liệu thực nghiệm Kaggle ở thời điểm đóng gói.**

## 5. Nhận xét và kết luận
[Điền nhận xét sau khi có kết quả chạy thật; nêu ưu/nhược điểm và lỗi phân loại]

## 6. Tài liệu tham khảo
Kaggle – Spam Mails Dataset: https://www.kaggle.com/datasets/venky73/spam-mails-dataset
