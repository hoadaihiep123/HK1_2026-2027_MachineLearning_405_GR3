# DATASET DOCUMENTATION

## 1. Giới thiệu bộ dữ liệu

**Tên dataset:** Spam Mails Dataset

**Nguồn:** Kaggle

**Đường dẫn:** https://www.kaggle.com/datasets/venky73/spam-mails-dataset

**Bài toán:** Phân loại email thành hai nhóm Spam và Ham (Not Spam).

Bộ dữ liệu được sử dụng trong bài thực hành Machine Learning nhằm xây dựng và đánh giá các mô hình phân loại email dựa trên nội dung văn bản.

## 2. Cấu trúc dữ liệu gốc

Bộ dữ liệu ban đầu có **5.171 email và 4 cột**.

| Cột | Mô tả |
|---|---|
| Unnamed: 0 | Chỉ số của email trong dataset |
| label | Nhãn email: spam hoặc ham |
| text | Nội dung email |
| label_num | Nhãn số: 0 = ham, 1 = spam |

Trong quá trình xây dựng mô hình, hai cột chính được sử dụng là `text` và `label`.

## 3. Quy trình tiền xử lý

Các bước tiền xử lý gồm:

1. Đọc dữ liệu từ file CSV.
2. Loại bỏ dữ liệu thiếu và bản ghi trùng lặp.
3. Chuyển nội dung email về chữ thường.
4. Loại bỏ thẻ HTML và các ký tự không phải chữ cái.
5. Chuẩn hóa khoảng trắng.
6. Mã hóa nhãn Ham thành 0 và Spam thành 1.
7. Chuyển văn bản thành vector đặc trưng bằng TF-IDF.

Sau khi tiền xử lý, bộ dữ liệu còn **4.993 email**.

## 4. Phân chia dữ liệu

Dữ liệu được chia theo tỷ lệ 80% huấn luyện và 20% kiểm tra, sử dụng `random_state=42` và `stratify` để duy trì tỷ lệ phân bố nhãn.

| Tập dữ liệu | Số email |
|---|---:|
| Training | 3.994 |
| Testing | 999 |
| Tổng cộng | 4.993 |

## 5. Trích xuất đặc trưng TF-IDF

Phương pháp TF-IDF được sử dụng để chuyển đổi nội dung email thành vector số.

Cấu hình:

- `max_features=5000`
- `stop_words="english"`
- TF-IDF được học trên tập huấn luyện và áp dụng cho tập kiểm tra.

Kết quả tạo ra 5.000 đặc trưng cho mỗi email.

## 6. Các file dữ liệu

| File | Chức năng |
|---|---|
| data/spam_ham_dataset.csv | Dữ liệu gốc từ Kaggle |
| data/processed_emails.csv | Dữ liệu sau tiền xử lý |
| data/data_processed/train_tfidf.csv | Đặc trưng TF-IDF của tập Train |
| data/data_processed/test_tfidf.csv | Đặc trưng TF-IDF của tập Test |

## 7. Thuật toán sử dụng

Ba thuật toán được triển khai trong bài thực hành:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

Các mô hình được đánh giá bằng Accuracy, Precision, Recall, F1-score và Confusion Matrix.

## 8. Kết quả thực nghiệm

| Thuật toán | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 95,30% | 88,92% | 95,90% | 92,28% |
| Logistic Regression | 97,90% | 94,44% | 98,63% | 96,49% |
| Linear SVM | 98,60% | 97,29% | 97,95% | 97,62% |

Linear SVM đạt Accuracy và F1-score cao nhất trong ba thuật toán được thử nghiệm trên tập kiểm tra.

## 9. Kết luận
- Bài LAB1 đã xây dựng thành công mô hình phân loại email Spam và Not Spam từ dữ liệu Kaggle.
- Quá trình tiền xử lý và áp dụng TF-IDF giúp chuyển đổi nội dung email thành dữ liệu phù hợp cho Machine Learning.
- Cả ba thuật toán Naive Bayes, Logistic Regression và Linear SVM đều mang lại kết quả phân loại khả quan.
- Trong đó, Linear SVM đạt độ chính xác cao nhất với 98,60%, cho thấy hiệu quả nổi bật trên tập dữ liệu kiểm tra.
- Kết quả thực nghiệm là nền tảng để tiếp tục cải thiện mô hình và phát triển ứng dụng lọc thư rác trong thực tế.