# BÁO CÁO LAB1: PHÂN LOẠI EMAIL SPAM VÀ NOT SPAM

**Sinh viên:** [Điền tên]  
**MSSV:** [Điền MSSV]  
**Lớp/Nhóm:** [Điền]  

## 1. Mục tiêu

Xây dựng mô hình học máy phân loại email **Spam / Not Spam** từ bộ dữ liệu Kaggle, hoàn thành đủ 4 bước của đề bài: tiền xử lý → huấn luyện → đánh giá → triển khai (phân loại email mới).

## 2. Dữ liệu

- Nguồn: [Spam Mails Dataset – Kaggle](https://www.kaggle.com/datasets/venky73/spam-mails-dataset) — file `data/raw/spam_ham_dataset.csv`.
- Ban đầu **5.171 email** (Ham 3.672 / Spam 1.499, ≈29,0% spam); không có dòng trùng lặp.
- Loại 178 dòng thiếu dữ liệu → còn **4.993 email** (Ham 3.531 / Spam 1.462).
- Chia **80/20 phân tầng** (random_state=42): **3.994 train / 999 test**.

## 3. Phương pháp

1. **Tiền xử lý** (`src/proc_data.py` – hàm `clean_text`): chữ thường → bỏ thẻ HTML → bỏ dấu câu, chữ số → chuẩn hoá khoảng trắng. Nhãn mã hoá Ham = 0, Spam = 1.
2. **Đặc trưng TF-IDF**: tối đa 5.000 đặc trưng, loại English stop words, **fit chỉ trên tập train** (tránh rò rỉ dữ liệu sang tập test).
3. **Mô hình**: Multinomial Naive Bayes, Logistic Regression (max_iter=1000), Linear SVM.
4. **Tinh chỉnh siêu tham số**: GridSearchCV (cv=3, scoring=F1).
5. **Đánh giá**: Accuracy, Precision, Recall, F1-score và Confusion Matrix trên tập test.

## 4. Kết quả

| Thuật toán | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 95,30% | 88,92% | 95,90% | 92,28% |
| Logistic Regression | 97,90% | 94,44% | 98,63% | 96,49% |
| **Linear SVM** | **98,60%** | **97,29%** | **97,95%** | **97,62%** |

**Linear SVM đạt kết quả tốt nhất**: phân loại đúng 985/999 email (sai 14).

**Confusion Matrix – Linear SVM** (thực tế × dự đoán):

| Thực tế \ Dự đoán | Ham | Spam |
|---|---:|---:|
| Ham | 698 | 8 |
| Spam | 6 | 287 |

Trong đó: 8 email Ham bị nhầm thành Spam (false positive) và 6 email Spam bị bỏ sót (false negative).

**Tinh chỉnh bằng GridSearchCV** (cv=3, scoring=F1):

- Naive Bayes: `alpha=1.0` — giữ nguyên, F1 test 92,28%.
- Logistic Regression: `C=10.0` — F1 test tăng từ 96,49% lên **97,97%**.
- Linear SVM: `C=1.0` — giữ nguyên, F1 test 97,62%.

Biểu đồ kết quả:

- Phân bố nhãn: `outputs/figure_01_label_distribution.png`
- So sánh 3 mô hình: `outputs/figure_02_model_comparison.png`
- Confusion Matrix 3 mô hình: `outputs/figure_03_confusion_matrices.png`

## 5. Triển khai (Deployment)

- Đóng gói TF-IDF + Linear SVM vào **`outputs/spam_models.joblib`** — dùng lại không cần huấn luyện lại.
- Hàm `proc_data.predict_email(bundle, texts)` nhận văn bản email thô, tự làm sạch rồi trả về `SPAM` / `NOT SPAM`.
- Đã thử nghiệm với 3 email mẫu chưa từng xuất hiện: 2 spam + 1 ham — kết quả dự đoán đúng.

## 6. Nhận xét và kết luận

- Cả 3 thuật toán đều đạt trên 95% Accuracy; **Linear SVM** cân bằng Precision/Recall tốt nhất (F1 97,62%) → phù hợp làm bộ lọc spam.
- TF-IDF 5.000 đặc trưng + loại stop words đủ tốt cho bài toán; GridSearchCV chỉ cải thiện nhẹ Logistic Regression → tham số mặc định gần tối ưu.
- Hạn chế: chưa dùng ensemble; 14 lỗi còn lại chủ yếu do email spam viết giống văn phong thông thường (và ngược lại).
- Hướng phát triển: ensemble methods (Voting/Stacking), mở rộng n-gram/max_features, thử nghiệm trên dữ liệu email thật.

## 7. Tài liệu tham khảo

- Kaggle – Spam Mails Dataset: https://www.kaggle.com/datasets/venky73/spam-mails-dataset
- Scikit-learn User Guide — Text feature extraction & classification.
