# Đối chiếu 6 yêu cầu trong PDF

PDF gốc có 3 trang, tiêu đề “PRACTICE 2: PREDICTING PRODUCT SALES”. Nội dung PDF là đề bài tham chiếu; yêu cầu thực thi và phạm vi bổ sung đến từ văn bản người dùng.

| Yêu cầu PDF | Triển khai | Bằng chứng |
|---|---|---|
| 1. Data Preparation: missing, outliers, categorical, split | Kiểm tra nguồn, median imputation, quantile clipping X, giữ y cực đoan, one-hot, chia 80:20 theo ngày | src/data_loader.py, preprocessing.py, results/data_quality.json, tests/test_project.py |
| 2. Feature Engineering | Lag1, Lag7, Mean7, Mean28, giá lịch sử, month/quarter/day-of-week/day-of-year | src/feature_engineering.py, data_loader.py, docs/dataset_description.md |
| 3. Model Selection và tuning | Linear, Tree, Forest, Gradient Boosting và Dummy; GridSearchCV, 3 fold theo ngày | src/train.py, results/cv_results.csv |
| 4. Model Training | Huấn luyện pipeline trên train, ghi thời gian, best params và train RMSE | results/model_comparison.csv, models/best_model.joblib |
| 5. Model Evaluation | MAE, MSE, RMSE, R², biểu đồ so sánh, actual/predicted, residual, importance | results/, results/figures/, docs/report.md |
| 6. Model Deployment | Streamlit 6 trang, dự đoán đơn/hàng loạt, kiểm tra CSV, xuất kết quả | app.py, docs/demo_guide.md, tests/test_project.py |

## Phần chỉ đáp ứng trong phạm vi dữ liệu

PDF nêu các loại dữ liệu mong muốn (nhân khẩu, marketing, rating) và ví dụ feature (CLV, popularity), không cung cấp dataset riêng. UCI Online Retail là nguồn được PDF gợi ý. Dự án chỉ dùng cột thực và đặc trưng suy ra hợp lệ; không có dữ liệu để mô phỏng chiến dịch hay sản phẩm mới. Cần nêu giới hạn này khi nộp.

“Production environment” trong PDF: đã tạo ứng dụng demo cục bộ có pipeline inference; **chưa triển khai production công khai** hoặc kết nối hệ thống bán hàng thật. Nếu môn học yêu cầu URL công khai, phần hosting còn cần triển khai trên môi trường hỗ trợ Python/Streamlit. Không coi chạy localhost là hoàn thành production vận hành.

ARIMA/Prophet và recommendation là mục cân nhắc bổ sung, không thuộc 6 bước bắt buộc; chưa triển khai. Mô hình hồi quy với lag theo thời gian đáp ứng so sánh 4 thuật toán theo yêu cầu người dùng.

## Kiểm tra yêu cầu mở rộng

- [x] Code module rõ ràng, đường dẫn tương đối với thư mục dự án, venv và requirements.
- [x] EDA chỉ dùng thuộc tính thật; ảnh lưu results/figures.
- [x] Pipeline + ColumnTransformer; seed 42; không fit preprocessing trên test.
- [x] Lựa chọn bằng validation; ghi kết quả từ chạy thật.
- [x] Tài liệu dataset, thuật toán, báo cáo 8 chương, 15 slide và lời thuyết trình, hỏi đáp.
- [x] Dự đoán đơn và hàng loạt; tải template và kết quả CSV.
- [x] README cài đặt Windows/VS Code và tái tạo dataset/mô hình.
- [ ] Hosting production công khai, tích hợp dữ liệu mới, cold-start, marketing causality.

Kết quả chạy kiểm thử cụ thể xem results/test_results.txt và docs/verification.md; không suy ra kiểm thử đã pass chỉ từ checklist mã nguồn.
