# Nội dung 15 slide và lời thuyết trình

## Slide 1: Predicting Product Sales

Dự đoán lượng bán sản phẩm bằng Machine Learning
Nhóm / Sinh viên / MSSV / Giảng viên: …

**Lời thuyết trình:** Kính chào thầy cô. Nhóm trình bày bài toán dự đoán lượng bán theo sản phẩm mỗi ngày. Chúng em xây dựng toàn bộ quy trình trên dữ liệu giao dịch thật, từ tiền xử lý đến so sánh mô hình và demo ứng dụng.


## Slide 2: Giới thiệu đề tài

Bán lẻ trực tuyến · Hỗ trợ lập kế hoạch tồn kho
Mẫu dự đoán: một mã hàng × một ngày
Đơn vị: sản phẩm/ngày, không phải GBP

**Lời thuyết trình:** Nếu ước lượng được lượng bán ngày tiếp theo, doanh nghiệp có thêm thông tin để chuẩn bị hàng. Đồ án chỉ dự đoán sản lượng quan sát, chưa tối ưu tồn kho bằng hàm chi phí hay dự đoán nhu cầu bị mất khi hết hàng.


## Slide 3: Mục tiêu

Quy trình tái lập · Không rò rỉ dữ liệu
Bốn mô hình và baseline
So sánh validation, đánh giá test, triển khai Streamlit

**Lời thuyết trình:** Ba mục tiêu chính là tạo quy trình đúng về thời gian, so sánh bốn mô hình bằng cùng giao thức và triển khai ứng dụng dễ demo. Điểm test chỉ được xem sau khi khóa lựa chọn bằng validation.


## Slide 4: Dataset

UCI Online Retail · Chen (2015) · CC BY 4.0
541,909 dòng gốc, 8 cột
20 mã chọn từ 60 ngày đầu; 6,260 product-day

**Lời thuyết trình:** Nguồn UCI được đề bài gợi ý. Các cột gồm mã hóa đơn, mã hàng, mô tả, lượng, ngày, giá, khách và quốc gia. Chỉ lấy Anh và chọn danh mục từ giai đoạn khởi tạo để không nhìn tương lai. Nguồn không có quảng cáo hay giảm giá nên không tạo thêm cột giả.


## Slide 5: Phân tích dữ liệu

39.40% mẫu train có lượng bán bằng zero
Đỉnh tổng lượng bán train: 2011-04-18
Tương quan giá lịch sử/lượng bán: -0.0774

**Lời thuyết trình:** Trong train, 39.40% product-day không có lượng bán ghi nhận. Ngày có tổng lượng bán lớn nhất là 2011-04-18. Tương quan Pearson giữa giá lịch sử và lượng bán bằng -0.0774; giá này trộn nhiều mã hàng và không thể diễn giải nhân quả. Tháng có lượng bán trung bình/product-day lớn nhất trong train là tháng 4 (61.853). Chỉ có khoảng một năm dữ liệu nên chưa đủ chứng minh mùa vụ lặp qua nhiều năm. Đặc trưng có permutation importance lớn nhất trên mẫu train là StockCode (7.0338 RMSE).


## Slide 6: Tiền xử lý

Lọc hủy đơn/giá và lượng không dương
Giữ duplicates có thể hợp lệ; thống kê rõ
Impute → clip X → scale; one-hot mã hàng
Tất cả fit riêng trong từng fold

**Lời thuyết trình:** Không có ID dòng nên không xóa trùng một cách máy móc. Pipeline học median, ngưỡng phân vị và scaler trên train của từng fold. Nhãn test và những đợt bán lớn không bị cắt, giúp phản ánh đúng sai số.


## Slide 7: Feature Engineering

Lag1=y(t−1), Lag7=y(t−7)
Mean7/Mean28: trung bình lịch sử shift(1)
Giá gần nhất trước t · Tháng/quý/thứ/ngày năm

**Lời thuyết trình:** Điểm quan trọng là shift trước rolling để không đưa y của ngày cần dự đoán vào X. Biến lịch biết trước được từ ngày dự đoán. Giá là giá đã quan sát trước t, không phải giá giả định của một chiến dịch. Không tính CLV hay rating khi thiếu dữ liệu.


## Slide 8: Linear Regression

y_hat = beta0 + tổng beta_j*x_j
Bình phương tối thiểu · fit_intercept True/False
Nhanh, dễ giải thích; khó học phi tuyến

**Lời thuyết trình:** Beta0 là hệ số chặn, beta_j là trọng số của đặc trưng sau biến đổi. Mô hình tối thiểu hóa tổng bình phương lỗi. Đây là đối chứng đơn giản để xem những thuật toán cây có cải thiện được quan hệ phi tuyến hay không.


## Slide 9: Decision Tree

Chia ngưỡng để giảm tổng bình phương lỗi
Lá dự đoán trung bình nhãn
Depth 4/8; leaf 5/15

**Lời thuyết trình:** Cây chia dữ liệu thành những vùng có lượng bán gần nhau. Độ sâu và số mẫu tối thiểu mỗi lá kiểm soát độ phức tạp. Cây dễ minh họa nhưng nhạy với dữ liệu và có nguy cơ overfit nếu quá sâu.


## Slide 10: Random Forest

Trung bình 100 cây bootstrap
Depth 6/12; leaf 3/10
Giảm phương sai, học tương tác; tốn tài nguyên

**Lời thuyết trình:** Random Forest dùng bagging: học nhiều cây trên mẫu bootstrap rồi lấy trung bình. Các tham số giới hạn cây nhằm phù hợp laptop. Ở cấu hình mặc định regressor, max_features là 1.0; ngẫu nhiên ở đây chủ yếu đến từ bootstrap.


## Slide 11: Gradient Boosting

F_m = F_(m−1) + eta*h_m
80/140 cây; depth 2/3; eta=0.1
Học tuần tự để sửa sai số

**Lời thuyết trình:** Boosting xây cây mới theo hướng giảm loss của mô hình hiện tại. Với loss bình phương, cây học phần dư. Khác với rừng trung bình các cây, boosting cộng dần những hiệu chỉnh và có thể nhạy ngoại lệ.


## Slide 12: Huấn luyện

Train: 5,000 · Test: 1,260
3 fold expanding-window theo ngày
GridSearchCV tối ưu RMSE validation
Rolling one-day-ahead

**Lời thuyết trình:** Tất cả sản phẩm cùng ngày nằm cùng fold. Trong đánh giá, sau khi ngày đã kết thúc thì số bán thật của ngày đó được dùng cho dự đoán ngày kế tiếp. Vì vậy đây là rolling một ngày, không phải dự báo nhiều ngày ngay từ đầu test. Test không tham gia tinh chỉnh.


## Slide 13: Đánh giá và so sánh

Chọn: Linear Regression
CV RMSE: 156.472
Test MAE: 69.128 · RMSE: 220.155
Test R²: 0.074

**Lời thuyết trình:** Mô hình được chọn bằng RMSE validation thấp nhất. Bảng trong báo cáo có đủ MAE, MSE, RMSE, R² cho cả bốn mô hình và baseline. R² không phải tỷ lệ dự đoán đúng. Xem thêm residual để nhận biết lỗi tại các đợt bán lớn, và xem khoảng cách train-validation trước khi nhận xét overfit.


## Slide 14: Demo website

6 trang tiếng Việt · Biểu đồ tương tác
Chọn sản phẩm/ngày → tính lag từ lịch sử → dự đoán
Upload CSV → kiểm tra → tải kết quả

**Lời thuyết trình:** Em sẽ mở tổng quan, lọc dữ liệu và xem bảng so sánh. Sau đó chọn một sản phẩm để dự đoán ngày kế tiếp. Cuối cùng tải CSV mẫu, upload để dự đoán hàng loạt và thử mã sai để minh họa kiểm tra dữ liệu. Ứng dụng hiện chạy cục bộ, chưa phải hạ tầng production.


## Slide 15: Kết luận và phát triển

Quy trình thực nghiệm và demo đã có artifact
Giới hạn: dữ liệu cũ, thiếu tồn kho/marketing
Tiếp theo: dữ liệu mới, baseline thời vụ, mô hình đếm, giám sát

**Lời thuyết trình:** Đồ án tạo được quy trình có thể tái lập và công khai những giới hạn dữ liệu. Để vận hành thật cần cập nhật giao dịch, kiểm định thời gian dài hơn, theo dõi drift và đo chi phí thiếu/thừa hàng. Nhóm xin cảm ơn và sẵn sàng trả lời câu hỏi.
