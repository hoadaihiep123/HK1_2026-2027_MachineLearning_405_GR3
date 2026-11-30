# DỰ ĐOÁN DOANH SỐ BÁN SẢN PHẨM BẰNG MACHINE LEARNING

Trường: … | Khoa: … | Học phần: …

Giảng viên: … | Nhóm: … | Sinh viên và MSSV: … | Lớp: … | Ngày nộp: …

## Mục lục

1. Tổng quan đề tài
2. Cơ sở lý thuyết
3. Mô tả và phân tích dataset
4. Tiền xử lý và Feature Engineering
5. Xây dựng và huấn luyện mô hình
6. Đánh giá và so sánh
7. Triển khai website
8. Kết luận và hướng phát triển

## Lời mở đầu

Dự báo lượng bán hỗ trợ lập kế hoạch tồn kho và phân bổ nguồn lực. Đồ án xây dựng quy trình có thể tái tạo từ dữ liệu giao dịch công khai, so sánh mô hình và trình bày kết quả qua ứng dụng. Kết quả được tạo từ huấn luyện thực tế, không thay bằng số liệu minh họa.

## Chương 1. Tổng quan đề tài

Mục tiêu là ước lượng số sản phẩm bán trong một ngày cho từng mã hàng đã có lịch sử tại thị trường Anh. Một dự đoán tương ứng một sản phẩm-ngày, đơn vị sản phẩm/ngày. Đây là hồi quy sản lượng, không phải doanh thu bằng GBP. Phạm vi demo gồm 20 mã có lượng bán cao trong 60 ngày khởi tạo; không tuyên bố đại diện toàn bộ thị trường.

## Chương 2. Cơ sở lý thuyết Machine Learning

Học có giám sát tìm hàm f(X) gần y trên dữ liệu chưa dùng để fit. Linear Regression tối thiểu hóa tổng bình phương lỗi; Decision Tree chia không gian thành lá; Random Forest trung bình nhiều cây bootstrap; Gradient Boosting học tuần tự để sửa sai số. Baseline là trung bình nhãn train.

Linear: y_hat = beta0 + sum(beta_j*x_j). Forest: y_hat = mean(T_b(x)). Boosting: F_m = F_(m−1) + eta*h_m. Mọi ký hiệu, ưu/nhược điểm và tham số được giải thích đầy đủ trong algorithm_explanation.md, là phụ lục lý thuyết đi kèm.

MAE = mean(abs(y−y_hat)); MSE = mean((y−y_hat)^2); RMSE = sqrt(MSE); R² = 1−SSE/SST. n là số mẫu; SSE là tổng bình phương lỗi; SST là tổng bình phương độ lệch y so với trung bình tập đang đánh giá. MAE/RMSE cùng đơn vị nhãn, MSE có đơn vị bình phương. R² có thể âm và không phải phần trăm đúng.

## Chương 3. Mô tả và phân tích dataset

UCI Online Retail (Chen, 2015), CC BY 4.0; nguồn https://archive.ics.uci.edu/dataset/352/online-retail. File thực có 541,909 dòng, 8 cột. Tệp data_quality.json lưu hash SHA-256, số thiếu, kiểu dữ liệu và 5,268 dòng trùng hoàn toàn.

Sau lọc và tổng hợp có 6,260 product-day được đưa vào chia tập, từ 2011-01-30 đến 2011-12-08. Các cột nguồn là InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID và Country. Xem từ điển đầy đủ ở dataset_description.md.

Trong train, 39.40% product-day không có lượng bán ghi nhận. Ngày có tổng lượng bán lớn nhất là 2011-04-18. Tương quan Pearson giữa giá lịch sử và lượng bán bằng -0.0774; giá này trộn nhiều mã hàng và không thể diễn giải nhân quả. Tháng có lượng bán trung bình/product-day lớn nhất trong train là tháng 4 (61.853). Chỉ có khoảng một năm dữ liệu nên chưa đủ chứng minh mùa vụ lặp qua nhiều năm. Đặc trưng có permutation importance lớn nhất trên mẫu train là StockCode (7.0338 RMSE).

![Phân phối lượng bán train](../results/figures/distribution_UnitsSold.png)

![Lượng bán theo ngày train](../results/figures/sales_over_time.png)

![Tương quan train](../results/figures/correlation.png)

Không có danh mục, quảng cáo, chiến dịch hoặc giảm giá, vì vậy không tạo biểu đồ cho những biến này. EDA chính dùng train để giảm nguy cơ điều chỉnh thiết kế theo test; UI cho phép xem toàn bộ dữ liệu phục vụ trình bày sau đánh giá.

## Chương 4. Tiền xử lý và Feature Engineering

Chỉ giữ giao dịch tại Anh, Quantity>0, UnitPrice>0, hóa đơn không hủy và mã sản phẩm hợp lệ. Bỏ ngày cuối có thể chưa đầy đủ. Chọn top 20 bằng 60 ngày đầu; khóa danh mục trước các mẫu train/test. Giữ dòng trùng vì không có khóa dòng để biết chắc đó là lỗi. Đếm missing/duplicates và thống kê mô tả trước khi xử lý.

Tạo lưới sản phẩm-ngày đầy đủ; ngày không có giao dịch ghi lượng bán quan sát bằng 0. Không biết tồn kho nên zero không đồng nghĩa không có nhu cầu. Không tạo đơn hàng hay khách giả. PriceHistory là giá median gần nhất trước ngày dự đoán; Lag1=y(t−1), Lag7=y(t−7), Mean7=mean(y(t−7)…y(t−1)), Mean28=mean(y(t−28)…y(t−1)). Các biến month, quarter, weekday, day-of-year được tính từ lịch biết trước. Không tính CLV/rating/holiday khi thiếu thông tin hỗ trợ.

ColumnTransformer: median imputation → clip X theo quantile 1%/99% → StandardScaler; nhánh mã dùng most-frequent và OneHotEncoder. Các giá trị median, quantile, trung bình/độ lệch chuẩn chỉ học từ train fold. Không cắt nhãn y và không loại test outlier. Đây là lựa chọn bảo toàn các đợt bán lớn nhưng có thể làm RMSE tăng.

## Chương 5. Xây dựng và huấn luyện mô hình

Train gồm 5,000 mẫu (2011-01-30–2011-10-06); test gồm 1,260 mẫu (2011-10-07–2011-12-08). Tỷ lệ khoảng 80:20 theo số ngày. Ba fold expanding-window trong train, tất cả mã cùng ngày luôn thuộc cùng tập. GridSearchCV tối ưu negative RMSE, chọn mean validation RMSE thấp nhất trước khi tính test.

Linear thử fit_intercept True/False. Tree thử max_depth 4/8, min_samples_leaf 5/15. Forest dùng 100 cây, max_depth 6/12, leaf 3/10. Boosting thử 80/140 cây, depth 2/3, learning_rate 0.1. Seed 42; một CPU. BestParams và thời gian thực nằm trong model_comparison.csv; kết quả từng cấu hình/fold trong cv_results.csv.

Đánh giá rolling one-day-ahead: dữ liệu thực của ngày đã kết thúc được dùng cho ngày tiếp theo trong CV/test. Không dùng nhãn cùng ngày hay ngày sau. Không diễn giải thành dự báo nhiều ngày tại một mốc cố định. Hệ thống chưa tối ưu theo chi phí tồn kho thực tế.

## Chương 6. Đánh giá và so sánh mô hình

| Model | CV_RMSE | Train_RMSE | MAE | MSE | RMSE | R2 | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Regression | 156.4719 | 159.1615 | 69.1282 | 48468.0572 | 220.1546 | 0.0741 | 0.2321 |
| Baseline mean | 158.6378 | 164.5966 | 78.7860 | 53195.9146 | 230.6424 | -0.0162 | 0.8621 |
| Random Forest | 173.4096 | 150.2069 | 67.8368 | 46885.6769 | 216.5310 | 0.1043 | 7.4735 |
| Decision Tree | 174.2075 | 158.1649 | 68.0922 | 47900.6022 | 218.8621 | 0.0849 | 0.6299 |
| Gradient Boosting | 192.0707 | 149.0982 | 77.8560 | 51085.6377 | 226.0213 | 0.0241 | 4.2589 |

Mô hình được chọn: **Linear Regression**, theo CV RMSE. Metrics trong bảng MAE/MSE/RMSE/R² là của test; Train_RMSE và CV_RMSE được ghi riêng. Các kết quả là đầu ra từ pipeline thực tế.

- Linear Regression: train RMSE 159.161; CV RMSE 156.472; chênh -2.690. Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.
- Baseline mean: train RMSE 164.597; CV RMSE 158.638; chênh -5.959. Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.
- Random Forest: train RMSE 150.207; CV RMSE 173.410; chênh 23.203. Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.
- Decision Tree: train RMSE 158.165; CV RMSE 174.207; chênh 16.043. Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.
- Gradient Boosting: train RMSE 149.098; CV RMSE 192.071; chênh 42.973. Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.

Đánh giá underfitting cần đối chiếu baseline cùng tập và mức nhiễu dữ liệu; không thể chỉ dựa vào một điểm số. Chênh lệch validation/test còn phản ánh mùa vụ cuối năm. Không thay cấu hình theo bảng test sau khi đã xem kết quả.

![So sánh RMSE test](../results/figures/comparison_RMSE.png)

![Thực tế và dự đoán](../results/figures/actual_predicted.png)

![Phần dư](../results/figures/residual.png)

![Permutation importance trên train](../results/figures/feature_importance.png)

Permutation importance dùng mẫu train, không dùng test để chọn đặc trưng. Xáo trộn Date có thể tạo tổ hợp lịch/lag không tự nhiên; importance chỉ dùng mô tả thăm dò. Các lag tương quan có thể chia sẻ thông tin.

## Chương 7. Triển khai website dự đoán doanh số

Joblib lưu toàn bộ pipeline calendar/preprocessing/model. Ứng dụng Streamlit có 6 trang: tổng quan, EDA, so sánh, dự đoán đơn, hàng loạt và thuật toán. Dự đoán chỉ nhận mã và ngày; feature được tính tự động từ lịch sử trước ngày đó để tránh nhập lag sai. CSV phải có StockCode/Date, định dạng YYYY-MM-DD, không quá 10.000 dòng, mã thuộc danh mục, có ít nhất 28 ngày lịch sử và không vượt ngày cuối lịch sử+1. Cho phép tải CSV mẫu/kết quả.

Chạy `python -m streamlit run app.py`, truy cập localhost:8501. Đây là triển khai demo cục bộ; chưa có hosting công khai, giám sát drift hoặc đồng bộ dữ liệu mới. Kết quả âm nếu có được giữ trong đánh giá và cảnh báo trong UI, không âm thầm cắt sau khi xem test.

## Chương 8. Kết luận và hướng phát triển

Đã xây dựng quy trình từ dữ liệu thực đến mô hình và ứng dụng, với kết quả được chọn theo validation. Dữ liệu cũ, danh mục cố định, thiếu tồn kho/marketing và chỉ khoảng một năm làm hạn chế khả năng khái quát. Mô hình không hỗ trợ cold-start hay tác động nhân quả của chiến dịch. Hướng phát triển: baseline seasonal-naive mạnh hơn, kiểm định nhiều năm, Poisson/Tweedie cho dữ liệu đếm, khoảng dự báo, kết nối tồn kho và giao dịch mới, backtest theo chi phí, triển khai Streamlit trên hạ tầng Python phù hợp.

## Tài liệu tham khảo

1. Chen, D. (2015). Online Retail [Dataset]. UCI. https://doi.org/10.24432/C5BW33 . Giấy phép CC BY 4.0.
2. Tài liệu Scikit-learn đi kèm bản cài: GridSearchCV, TimeSeriesSplit, Pipeline, ColumnTransformer; xem docstring trực tiếp bằng help() trong môi trường dự án.
3. Đề bài giảng viên: ML project_ Predicting Product Sales.pdf, 3 trang, bản người dùng cung cấp.
4. Mã nguồn và artifact thực nghiệm của đồ án: src/, results/, models/.

## Phụ lục kiểm thử

Xem docs/verification.md và results/test_results.txt để phân biệt kiểm thử đã thực hiện với phần chưa kiểm thử. Xem requirements_checklist.md để đối chiếu 6 bước PDF.
