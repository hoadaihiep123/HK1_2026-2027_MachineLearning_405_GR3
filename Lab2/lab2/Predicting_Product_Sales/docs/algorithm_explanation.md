# Thuật toán và chỉ số

## Ký hiệu chung

$n$ là số mẫu, $p$ là số đặc trưng sau mã hóa, $x_{ij}$ là đặc trưng $j$ của mẫu $i$, $y_i$ là lượng bán thực tế, $\hat y_i$ là dự đoán, $\bar y$ là trung bình nhãn trong tập đang đánh giá.

## Linear Regression

$\hat y_i=\beta_0+\sum_{j=1}^{p}\beta_jx_{ij}$. Mô hình tìm hệ số tối thiểu hóa $\sum_i(y_i-\hat y_i)^2$ bằng bình phương tối thiểu. `fit_intercept` quyết định học hệ số chặn; thử cả True và False bằng CV. StandardScaler đưa biến số về $(x-\mu_{train})/\sigma_{train}$.

Ưu điểm: nhanh, hệ số dễ diễn giải. Nhược điểm: khó biểu diễn phi tuyến, nhạy ngoại lệ và đa cộng tuyến, có thể dự đoán âm. Dùng để đối chiếu mức độ cần thiết của mô hình phức tạp.

## Decision Tree Regressor

Cây chia miền đặc trưng thành các lá $R_m$ rồi dự đoán trung bình nhãn tại mỗi lá: $\hat y(x)=\bar y_{R_m}$. Mỗi phép chia tham lam giảm tổng sai số bình phương trong hai nhánh. `max_depth` giới hạn độ sâu; `min_samples_leaf` yêu cầu số mẫu tối thiểu tại lá. Thử độ sâu 4/8 và lá 5/15.

Ưu điểm: mô tả được tương tác, phi tuyến; dễ minh họa bằng các điều kiện. Nhược điểm: cây sâu dễ overfit, nhạy biến động mẫu, dự đoán dạng bậc thang. Dùng làm mô hình phi tuyến cơ bản.

## Random Forest Regressor

$\hat y(x)=\frac1B\sum_{b=1}^B T_b(x)$. $B$ cây học trên các mẫu bootstrap; chọn ngẫu nhiên tập con đặc trưng tại nút theo `max_features` (mặc định regressor là 1.0). Trung bình nhiều cây giúp giảm phương sai. Cấu hình 100 cây, độ sâu 6/12, lá tối thiểu 3/10, seed 42, một CPU để giảm tài nguyên.

Ưu điểm: học phi tuyến và tương tác, thường bền hơn cây đơn. Nhược điểm: tốn bộ nhớ, khó giải thích từng quyết định và không ngoại suy tốt. Dùng để thử lợi ích của bagging.

## Gradient Boosting Regressor

$F_m(x)=F_{m-1}(x)+\eta h_m(x)$, với $\eta$ là learning rate, $h_m$ là cây học hướng giảm loss. Với loss bình phương, mục tiêu cây mới gần với phần dư $y-F_{m-1}(x)$. Dự án thử 80/140 cây, độ sâu 2/3; learning rate mặc định 0.1.

Ưu điểm: học dần sai số, mô hình phi tuyến mạnh với dữ liệu dạng bảng. Nhược điểm: học tuần tự chậm hơn, có thể overfit và nhạy ngoại lệ. Dùng để thử lợi ích của boosting so với bagging.

## Baseline và lựa chọn

DummyRegressor dự đoán trung bình lượng bán của train tại mọi mẫu. Đây là mức so sánh tối thiểu, chưa phải baseline thời vụ mạnh. Mọi mô hình đều được xét bằng cùng 3 fold theo thời gian. Chọn RMSE validation trung bình thấp nhất, kể cả khi baseline thắng. Test chỉ được dùng sau khi khóa lựa chọn.

## Các chỉ số đánh giá

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| MAE | $\frac1n\sum_i|y_i-\hat y_i|$ | Sai số tuyệt đối trung bình; đơn vị sản phẩm/ngày; nhỏ tốt |
| MSE | $\frac1n\sum_i(y_i-\hat y_i)^2$ | Phạt mạnh lỗi lớn; đơn vị bình phương; nhỏ tốt |
| RMSE | $\sqrt{MSE}$ | Cùng đơn vị với nhãn; nhạy đột biến; nhỏ tốt |
| R² | $1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$ | So với dự đoán trung bình tập đánh giá; gần 1 tốt; có thể âm |

R² không phải phần trăm dự đoán chính xác. Không diễn giải MAE/RMSE thành tỷ lệ khi chưa định nghĩa mẫu số.

## Overfitting và underfitting

RMSE train thấp hơn nhiều RMSE validation là dấu hiệu cần xem xét overfit hoặc thay đổi phân phối; không tự chứng minh overfit. Nếu cả train và validation đều tệ so với baseline thì có thể underfit hoặc thiếu thông tin. Báo cáo hiển thị Train_RMSE, CV_RMSE, test RMSE và độ lệch từng fold trong cv_results.csv để người học đánh giá.

## Tiền xử lý và giải thích

ColumnTransformer tách biến số và mã sản phẩm. Nhánh số dùng median imputation, chặn theo quantile 1%/99% học từ train rồi chuẩn hóa; nhánh mã dùng imputation và OneHotEncoder với unknown=ignore. Mọi bước nằm trong Pipeline để fit lại riêng từng fold. Chặn outlier ở X giúp giảm ảnh hưởng điểm cực đoan; không loại hoặc cắt y nên vẫn đánh giá đầy đủ các đột biến lượng bán. Phân vị cũng được áp dụng lên biến lịch; đây là lựa chọn đơn giản cần cân nhắc cải tiến nếu mùa vụ bị giảm thông tin.

Permutation importance là mức tăng RMSE khi xáo trộn một cột trên mẫu train. Các lag tương quan cao có thể chia sẻ importance. Kết quả chỉ mô tả mô hình, không suy ra quan hệ nhân quả hay hiệu quả marketing.
