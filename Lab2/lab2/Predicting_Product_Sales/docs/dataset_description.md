# Dữ liệu và phạm vi dự đoán

Nguồn: Daqing Chen (2015), **Online Retail**, UCI Machine Learning Repository, DOI https://doi.org/10.24432/C5BW33.

- Trang nguồn: https://archive.ics.uci.edu/dataset/352/online-retail
- Tải ZIP chính thức: https://archive.ics.uci.edu/static/public/352/online+retail.zip
- Giấy phép dữ liệu: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Ghi công tác giả khi chia sẻ dữ liệu và các biến thể đã xử lý.
- Dữ liệu giao dịch nhà bán lẻ trực tuyến tại Anh, giai đoạn 2010–2011. Số dòng, thiếu dữ liệu, hash SHA-256 thực tế được ghi khi chạy tại `results/data_quality.json`.

| Cột nguồn | Ý nghĩa | Xử lý |
|---|---|---|
| InvoiceNo | Mã hóa đơn, tiền tố C là hủy | Loại hóa đơn hủy; không làm X |
| StockCode | Mã hàng | Định danh sản phẩm; OneHotEncoder |
| Description | Tên/mô tả hàng | Danh mục hiển thị; lấy từ 60 ngày đầu |
| Quantity | Số lượng mỗi dòng giao dịch | Cộng thành UnitsSold theo sản phẩm-ngày |
| InvoiceDate | Thời gian giao dịch | Chuẩn hóa về ngày, tạo lịch |
| UnitPrice | Giá một đơn vị, GBP | Median trong ngày; chỉ giá của ngày trước được dùng |
| CustomerID | Mã khách, có thể thiếu | Không dùng; không loại dòng chỉ vì thiếu mã khách |
| Country | Quốc gia khách | Chỉ lấy United Kingdom |

## Bài toán

Một mẫu là một mã sản phẩm × một ngày lịch. Nhãn `UnitsSold` là tổng Quantity dương trong ngày, đơn vị sản phẩm/ngày, **không phải doanh thu GBP**. Chỉ lấy hàng có mã dạng 5 chữ số và tùy chọn một hậu tố chữ; loại mã dịch vụ, giá không dương, lượng không dương, hủy đơn và ngày cuối chưa đầy đủ.

Chọn 20 sản phẩm có tổng lượng bán cao nhất trong **60 ngày đầu** rồi khóa danh mục. 60 ngày này chỉ để chọn danh mục và làm lịch sử khởi tạo, không dùng làm mẫu huấn luyện. Không chọn top sản phẩm bằng toàn bộ dữ liệu vì sẽ nhìn tương lai. Nếu thiếu giao dịch một ngày, đặt lượng bán quan sát bằng 0; đây là tổng hợp từ nhật ký, không phải tạo khách hàng/đơn hàng giả. Không biết sản phẩm có còn được bán hay bị hết hàng.

Giữ các dòng nguồn trùng hoàn toàn: không có ID dòng để phân biệt lỗi sao chép và mua lặp. Ghi số trùng và giới hạn này trong báo cáo. Thiếu ngày/giá/lượng cần cho nhãn thì loại theo quy tắc xác định trước; thiếu X được impute trong từng fold.

## Đặc trưng

| Đặc trưng | Công thức tại ngày t | Vai trò |
|---|---|---|
| PriceHistory | Giá median của ngày giao dịch gần nhất trước t | Bối cảnh giá đã quan sát; không phải giá tương lai |
| Lag1 | y(t−1) | Mức bán gần nhất |
| Lag7 | y(t−7) | Chu kỳ tuần |
| Mean7 | trung bình y(t−7)…y(t−1) | Xu hướng tuần, độ phổ biến lịch sử |
| Mean28 | trung bình y(t−28)…y(t−1) | Làm mượt xu hướng tháng |
| Month, Quarter | tháng, quý của t | Mùa vụ từ lịch biết trước |
| DayOfWeek, DayOfYear | thứ (0=thứ Hai), ngày trong năm | Chu kỳ tuần/năm |
| StockCode | mã hàng | Khác biệt nền giữa các sản phẩm |

Không tạo tuổi, giới tính, danh mục, quảng cáo, chiến dịch, giảm giá, rating, reviews, CLV hay holiday vì nguồn thiếu thông tin cần thiết hoặc dự án chưa tích hợp lịch nghỉ được kiểm chứng. Mean7 là chỉ báo lượng bán lịch sử, không được gọi là rating/review.

## Giao thức thời gian

Giữ khoảng 80% số ngày đầu làm train, 20% cuối làm test. Tất cả sản phẩm cùng ngày nằm cùng tập. Trong train sử dụng 3 fold expanding window trên ngày riêng biệt, không chia trực tiếp theo chỉ số dòng. Lag và rolling đều shift một ngày trước khi tính. Quy tắc giữ/loại dòng không học từ nhãn tương lai; imputer, clipping, scaler, encoder chỉ fit trên train của từng fold.

Đánh giá **rolling one-day-ahead**: sau khi một ngày thực sự kết thúc, lượng bán thực của ngày đó được phép dùng cho ngày kế tiếp, kể cả trong validation/test. Không thể hiểu kết quả là dự báo toàn bộ test ngay tại đầu kỳ. UI chỉ nhận ngày lịch sử đủ 28 ngày trước đó hoặc đúng ngày kế tiếp sau cuối lịch sử. Muốn dự báo xa hơn phải cập nhật giao dịch thực; chưa triển khai suy diễn đệ quy.
