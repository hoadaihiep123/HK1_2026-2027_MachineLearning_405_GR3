# Biên bản kiểm chứng

Ngày thực hiện: 26/11/2026. Môi trường: Windows, Python 3.12.10, venv riêng. Phiên bản thư viện thực tế khóa trong requirements-lock.txt.

## Đã thực hiện

| Hạng mục | Kết quả / bằng chứng |
|---|---|
| Đọc đề PDF | Đọc đủ 3 trang bằng pypdf; bản trích xuất trong docs/assignment_extracted.txt |
| Tải dữ liệu thực | Excel UCI, 541.909 dòng; hash trong results/data_quality.json |
| Huấn luyện | Đã chạy python -m src.train; 4 mô hình và DummyRegressor; 3 fold thời gian; xuất CV, params, thời gian, metrics |
| Train/test | 5.000 mẫu train, 1.260 test; 20 mã; ngày train kết thúc 2011-10-06, test bắt đầu 2011-10-07 |
| Chọn mô hình | Linear Regression theo CV RMSE 156.471942; khóa lựa chọn trước test |
| Leakage | Test ngày cùng fold, train trước validation, sửa dữ liệu tương lai không thay đổi feature ngày trước, feature inference khớp feature train, scaler khớp fit train |
| Model artifact | Joblib round-trip và dự đoán khớp trong kiểm thử |
| Dự đoán đơn/hàng loạt | Test đầu ra hữu hạn, batch và single khớp, template CSV chạy được |
| Dữ liệu sai | Test thiếu cột, mã lạ, ngày sai, ngày tương lai quá xa, bảng rỗng |
| Streamlit | AppTest mở đủ 6 trang và gửi form dự đoán không có exception |
| HTTP thật | Streamlit bind 127.0.0.1:8501; GET / trả 200; GET /_stcore/health trả ok |
| Notebook | nbconvert --execute --inplace hoàn tất; tất cả code cell đã thực thi, output lưu trong notebook |
| Cú pháp | compileall src, app.py, tests thành công |
| Phụ thuộc | pip check: No broken requirements found |
| Suite cuối | 11 passed; log UTF-8 ở results/test_results.txt; chạy lại bằng python -m src.verify |
| Tài liệu | Báo cáo Markdown/DOCX; PowerPoint 15 slide có speaker notes và ảnh kết quả thật; kiểm tra cấu trúc tệp |

## Chưa kiểm chứng / chưa triển khai

- Chưa kiểm tra trực quan bố cục bằng trình duyệt thật hoặc mở Office để xem từng trang. AppTest không thay thế kiểm tra responsive, màu sắc, khả năng đọc hay thao tác kéo thả file thật.
- Đường upload/download có mã hoàn chỉnh; xử lý CSV/prediction đã được kiểm thử ở backend. Chưa tự động hóa thao tác file uploader/download của trình duyệt.
- Chưa triển khai hosting production, phân quyền người dùng, kết nối dữ liệu bán hàng mới hoặc theo dõi drift.
- Chưa đo độ chính xác với dữ liệu ngoài giai đoạn 2010–2011, sản phẩm mới, thị trường khác hay các can thiệp marketing.
- Chưa kiểm thử cài lại từ đầu trên máy khác. Đã cung cấp bản khóa, link dữ liệu và lệnh tái tạo; venv hiện tại dựa trên Python portable đặt trong workspace để xử lý việc alias Python của máy không chạy được. Khi chuyển máy, tạo venv mới bằng Python cài đặt của máy đó.

## Lưu ý kết quả

Linear Regression có test R² khoảng 0.074: khả năng giải thích biến động còn thấp. Random Forest có test RMSE thấp hơn nhưng không được đổi thành best sau khi xem test. Baseline hiện chỉ là trung bình; chưa có seasonal-naive làm đối chứng mạnh. Kết quả cho rolling one-day-ahead, không phải fixed-origin multi-step. Các nhãn đột biến vẫn được giữ; không cắt test để làm đẹp điểm số.

Máy chủ kiểm thử được dừng sau khi xác nhận HTTP; khởi động lại theo README để demo.
