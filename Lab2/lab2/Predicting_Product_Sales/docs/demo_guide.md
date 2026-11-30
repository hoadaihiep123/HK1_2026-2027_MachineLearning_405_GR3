# Kịch bản demo (5–7 phút)

1. Kích hoạt venv, chạy `python -m streamlit run app.py`. Giới thiệu mục tiêu tối ưu tồn kho qua dự đoán lượng bán ngày kế tiếp.
2. Tổng quan: nêu số mẫu thực, đơn vị sản phẩm/ngày, mốc train/test. Giải thích mô hình chọn bằng CV, chưa dùng test để lựa chọn.
3. Phân tích: chọn vài mã sản phẩm, đổi khoảng ngày, xem theo thời gian, boxplot và tương quan. Giải thích đột biến không tự động là lỗi; không có dữ liệu quảng cáo để vẽ biểu đồ quảng cáo.
4. So sánh: đọc CV_RMSE và test RMSE. Giải thích RMSE nhạy lỗi lớn; R² không phải độ chính xác phần trăm. Xem actual/predicted và residual.
5. Dự đoán: chọn một mã và ngày kế tiếp sau ngày cuối dữ liệu. Nhấn dự đoán, nêu kết quả là số thực kỳ vọng, đơn vị sản phẩm/ngày, không phải doanh thu.
6. Hàng loạt: tải mẫu CSV, tải ngược lên ứng dụng, xem bảng và tải kết quả. Thử đổi mã thành UNKNOWN để minh họa kiểm tra đầu vào.
7. Thuật toán: minh họa bagging so với boosting, giải thích feature shift(1) chống leakage.

Nếu máy demo không có mạng, chuẩn bị Excel gốc, artifact và venv trước. UI không cần truy cập mạng khi đã có artifact. Không tải joblib từ người lạ. Muốn dự đoán thời điểm hiện tại cần giao dịch mới và huấn luyện/kiểm định lại; không dùng mô hình năm 2011 để cam kết kết quả hiện nay.
