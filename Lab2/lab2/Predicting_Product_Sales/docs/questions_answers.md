# Câu hỏi bảo vệ đồ án

1. **Đây là hồi quy hay phân loại?** Hồi quy vì y là tổng số lượng bán của một mã hàng trong ngày, có giá trị số. Dù nhãn nguyên, dự đoán là kỳ vọng số thực.
2. **Doanh số có phải doanh thu?** Trong đồ án, doanh số được định nghĩa là sản lượng bán, sản phẩm/ngày. Không nhân giá với Quantity để rồi dùng Quantity làm X, vì như vậy rò rỉ nhãn.
3. **Vì sao không chia random 80:20?** Bài toán dự đoán tương lai; random có thể đưa ngày sau vào train khi dự đoán ngày trước. Chia theo ngày cũng giữ các sản phẩm cùng ngày cùng tập.
4. **Tại sao random_state=42?** Để tái lập cây, rừng và boosting cùng các bước lấy mẫu. Không cần seed cho chia thời gian xác định.
5. **Có dùng test làm lag không?** Chỉ dùng giá trị thực của các ngày test đã kết thúc để dự đoán ngày sau trong giao thức rolling one-day-ahead. Không dùng ngày hiện tại/tương lai. Đây không phải dự báo toàn bộ test tại một thời điểm cố định.
6. **Vì sao shift trước rolling?** Mean7(t)=mean(y(t−7)…y(t−1)); rolling không shift sẽ chứa y(t), làm leakage trực tiếp.
7. **Chọn top sản phẩm có leakage không?** Chọn bằng 60 ngày khởi tạo, trước mọi ngày train/test; không xếp hạng theo toàn bộ dữ liệu.
8. **Pipeline giúp gì?** Mỗi fold chỉ fit median, phân vị clipping, scaler và one-hot trên train fold; validation đi qua transform đã fit.
9. **Chuẩn hóa có cần cho cây không?** Cây không cần scale để chia ngưỡng. Dự án dùng chung pipeline cho đơn giản; scale hỗ trợ linear và giúp so sánh nhất quán.
10. **Công thức hồi quy tuyến tính?** y_hat=beta0+sum(beta_j*x_j). beta0 là hệ số chặn; beta_j là tác động tuyến tính có điều kiện trên biểu diễn đặc trưng.
11. **Cây chọn split thế nào?** Tìm đặc trưng/ngưỡng làm giảm sai số bình phương trong các nút con. Lá dự đoán trung bình nhãn train tại lá.
12. **max_depth và min_samples_leaf?** Độ sâu tối đa và số mẫu tối thiểu ở lá; giới hạn độ phức tạp, giúp giảm phương sai/overfit.
13. **Rừng khác cây?** Rừng trung bình nhiều cây bootstrap. Tăng số cây thường giảm dao động nhưng tăng thời gian/bộ nhớ; không bảo đảm hết overfit.
14. **Bagging khác boosting?** Bagging học các cây trên mẫu bootstrap rồi trung bình; boosting học tuần tự để sửa sai số mô hình trước.
15. **Learning rate là gì?** eta kiểm soát đóng góp mỗi cây boosting; nhỏ thường cần nhiều cây hơn. Đồ án giữ 0.1 để hạn chế lưới tìm kiếm.
16. **MSE khác RMSE?** RMSE là căn MSE, cùng đơn vị nhãn; MSE có đơn vị bình phương. Cả hai phạt lỗi lớn mạnh hơn MAE.
17. **R² âm có nghĩa gì?** Tổng bình phương lỗi lớn hơn cách dự đoán trung bình nhãn của tập đang đánh giá. Không phải lỗi tính toán tự thân.
18. **Vì sao ưu tiên RMSE?** Sai số lớn trong đột biến lượng bán có thể gây lệch kế hoạch tồn kho; RMSE phạt mạnh các trường hợp đó. Chưa có hàm chi phí kinh doanh để tối ưu trực tiếp.
19. **Làm sao phát hiện overfit?** Xem train so với validation từng fold; khoảng cách lớn là dấu hiệu. Thay đổi mùa vụ cũng gây chênh lệch, cần phân tích thêm trước khi kết luận.
20. **Underfit là gì?** Mô hình thiếu khả năng biểu diễn, train và validation cùng kém; cũng có thể do thiếu biến giải thích. So với baseline để tránh kết luận cảm tính.
21. **Sao giữ outlier của y?** Đơn hàng lớn có thể hợp lệ. Không có căn cứ nghiệp vụ để cắt; cắt test có thể che giấu lỗi quan trọng. Chỉ giảm tác động X cực đoan bằng ngưỡng học từ train.
22. **Sao không xóa duplicates?** Không có ID dòng; hai dòng giống nhau có thể mua lặp thật. Đếm và công khai thay vì mặc định xóa.
23. **Mean7 có phải popularity?** Chỉ là proxy cho mức bán gần đây. Không phải đánh giá sao hay số review vì nguồn không có những cột đó.
24. **Vì sao thiếu CLV/holiday/marketing?** Không đủ thông tin và chưa tích hợp lịch nghỉ chính thức; không tạo cột thiếu căn cứ. CustomerID có nhưng bài toán product-day hiện không cần CLV.
25. **Có dự đoán sản phẩm mới?** UI từ chối mã ngoài danh mục; one-hot unknown hỗ trợ kỹ thuật nhưng không có nghĩa đã kiểm định cold-start.
26. **Tại sao số ngày không giao dịch là zero?** Zero là lượng bán quan sát trong nhật ký đầy đủ ngày, không phải khẳng định nhu cầu zero. Hết hàng/đóng cửa không được phân biệt.
27. **Importance có nói tăng quảng cáo sẽ tăng bán không?** Không. Permutation chỉ đo độ suy giảm chất lượng mô hình khi xáo trộn cột; không đo tác động nhân quả.
28. **Chọn best bằng test được không?** Không; khóa best theo mean CV RMSE trước khi tính test metrics cho bảng so sánh.
29. **Sao chưa production?** Đây là Streamlit demo cục bộ; production cần dữ liệu cập nhật, giám sát drift, logging, bảo mật, kiểm định chi phí và quy trình vận hành.
30. **Nếu mô hình cho số âm?** Giữ nguyên trong metrics, cảnh báo ở UI. Có thể nghiên cứu Poisson/Tweedie hoặc xử lý hậu kỳ được khóa trước và đánh giá lại riêng.
