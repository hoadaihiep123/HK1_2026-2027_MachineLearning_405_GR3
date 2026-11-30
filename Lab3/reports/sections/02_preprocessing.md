## 3. Tiền xử lý

**Quy trình:** clean (dtype, strip, dedupe) → StandardScaler cho 3 đặc trưng chính `age`, `annual_income`, `spending_score` → sensitivity với RobustScaler và với biến giới tính.

**Chuẩn hóa** (Bảng 3, `table03_tong_ket_chuan_hoa.csv`; Hình 7):

- Sau StandardScaler, mean ≈ 0 và std ≈ 1 cho cả ba đặc trưng (assert trong notebook pass với sai số 1e-8).
- RobustScaler (median/IQR) được dùng làm sensitivity; vì dữ liệu gần như không có outlier nên kết quả clustering khác biệt không đáng kể.

**Độ nhạy với giới tính** (Bảng 4, `table04_do_nhay_gioi_tinh.csv`):

| Bộ đặc trưng | k | Silhouette | DBI | ARI |
|---|---|---|---|---|
| Không giới tính | 3 | 0.3578 | 1.0503 | — |
| Có giới tính | 3 | 0.2595 | 1.3574 | 0.320 |
| Không giới tính | 5 | **0.4166** | **0.8746** | — |
| Có giới tính | 5 | 0.3041 | 1.1672 | 0.685 |

Thêm `gender_male` vào ma trận đặc trưng làm silhouette **giảm rõ** (0.4166 → 0.3041 tại k=5) vì biến nhị phân sau khi scale có trọng số ngang ba biến liên tục, khiến cụm bị chia máy móc theo giới tính (ARI 0.320 ở k=3 tức gán nhãn khác hẳn). **Kết luận: giữ 3 đặc trưng chính, giới tính chỉ dùng để mô tả hồ sơ cụm.**

**Quy ước:** không train/test split — clustering không có nhãn; scaler fit trên toàn bộ 200 điểm và được lưu lại (`outputs/models/scaler_standard.joblib`) để scale khách hàng mới về cùng thang đo khi triển khai.

**Hình/bảng:** `fig07_so_sanh_chuan_hoa.png`, `table03_tong_ket_chuan_hoa.csv`, `table04_do_nhay_gioi_tinh.csv`.
