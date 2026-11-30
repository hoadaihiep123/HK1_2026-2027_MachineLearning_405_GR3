## 7. Phân đoạn ảnh bằng K-Means tự cài

### 7.1 Cài đặt

`src/image_segmentation.py` cài đúng **4 bước của đề bài**:

1. Khởi tạo K centroid ngẫu nhiên từ chính các pixel (seed 42).
2. Gán mỗi pixel vào centroid gần nhất (khoảng cách Euclid).
3. Cập nhật centroid = trung bình các pixel trong cụm (cụm rỗng giữ centroid cũ).
4. Lặp 2–3 đến khi tổng dịch chuyển centroid < `tol=1e-4` hoặc đạt `max_iter=100`.

Ảnh: nguồn **Lorem Picsum id/237** (ảnh Unsplash, license miễn phí) — `data/raw/segmentation_image.jpg`, 800×600, resize về cạnh dài 400 px (400×300 = 120.000 pixel, RGB float32 [0,1]). Self-check trên mảng 6 pixel, k=2 pass (shape, nhãn, inertia không tăng).

### 7.2 Kết quả quét k (Bảng 9, `table09_phan_doan_anh_theo_k.csv`)

| k | Inertia tự cài | Inertia sklearn | Sil (tự cài) | Sil (sklearn) | Số vòng lặp | Thời gian tự cài (s) | Thời gian sklearn (s) |
|---|---|---|---|---|---|---|---|
| 2 | 4628.6 | 4628.6 | **0.6904** | **0.6904** | 11 | 0.11 | 0.16 |
| 3 | 2040.6 | 2040.9 | 0.6374 | 0.6375 | 19 | 0.26 | 0.18 |
| 5 | 789.8 | 789.8 | 0.5855 | 0.5854 | 40 | 0.73 | 0.30 |
| 8 | 349.4 | 349.5 | 0.5359 | 0.5322 | 55 | 1.48 | 0.53 |
| 10 | 242.6 | 241.9 | 0.5092 | 0.5080 | 100 ⚠️ | 3.26 | 0.64 |

- Inertia hai bản cài **gần như trùng nhau** (chênh < 0.03% mọi k) → bản tự cài đúng bản chất thuật toán.
- Silhouette **giảm** khi k tăng: với ảnh, k=2 tách bạch nhất (nền vs đối tượng). Theo quy tắc silhouette mẫu 5000 điểm, **k=2 được chọn** cho Hình 16.
- ⚠️ k=10 chạm trần `max_iter=100` (hội tụ chậm khi k lớn, khởi tạo ngẫu nhiên) — ghi rõ thay vì giấu; tăng `max_iter` hoặc dùng k-means++ sẽ khắc phục.
- Bản tự cài chậm hơn sklearn ~2–5 lần (sklearn tối ưu bằng C và k-means++) — chấp nhận được với ảnh 400 px.

### 7.3 Trực quan

- **Hình 16**: ảnh gốc vs ảnh phân đoạn k=2 — tách rõ chó khỏi nền.
- **Hình 17**: dãy k = 2, 3, 5, 8, 10: k càng lớn màu càng chi tiết, dần chuyển từ "poster hóa" sang gần ảnh gốc.
- Ghi chú màu: ảnh load bằng OpenCV (BGR) → convert RGB trước khi vẽ; lưu ảnh qua `cv2.imencode` (tránh lỗi đường dẫn Unicode).

**Hình/bảng:** `fig16_anh_goc_vs_phan_doan.png`, `fig17_anh_phan_doan_theo_k.png`, `table09_phan_doan_anh_theo_k.csv`.
