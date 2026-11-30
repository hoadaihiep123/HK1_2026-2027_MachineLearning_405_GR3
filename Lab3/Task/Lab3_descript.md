# Tóm tắt đề bài Lab 3

Nguồn: `ML_Chapter3_new.pdf`, trang 30–31 (Practice Exercise 3 + additional).

## Exercise 3 — Customer segmentation (bắt buộc)

- Dataset: Mall Customer Segmentation (200 dòng × 5 cột: `CustomerID`, `Gender`, `Age`,
  `Annual Income (k$)`, `Spending Score (1-100)`).
  https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
- Yêu cầu:
  1. Data exploration: missing, outliers, distributions.
  2. Visualize scatter plots / histograms.
  3. Feature scaling cho `age`, `annual_income`, `spending_score`.
  4. Chọn clustering algorithm, thử tham số.
  5. Đánh giá bằng silhouette coefficient.
  6. Visualize clusters.

## Practice Exercise 3 — additional: K-Means image segmentation (bắt buộc)

Tự cài K-Means (không dùng sklearn cho phần core) với 4 bước:
1. Chọn ngẫu nhiên K centroid.
2. Gán mỗi pixel vào centroid gần nhất.
3. Cập nhật centroid = trung bình các pixel trong cụm.
4. Lặp 2–3 đến khi hội tụ.

So sánh kết quả với `sklearn.cluster.KMeans` và trực quan hóa ảnh gốc vs ảnh phân đoạn.

## Ghi chú nhóm

- Thuật toán thực hiện: K-Means, Hierarchical, DBSCAN, K-Medoids (đề gợi ý K-Means,
  K-Medoids, DBSCAN, Hierarchical — không bắt buộc hết, nhóm làm đủ 4).
- Ảnh phân đoạn: `data/raw/segmentation_image.jpg` — nguồn
  https://picsum.photos/id/237/800/600 (Lorem Picsum / ảnh Unsplash, dùng miễn phí),
  800×600, đã kiểm tra biến thiên màu cao nhất trong các ứng viên.
- `scikit-learn-extra` 0.3.0 build từ sdist thành công trên Python 3.13.5 (máy có
  MSVC); import cần `setuptools` để có shim `distutils` (Python ≥ 3.12). Nếu trên máy
  khác build lỗi, `src/kmedoids.py` tự fallback sang PAM nội bộ.
