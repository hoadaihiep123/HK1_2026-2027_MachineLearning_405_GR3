# BÁO CÁO BÀI THỰC HÀNH 4

## Dự đoán giá nhà bằng mạng nơ-ron đa tầng (MLP) và so sánh với các mô hình hồi quy truyền thống

| Thông tin | Nội dung |
|---|---|
| **Học phần** | Machine Learning |
| **Bài thực hành** | Practice Exercise 4 |
| **Bộ dữ liệu** | Boston Housing (506 mẫu, 13 đặc trưng) |
| **Mô hình** | MLP, Linear Regression, Decision Tree, Random Forest |
| **Môi trường** | Python 3.13, TensorFlow 2.21, scikit-learn 1.9, pandas 3.0 |
| **Ngày hoàn thành** | 26/11/2026 |
| **Notebook** | `notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb` |

---

## Tóm tắt

Báo cáo trình bày quy trình xây dựng mô hình **MLP 13 → 32 → 16 → 1** để dự đoán giá nhà trung vị (`MEDV`, đơn vị nghìn USD) trên bộ dữ liệu Boston Housing, sau đó so sánh với **Linear Regression**, **Decision Tree** và **Random Forest** trên cùng tập train/test.

Kết quả chính:

- **MLP:** MSE = **12.62**, RMSE = **3.55**, MAE = **2.45**, R² = **0.8280**.
- **Random Forest** dẫn đầu: MSE = **7.89**, RMSE = **2.81**, MAE = **2.04**, R² = **0.8924**.
- **Decision Tree** overfit: R² train = **1.0000** nhưng R² test chỉ **0.7571**.
- **Linear Regression** underfit: R² test = **0.6688**.

Random Forest vượt trội nhờ học được quan hệ phi tuyến và tương tác giữa các đặc trưng, đồng thời bagging nhiều cây giảm phương sai — lợi thế rõ rệt trên tập dữ liệu nhỏ. MLP đứng thứ hai và còn nhiều dư địa cải thiện nếu tinh chỉnh siêu tham số, thêm regularization và tách validation set riêng.

Toàn bộ pipeline huấn luyện được đóng gói trong `src/train.py`; model, hình, bảng và log được lưu tự động vào `outputs/`.

---

## 1. Giới thiệu

### 1.1. Bài toán

Cho 13 đặc trưng mô tả một khu vực nhà ở quanh Boston (tỷ lệ tội phạm, số phòng, thuế, khoảng cách tới trung tâm việc làm, % dân số thu nhập thấp, ...), dự đoán **giá trị trung vị của nhà tự sở hữu** (`MEDV`) tại khu vực đó.

Đây là bài toán **hồi quy có giám sát** với biến mục tiêu liên tục. Mục tiêu là xây dựng một hàm ánh xạ:

$$
f: \mathbb{R}^{13} \rightarrow \mathbb{R}, \qquad \hat{y} = f(\mathbf{x})
$$

sao cho sai số giữa $\hat{y}$ và giá thực tế $y$ là nhỏ nhất trên dữ liệu chưa từng thấy.

### 1.2. Mục tiêu

1. Tải và tiền xử lý dữ liệu đúng chuẩn, tránh rò rỉ dữ liệu.
2. Xây dựng, huấn luyện và đánh giá MLP bằng TensorFlow/Keras.
3. Trực quan hóa quá trình học (learning curves) và chất lượng dự đoán (scatter plot).
4. So sánh MLP với ba mô hình hồi quy truyền thống trên cùng tập test.
5. Giải thích nguyên nhân mô hình tốt nhất vượt trội và đề xuất hướng cải thiện.

### 1.3. Phạm vi

Báo cáo tập trung vào **một lần chia train/test 80–20** theo yêu cầu bài tập. Các kỹ thuật nâng cao hơn (K-fold cross-validation, KerasTuner, stacking) được đề xuất ở phần hướng cải thiện nhưng chưa triển khai.

---

## 2. Dữ liệu

### 2.1. Nguồn dữ liệu

`load_boston()` đã bị **loại bỏ khỏi scikit-learn từ phiên bản 1.2** vì lý do đạo đức dữ liệu. Notebook sử dụng hàm `load_boston_housing()` với 4 tầng dự phòng:

1. **Cache cục bộ:** `data/raw/boston_housing.csv` — chạy offline, tái lập tuyệt đối.
2. **OpenML:** `fetch_openml(name="boston", version=1, as_frame=True)` — giữ nguyên 13 đặc trưng gốc.
3. **GitHub mirror** của bộ dữ liệu gốc — dự phòng khi OpenML không truy cập được.
4. **California Housing:** `fetch_california_housing()` — phương án cuối, đảm bảo notebook luôn chạy được.

Trong lần chạy này, dữ liệu được tải thành công từ **OpenML** và được lưu lại vào `data/raw/boston_housing.csv`.

### 2.2. Mô tả biến

| Ký hiệu | Ý nghĩa |
|---|---|
| `CRIM` | Tỷ lệ tội phạm bình quân đầu người theo thị trấn |
| `ZN` | Tỷ lệ đất dân cư có diện tích > 25,000 sq.ft. |
| `INDUS` | Tỷ lệ diện tích đất phi bán lẻ |
| `CHAS` | 1 nếu giáp sông Charles, ngược lại 0 |
| `NOX` | Nồng độ oxit nitric |
| `RM` | Số phòng trung bình mỗi nhà |
| `AGE` | Tỷ lệ nhà xây trước năm 1940 |
| `DIS` | Khoảng cách có trọng số tới 5 trung tâm việc làm |
| `RAD` | Chỉ số tiếp cận đường cao tốc |
| `TAX` | Thuế tài sản trên mỗi $10,000 |
| `PTRATIO` | Tỷ lệ học sinh/giáo viên |
| `B` | $1000(Bk - 0.63)^2$, với $Bk$ là tỷ lệ dân số da đen |
| `LSTAT` | % dân số có thu nhập thấp |
| **`MEDV`** | **Biến mục tiêu** — giá nhà trung vị (nghìn USD) |

> **Lưu ý đạo đức:** `B` được xây dựng từ thành phần chủng tộc, có vấn đề về công bằng. Báo cáo giữ nguyên để bám sát bài tập; trong ứng dụng thực tế nên loại bỏ hoặc thay bằng dữ liệu phù hợp.

### 2.3. Thống kê mô tả

| Chỉ số | `MEDV` (nghìn USD) |
|---|---|
| Số mẫu | 506 |
| Trung bình | 22.5328 |
| Độ lệch chuẩn | 9.1971 |
| Nhỏ nhất | 5.0000 |
| Phân vị 25% | 17.0250 |
| Trung vị | 21.2000 |
| Phân vị 75% | 25.0000 |
| Lớn nhất | 50.0000 |

Phân phối `MEDV` **lệch phải** và bị **chặn trần ở 50** — đây là lý do nhiều mô hình có xu hướng dự đoán thấp hơn thực tế ở nhóm nhà cao cấp.

### 2.4. Tiền xử lý

1. **Chia dữ liệu:** 80% train (404 mẫu) — 20% test (102 mẫu), `random_state=42`.
2. **Chuẩn hóa:** `StandardScaler` biến mỗi đặc trưng về trung bình 0, độ lệch chuẩn 1:

$$
z = \frac{x - \mu}{\sigma}
$$

3. **Chống rò rỉ dữ liệu:** `fit_transform` **chỉ trên train**, sau đó `transform` trên test. Nếu fit trên test, thông tin phân phối của test sẽ lọt vào quá trình huấn luyện và điểm đánh giá bị lạc quan giả tạo.

### 2.5. Vì sao MLP bắt buộc chuẩn hóa?

- MLP tối ưu bằng gradient descent. Các đặc trưng lệch thang đo mạnh (`TAX` ~ 300–700 so với `NOX` ~ 0.4–0.9) làm mặt loss bị kéo giãn, khiến bước cập nhật dao động và hội tụ chậm.
- Sau chuẩn hóa, mọi đặc trưng đóng góp tương đương vào tích vô hướng của neuron, learning rate `adam` hoạt động ổn định hơn.
- Kiểm tra sau chuẩn hóa: trung bình tuyệt đối lớn nhất trên train ≈ $8.52 \times 10^{-16}$, độ lệch chuẩn trung bình = **1.0000**.

---

## 3. Phương pháp

### 3.1. Kiến trúc MLP

| Lớp | Cấu hình | Output shape | Số tham số |
|---|---|---|---|
| Input | `Input(shape=(13,))` | `(None, 13)` | 0 |
| Hidden 1 | `Dense(32, activation='relu')` | `(None, 32)` | $13 \times 32 + 32 = 448$ |
| Hidden 2 | `Dense(16, activation='relu')` | `(None, 16)` | $32 \times 16 + 16 = 528$ |
| Output | `Dense(1)` — tuyến tính | `(None, 1)` | $16 \times 1 + 1 = 17$ |
| **Tổng** | | | **993** |

Lan truyền thuận:

$$
\mathbf{h}^{(1)} = \text{ReLU}(\mathbf{x}W^{(1)} + \mathbf{b}^{(1)}), \quad
\mathbf{h}^{(2)} = \text{ReLU}(\mathbf{h}^{(1)}W^{(2)} + \mathbf{b}^{(2)}), \quad
\hat{y} = \mathbf{h}^{(2)}W^{(3)} + b^{(3)}
$$

Hàm mất mát:

$$
\mathcal{L}_{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

### 3.2. Cấu hình huấn luyện

| Tham số | Giá trị |
|---|---|
| Optimizer | `adam` |
| Loss | `mean_squared_error` |
| Metrics | `mse`, `mae` |
| Epochs | 100 |
| Batch size | 32 |
| Validation | `(X_test_scaled, y_test)` theo yêu cầu đề bài |
| Seed | 42 (NumPy + TensorFlow) |

### 3.3. Các lỗi cú pháp trong đề gốc đã sửa

| Lỗi | Cách sửa | Lý do |
|---|---|---|
| `activation 'relu'` | `activation='relu'` | Thiếu dấu `=` |
| `input_dim=13` | `Input(shape=(13,))` | API Keras hiện đại, tường minh, tránh warning |
| Thiếu metric `mae` | `metrics=['mse', 'mae']` | Theo dõi sai số tuyệt đối, dễ diễn giải theo nghìn USD |

### 3.4. Mô hình đối chứng

1. **Linear Regression:** giả định quan hệ tuyến tính; nhanh, dễ diễn giải, là baseline tối thiểu.
2. **Decision Tree Regressor:** cây đơn lẻ, `random_state=42`, không giới hạn độ sâu — học phi tuyến mạnh nhưng dễ overfit.
3. **Random Forest Regressor:** 100 cây, `random_state=42`, bagging để giảm phương sai.

Cả ba đều huấn luyện trên `X_train_scaled` và dự đoán trên `X_test_scaled` để đảm bảo so sánh công bằng. Cây quyết định không bị ảnh hưởng bởi chuẩn hóa (chỉ so sánh ngưỡng), nên dùng chung dữ liệu đã scale là hợp lệ.

### 3.5. Chỉ số đánh giá

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\qquad
RMSE = \sqrt{MSE}
$$

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\qquad
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

- **MSE/RMSE** phạt mạnh sai số lớn; RMSE cùng đơn vị với `MEDV` (nghìn USD).
- **MAE** ít nhạy với outlier hơn, phản ánh sai số điển hình.
- **R²** là tỷ lệ phương sai của giá nhà được mô hình giải thích; càng gần 1 càng tốt.

### 3.6. Pipeline tái lập trong `src/`

Ngoài notebook, dự án có pipeline CLI đầy đủ trong `src/`:

| File | Vai trò |
|---|---|
| `config.py` | Đường dẫn, seed, hyperparameters, tên file output |
| `data_loader.py` | Tải dữ liệu 4 tầng, split 80/20, StandardScaler |
| `models.py` | MLP 13–32–16–1 + 3 baseline |
| `evaluation.py` | MSE, RMSE, MAE, R² |
| `run_logger.py` | Ghi JSONL từng model run + đọc lại log |
| `train.py` | Orchestrate train, evaluate, save model/figure/table/log |

Chạy từ thư mục gốc dự án:

```bash
python -m src.train                       # holdout 80/20 + 5-fold CV
python -m src.train --cv 0                # chỉ holdout
python -m src.train --epochs 150 --cv 10  # tùy chỉnh
```

Mỗi model run được ghi vào `outputs/logs/runs.jsonl` (params, metrics, runtime, artifacts, phiên bản thư viện); lịch sử từng epoch của MLP nằm trong `outputs/logs/mlp_training_history.csv`. Notebook và pipeline dùng cùng seed/config nên kết quả MLP khớp nhau (R² = 0.8280).

### 3.7. K-fold cross-validation

Một lần chia 80/20 chỉ cho **một** con số test, có thể may mắn hoặc bất lợi. Pipeline bổ sung **5-fold cross-validation** trên toàn bộ 506 mẫu để có ước lượng ổn định hơn:

1. Chia dữ liệu thành 5 fold bằng `KFold(shuffle=True, random_state=42)`.
2. Với mỗi fold: giữ 1 fold làm validation, 4 fold còn lại để train.
3. `StandardScaler` được **fit lại trên 4 fold train** rồi mới transform fold validation — không rò rỉ dữ liệu giữa các fold.
4. Huấn luyện lại cả 4 mô hình từ đầu (MLP 100 epochs, batch 32) và ghi metric của từng fold.
5. Tổng hợp **mean ± std** trên 5 fold.

Kết quả từng fold lưu ở `outputs/tables/table03_kfold_folds.csv`, tổng hợp ở `outputs/tables/table04_kfold_summary.csv`. Mỗi fold và mỗi bản tổng hợp đều được ghi thành một dòng riêng trong `outputs/logs/runs.jsonl`.

---

## 4. Kết quả

### 4.1. Kết quả MLP trên tập test

| Chỉ số | Giá trị | Diễn giải |
|---|---|---|
| MSE | **12.6169** | Sai số bình phương trung bình (nghìn USD)² |
| RMSE | **3.5520** | Sai số trung bình khoảng **3,552 USD** |
| MAE | **2.4526** | Sai số tuyệt đối trung bình khoảng **2,453 USD** |
| R² | **0.8280** | Mô hình giải thích **82.80%** phương sai giá nhà |

R² trên train = **0.8888**, chênh lệch với test khoảng **0.061** — mức chênh lệch nhỏ, chưa có dấu hiệu overfitting nghiêm trọng.

### 4.2. Learning curves

![Learning curves của MLP](../outputs/figures/fig01_learning_curves.png)

Nhận xét:

- **Giai đoạn 0–20 epochs:** train và validation MSE/MAE giảm rất nhanh; mạng học các quan hệ chính (số phòng, % thu nhập thấp, thuế, ...).
- **Sau epoch ~30:** hai đường gần như đi ngang. Validation loss đạt giá trị thấp nhất **12.62** tại **epoch 100** — mô hình vẫn còn cải thiện nhẹ nếu tăng số epochs.
- **Khoảng cách train – validation nhỏ:** MSE cuối 9.73 vs 12.62; MAE 2.24 vs 2.45. Mô hình **không overfitting rõ rệt**.
- **Chưa underfitting nặng** vì loss đã giảm từ ~600 xuống ~12, nhưng việc validation loss vẫn giảm đến epoch cuối cho thấy mô hình **chưa hội tụ hoàn toàn**.

> Kết luận: mô hình ở trạng thái **good fit / hơi thiếu epoch**, chưa overfit. Nên dùng `EarlyStopping` với `patience` thay vì cố định 100 epochs.

### 4.3. So sánh 10 dự đoán đầu tiên

| # | Actual | Predicted | Error | Absolute Error | Error (%) |
|---|---|---|---|---|---|
| 0 | 23.600 | 28.243 | -4.643 | 4.643 | 19.672 |
| 1 | 32.400 | 35.063 | -2.663 | 2.663 | 8.220 |
| 2 | 13.600 | 16.816 | -3.216 | 3.216 | 23.651 |
| 3 | 22.800 | 27.057 | -4.257 | 4.257 | 18.672 |
| 4 | 16.100 | 16.490 | -0.390 | 0.390 | 2.424 |
| 5 | 20.000 | 20.289 | -0.289 | 0.289 | 1.443 |
| 6 | 17.800 | 17.060 | 0.740 | 0.740 | 4.155 |
| 7 | 14.000 | 14.120 | -0.120 | 0.120 | 0.855 |
| 8 | 19.600 | 23.979 | -4.379 | 4.379 | 22.344 |
| 9 | 16.800 | 17.603 | -0.803 | 0.803 | 4.777 |

Sai số tuyệt đối dao động từ **0.120** đến **4.643** nghìn USD. Các mẫu có giá thực tế thấp (13.6, 19.6) bị dự đoán cao hơn; các mẫu 16.1 và 20.0 được dự đoán sát (sai số dưới 0.4 nghìn USD).

### 4.4. Scatter Actual vs Predicted

![Actual vs Predicted](../outputs/figures/fig02_actual_vs_predicted.png)

Nhận xét:

- Phần lớn điểm bám sát đường $y=x$ trong khoảng giá **10–30 nghìn USD**.
- Ở vùng giá cao (actual ≈ 45–50), mô hình **dự đoán thấp hơn** thực tế (có điểm 50 → 27.5). Ở vùng giá thấp, mô hình có xu hướng dự đoán cao hơn.
- Đây là hiện tượng **co về phía trung bình** điển hình của hồi quy MSE trên dữ liệu nhỏ, càng rõ khi `MEDV` bị chặn trần ở 50.

### 4.5. So sánh 4 mô hình

| Hạng | Mô hình | MSE | RMSE | MAE | R² test | R² train |
|---|---|---|---|---|---|---|
| 1 | **Random Forest** | **7.8900** | **2.8089** | **2.0381** | **0.8924** | 0.9774 |
| 2 | MLP | 12.6169 | 3.5520 | 2.4526 | 0.8280 | 0.8888 |
| 3 | Decision Tree | 17.8156 | 4.2209 | 2.7245 | 0.7571 | 1.0000 |
| 4 | Linear Regression | 24.2911 | 4.9286 | 3.1891 | 0.6688 | 0.7509 |

![So sánh hiệu năng 4 mô hình](../outputs/figures/fig03_model_comparison.png)

### 4.6. Kiểm chứng bằng K-fold cross-validation (5 folds)

Kết quả 80/20 phụ thuộc vào một lần chia. Để có con số ổn định hơn, pipeline chạy **5-fold cross-validation** trên toàn bộ 506 mẫu: mỗi fold giữ 20% làm validation, 80% còn lại để train, và `StandardScaler` được fit lại trên từng fold train.

| Mô hình | MSE (mean ± std) | RMSE | MAE | R² (mean ± std) |
|---|---|---|---|---|
| **Random Forest** | **10.76 ± 3.53** | **3.25 ± 0.50** | **2.20 ± 0.23** | **0.8710 ± 0.0363** |
| MLP | 13.83 ± 4.00 | 3.69 ± 0.52 | 2.60 ± 0.26 | 0.8318 ± 0.0501 |
| Linear Regression | 23.49 ± 2.06 | 4.84 ± 0.21 | 3.39 ± 0.21 | 0.7152 ± 0.0419 |
| Decision Tree | 24.66 ± 7.07 | 4.93 ± 0.70 | 3.18 ± 0.40 | 0.7003 ± 0.0977 |

Nhận xét:

- **Thứ hạng không đổi:** Random Forest vẫn dẫn đầu, MLP nhì, nhưng khoảng cách R² giữa hai mô hình thu hẹp còn **0.039** (so với 0.064 ở holdout).
- **MLP rất ổn định:** R² trung bình **0.8318 ± 0.0501**, gần như trùng kết quả holdout 0.8280 → kết quả test không phải may mắn.
- **Decision Tree bất ổn nhất:** R² 0.7003 ± 0.0977 và MSE std 7.07 — cao nhất, gần gấp đôi MLP (4.00). Kết quả holdout 0.7571 là một fold "dễ" hơn trung bình; cây đơn lẻ không đáng tin.
- **Linear Regression cao hơn holdout:** 0.7152 ± 0.0419 so với 0.6688 — lần chia 80/20 trước đó bất lợi cho mô hình tuyến tính.
- **Độ lệch chuẩn MSE lớn** (2–7) phản ánh 506 mẫu là ít; nên đọc kèm ± std thay vì chỉ một con số.

Bảng đầy đủ theo từng fold: `outputs/tables/table03_kfold_folds.csv`; tổng hợp: `outputs/tables/table04_kfold_summary.csv`.

### 4.7. Vì sao Random Forest vượt trội?

1. **Quan hệ phi tuyến tính và tương tác giữa các đặc trưng.** Giá nhà không phụ thuộc tuyến tính vào từng biến: `LSTAT` tăng thì giá giảm nhanh ở vùng thu nhập thấp rồi chững lại; `RM` có hiệu ứng phi tuyến; `DIS`, `TAX`, `RAD` tương tác với nhau. Random Forest chia không gian đặc trưng bằng nhiều ngưỡng nên tự động bắt được các quan hệ này.
2. **Bagging giảm phương sai.** Mỗi cây được huấn luyện trên một bootstrap sample và chỉ xét một tập con đặc trưng tại mỗi split. Trung bình nhiều cây làm giảm phương sai so với cây đơn lẻ, nhờ đó tổng quát hóa tốt hơn trên tập test nhỏ (102 mẫu).
3. **Kích thước dữ liệu nhỏ (506 mẫu).** Random Forest hoạt động ổn định với dữ liệu nhỏ, ít nhạy với outlier và không cần chuẩn hóa. MLP có 993 tham số, dễ bị ảnh hưởng bởi khởi tạo và cần tinh chỉnh; với 404 mẫu train, lợi thế của mạng sâu chưa được phát huy.
4. **Decision Tree đơn lẻ overfit rõ rệt.** R² train = **1.0000** nhưng R² test = **0.7571**: cây học thuộc dữ liệu train, sai số test cao hơn cả MLP. Random Forest khắc phục đúng điểm yếu này nhờ lấy trung bình nhiều cây.
5. **Linear Regression underfit.** R² train = **0.7509** và R² test = **0.6688** đều thấp: mô hình chỉ học quan hệ tuyến tính nên bỏ sót phần lớn phi tuyến. Đây là baseline yếu nhất.

### 4.8. Vì sao MLP đứng thứ hai?

- **Chưa tinh chỉnh:** kiến trúc 32–16 và các siêu tham số (learning rate, batch size, epochs) đang dùng giá trị mặc định/đề bài, chưa qua tìm kiếm.
- **Dữ liệu nhỏ:** 404 mẫu train cho 993 tham số; mạng có xu hướng học cả nhiễu.
- **Chưa có regularization:** không Dropout, không L2, không EarlyStopping.
- **Đặc trưng chưa được làm giàu:** MLP không tự tạo được các tương tác bậc cao như cây; cần feature engineering (log-transform, tỷ lệ, đa thức).
- **Dùng test làm validation:** khiến việc theo dõi overfitting kém tin cậy.

---

## 5. Thảo luận

### 5.1. Hạn chế

1. **Một lần chia train/test trong notebook:** chỉ 102 mẫu test; metric có thể dao động nếu đổi seed. Pipeline `src/` đã bổ sung 5-fold CV để kiểm chứng, nhưng notebook chính vẫn giữ split 80/20 theo yêu cầu đề bài.
2. **Dùng test làm validation:** theo yêu cầu bài tập, nhưng về phương pháp là chưa chuẩn; kết quả test không còn hoàn toàn "chưa từng thấy".
3. **Dữ liệu nhỏ và cũ:** Boston Housing chỉ 506 mẫu, được thu thập từ thập niên 1970; kết luận không nhất thiết chuyển sang thị trường hiện đại.
4. **Vấn đề đạo đức:** đặc trưng `B` liên quan đến chủng tộc; mô hình không nên triển khai thực tế khi giữ đặc trưng này.
5. **Target bị chặn trần ở 50:** giới hạn khả năng học vùng giá cao và gây hiện tượng co về trung bình.
6. **Chưa tinh chỉnh:** cả MLP lẫn Random Forest đều dùng cấu hình mặc định/đơn giản, chưa qua tìm kiếm siêu tham số.

### 5.2. Hướng cải thiện MLP

1. **Tinh chỉnh kiến trúc & siêu tham số:** thử 1–3 lớp ẩn với 16–128 neuron, learning rate $10^{-3} \to 10^{-4}$, batch size 16/32/64; dùng KerasTuner hoặc `GridSearchCV` với K-fold cross-validation.
2. **Chống overfitting và ổn định huấn luyện:** thêm `Dropout(0.1–0.3)`, L2 regularization, `EarlyStopping(patience=10, restore_best_weights=True)`, `ReduceLROnPlateau`; tách validation set riêng thay vì dùng test.
3. **Cải thiện dữ liệu/mục tiêu:** log-transform `MEDV` (phân phối lệch phải và bị chặn ở 50), thêm đặc trưng tương tác (`RM²`, `LSTAT × RM`, `log(CRIM+1)`), cân nhắc `RobustScaler` nếu còn outlier.
4. **Kết hợp mô hình:** ensemble/stacking MLP + Random Forest; hoặc dùng Random Forest làm baseline và chỉ dùng MLP khi dữ liệu lớn hơn.

### 5.3. Bài học

- Với dữ liệu nhỏ, phi tuyến và nhiều tương tác, **ensemble cây** thường ổn định hơn MLP chưa tinh chỉnh.
- **Chuẩn hóa và chống leakage** là bắt buộc với MLP; thiếu một trong hai sẽ làm kết quả sai lệch.
- **Learning curves** là công cụ chẩn đoán hiệu quả: nhìn độ dốc và khoảng cách train–validation để biết nên tăng epochs, thêm regularization hay đổi kiến trúc.
- **Không có mô hình tốt nhất tuyệt đối:** lựa chọn phụ thuộc kích thước dữ liệu, mức độ phi tuyến, khả năng diễn giải và chi phí huấn luyện.

---

## 6. Kết luận

1. **Quy trình chuẩn:** dữ liệu chia 80/20, chuẩn hóa fit trên train và chỉ transform trên test — không rò rỉ dữ liệu.
2. **MLP 13 → 32 → 16 → 1:** 993 tham số, hội tụ tốt sau ~30 epochs, không overfitting; kết quả test **MSE = 12.62, RMSE = 3.55, MAE = 2.45, R² = 0.8280**.
3. **So sánh 4 mô hình:** Random Forest tốt nhất (R² holdout = 0.8924; CV = 0.8710 ± 0.0363), MLP nhì (0.8280; CV = 0.8318 ± 0.0501), Decision Tree kém ổn định nhất (0.7571; CV = 0.7003 ± 0.0977), Linear Regression underfit (0.6688; CV = 0.7152 ± 0.0419).
4. **K-fold xác nhận thứ hạng:** thứ tự Random Forest > MLP > Linear Regression ≈ Decision Tree giữ nguyên trên 5 fold; MLP cho kết quả CV gần holdout nhất, Decision Tree dao động mạnh nhất.
5. **Bài học:** với dữ liệu nhỏ, phi tuyến và nhiều tương tác, ensemble cây thường ổn định hơn MLP chưa tinh chỉnh; MLP cần tuning, regularization và feature engineering để cạnh tranh.
6. **Hướng phát triển:** repeated K-fold/nested CV, KerasTuner, Dropout/EarlyStopping, log-transform `MEDV`, stacking MLP + Random Forest.

---

## 7. Tài liệu tham khảo

1. Harrison, D., & Rubinfeld, D. L. (1978). *Hedonic prices and the demand for clean air*. Journal of Environmental Economics and Management, 5(1), 81–102.
2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
5. scikit-learn documentation. *Loading the Boston housing dataset (removed in 1.2)*. https://scikit-learn.org/stable/
6. TensorFlow/Keras documentation. *Sequential model, Dense layer, Input layer*. https://www.tensorflow.org/api_docs
7. OpenML. *Boston Housing dataset*. https://www.openml.org/d/531

---

## Phụ lục A — Cấu trúc dự án

```
Practice_Exercise_4_MLP_House_Prices/
├── data/
│   └── raw/
│       └── boston_housing.csv
├── notebooks/
│   └── Practice_Exercise_4_MLP_House_Prices.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── models.py
│   ├── evaluation.py
│   ├── run_logger.py
│   └── train.py
├── outputs/
│   ├── figures/
│   │   ├── fig01_learning_curves.png
│   │   ├── fig02_actual_vs_predicted.png
│   │   └── fig03_model_comparison.png
│   ├── models/
│   │   ├── mlp_house_price.keras
│   │   ├── scaler_standard.joblib
│   │   ├── linear_regression.joblib
│   │   ├── decision_tree.joblib
│   │   └── random_forest.joblib
│   ├── logs/
│   │   ├── runs.jsonl
│   │   └── mlp_training_history.csv
│   └── tables/
│       ├── table01_mlp_sample_predictions.csv
│       ├── table02_model_comparison.csv
│       ├── table03_kfold_folds.csv
│       └── table04_kfold_summary.csv
├── reports/
│   └── BAO_CAO.md
├── Task/
│   └── Practice exercise 4.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

## Phụ lục B — Cách chạy

### Google Colab

1. Mở [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → chọn file trong `notebooks/`.
2. Chọn **Runtime → Run all**.

### Local

```bash
cd "D:\Chuyên Ngành\Machine Learning\Practice_Exercise_4_MLP_House_Prices"

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
jupyter lab notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb
```

### Pipeline CLI

```bash
# Chạy từ thư mục gốc dự án
python -m src.train                        # holdout + 5-fold CV
python -m src.train --cv 0                 # chỉ holdout
python -m src.train --epochs 150 --cv 10   # tùy chỉnh
```

## Phụ lục C — Danh mục sản phẩm

| Sản phẩm | Đường dẫn |
|---|---|
| Notebook đã chạy kèm output | `notebooks/Practice_Exercise_4_MLP_House_Prices.ipynb` |
| Learning curves | `outputs/figures/fig01_learning_curves.png` |
| Actual vs Predicted | `outputs/figures/fig02_actual_vs_predicted.png` |
| So sánh 4 mô hình | `outputs/figures/fig03_model_comparison.png` |
| Bảng dự đoán mẫu | `outputs/tables/table01_mlp_sample_predictions.csv` |
| Bảng so sánh mô hình | `outputs/tables/table02_model_comparison.csv` |
| Bảng K-fold từng fold | `outputs/tables/table03_kfold_folds.csv` |
| Bảng K-fold tổng hợp | `outputs/tables/table04_kfold_summary.csv` |
| MLP đã huấn luyện | `outputs/models/mlp_house_price.keras` |
| Scaler đã fit | `outputs/models/scaler_standard.joblib` |
| Baseline models | `outputs/models/linear_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib` |
| Log model runs | `outputs/logs/runs.jsonl` |
| Log từng epoch | `outputs/logs/mlp_training_history.csv` |
| Báo cáo | `reports/BAO_CAO.md` |
