# Predicting Product Sales

Đồ án dự đoán **số lượng sản phẩm bán mỗi ngày**, dùng dữ liệu thực UCI Online Retail. Bốn mô hình hồi quy và baseline được so sánh bằng cross-validation theo thời gian; website Streamlit có 6 trang tiếng Việt.

## Cài đặt trên Windows / VS Code

1. Cài Python 3.12 từ https://www.python.org/downloads/ , chọn Add Python to PATH. Cài VS Code từ https://code.visualstudio.com/ và extension Python/Jupyter của Microsoft.
2. Mở thư mục `Predicting_Product_Sales` trong VS Code, mở Terminal PowerShell.
3. Chạy lần lượt:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m src.data_loader
python -m src.train
python -m streamlit run app.py
```

`src.train` cũng tự tải và tiền xử lý dữ liệu nếu bạn bỏ qua lệnh data_loader. Mở http://localhost:8501 . Mỗi lần train chạy lại sẽ cập nhật artifact do chương trình sinh trong data/processed, models và results; không chỉnh tay các tệp này.

`requirements.txt` liệt kê phụ thuộc trực tiếp; `requirements-lock.txt` khóa môi trường đã chạy. Nếu dùng Python khác 3.12 hoặc máy khác nền tảng, cài requirements.txt và kiểm tra tương thích trước khi thay bản khóa. Không cần môi trường Python portable trong `.tools` ở thư mục cha khi tải repo lên máy khác.

Nếu PowerShell chặn Activate.ps1, dùng trực tiếp:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\venv\Scripts\python.exe -m src.train
.\venv\Scripts\python.exe -m streamlit run app.py
```

Chọn interpreter `venv\Scripts\python.exe` trong VS Code. Nếu `python` mở Microsoft Store, cài Python đầy đủ và kiểm tra PATH hoặc dùng `py -3.12` để tạo venv.

## Dataset và tái lập

Nguồn, giấy phép CC BY 4.0 và ý nghĩa cột: [dataset_description.md](docs/dataset_description.md). Link tải tự động là ZIP chính thức UCI. Nếu mạng chặn, tải https://archive.ics.uci.edu/static/public/352/online+retail.zip bằng trình duyệt, giải nén `Online Retail.xlsx` vào `data/raw/`, rồi chạy train. Không thay bằng dữ liệu giả. File raw được bỏ qua bởi Git; bản processed và mô hình có thể tái tạo từ mã nguồn. Hash file gốc nằm trong results/data_quality.json.

Danh mục 20 mã được chọn từ 60 ngày đầu để phù hợp laptop. Train dùng một CPU, lưới tìm kiếm nhỏ (2 cấu hình linear, 4 mỗi mô hình cây, 3 fold). Tùy laptop có thể mất vài phút. Seed=42 với các thuật toán ngẫu nhiên; chia ngày không dùng random seed. Chỉ mở joblib do chính dự án tạo.

## Cấu trúc

```text
Predicting_Product_Sales/
  data/raw/                       # Excel UCI gốc
  data/processed/                 # panel, lịch sử, danh mục, CSV mẫu
  notebooks/analysis.ipynb        # EDA và đọc kết quả thật
  src/                           # tải, feature, pipeline, train, evaluate, predict
  models/best_model.joblib        # toàn bộ pipeline đã fit
  results/                       # metrics, audit, CV, dự đoán, figures/
  docs/                          # báo cáo, slide, hướng dẫn, hỏi đáp, checklist
  tests/                         # thời gian, inference, UI, artifact
  app.py
  requirements.txt
  requirements-lock.txt
  README.md
```

## Kiểm thử và notebook

```powershell
python -m pytest -q
python -m compileall -q src app.py
python -m pip check
python -m jupyter notebook notebooks/analysis.ipynb
python -m src.build_documents
```

Notebook đọc artifact hiện có; train trước khi chạy. `build_documents` tạo báo cáo/slide từ kết quả mới nhất. Không dùng dữ liệu test để thử nhiều lần rồi điều chỉnh mô hình theo điểm test.

## Sử dụng demo

- Tổng quan: mục tiêu, mẫu, đặc trưng, mô hình, chỉ số.
- Phân tích dữ liệu: lọc mã/ngày, bảng và 8 loại biểu đồ tương tác.
- So sánh mô hình: cả 4 thuật toán và baseline, chỉ số, actual/predicted, residual, importance.
- Dự đoán: chọn mã và ngày; lag tự lấy từ lịch sử có trước ngày đó.
- Hàng loạt: tải CSV mẫu, upload StockCode/Date, xem và tải kết quả.
- Thuật toán: nguyên lý, tham số, công thức, ưu/nhược điểm và chỉ số.

## Lỗi thường gặp

| Hiện tượng | Khắc phục |
|---|---|
| ModuleNotFoundError | Kiểm tra interpreter venv và cài requirements |
| Tải UCI timeout | Tải Excel thủ công theo hướng dẫn trên |
| Thiếu mô hình/results | Chạy python -m src.train từ thư mục dự án |
| Cổng 8501 bận | Dùng --server.port 8502 |
| CSV sai cấu trúc/ngày/mã | Dùng mẫu, YYYY-MM-DD, mã trong catalog |
| Ngày quá xa | Cần lịch sử giao dịch thực đến ngày trước ngày dự đoán |
| Joblib không tương thích | Cài bản khóa và train lại |

## Hạn chế và tệp nộp

Mô hình dự báo lượng bán quan sát cho danh mục cố định, không đo nhu cầu bị mất do hết hàng. Chưa có biến chiến dịch nên không ước lượng tác động marketing; chưa hỗ trợ sản phẩm mới hoặc dự báo nhiều ngày. Dữ liệu 2010–2011 không bảo đảm phù hợp thị trường hiện tại. Streamlit là demo cục bộ, chưa triển khai dịch vụ production công khai.

Nộp `src/`, `app.py`, `.streamlit/`, `tests/`, notebook, `docs/` (Markdown, DOCX, PPTX), `results/`, `models/`, `data/processed/`, README và hai requirements. Không nộp venv/cache; nếu cần raw, tuân thủ CC BY 4.0 và giới hạn tệp của nơi nộp. Chi tiết đối chiếu PDF ở docs/requirements_checklist.md; kết quả thật ở docs/report.md.
