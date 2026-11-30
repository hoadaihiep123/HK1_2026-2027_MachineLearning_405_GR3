"""Tạo tài liệu từ artifact thật: python -m src.build_documents."""
import json
import re
import nbformat
import pandas as pd
from docx import Document
from docx.shared import Inches as DocInches
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from src.config import ROOT, SOURCE


def markdown_table(frame):
    headers = '| ' + ' | '.join(frame.columns) + ' |'
    separator = '| ' + ' | '.join(['---']*len(frame.columns)) + ' |'
    lines = ['| ' + ' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row) + ' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join([headers,separator,*lines])


def main():
    docs = ROOT/'docs'; docs.mkdir(exist_ok=True)
    info = json.loads((ROOT/'results/best_model_info.json').read_text(encoding='utf-8'))
    quality = json.loads((ROOT/'results/data_quality.json').read_text(encoding='utf-8'))
    comparison = pd.read_csv(ROOT/'results/model_comparison.csv')
    sales = pd.read_csv(ROOT/'data/processed/sales.csv',parse_dates=['Date'],dtype={'StockCode':str})
    train = sales[sales.Date <= info['train_end']]
    importance = pd.read_csv(ROOT/'results/feature_importance.csv')
    table = markdown_table(comparison[['Model','CV_RMSE','Train_RMSE','MAE','MSE','RMSE','R2','Seconds']])
    zero = train.UnitsSold.eq(0).mean()*100
    peak = train.groupby('Date').UnitsSold.sum().idxmax().date()
    corr = train[['PriceHistory','UnitsSold']].corr().iloc[0,1]
    monthly = train.groupby(train.Date.dt.month).UnitsSold.mean()
    diagnostics = []
    for row in comparison.itertuples():
        gap = row.CV_RMSE-row.Train_RMSE
        diagnostics.append(f'- {row.Model}: train RMSE {row.Train_RMSE:.3f}; CV RMSE {row.CV_RMSE:.3f}; chênh {gap:.3f}. ' +
                           ('Khoảng cách lớn, cần xem overfitting và thay đổi phân phối theo thời gian.' if gap > .3*row.CV_RMSE else 'Khoảng cách này chưa đủ để kết luận overfit; đối chiếu từng fold và baseline.'))
    narrative = f'''Trong train, {zero:.2f}% product-day không có lượng bán ghi nhận. Ngày có tổng lượng bán lớn nhất là {peak}. Tương quan Pearson giữa giá lịch sử và lượng bán bằng {corr:.4f}; giá này trộn nhiều mã hàng và không thể diễn giải nhân quả. Tháng có lượng bán trung bình/product-day lớn nhất trong train là tháng {monthly.idxmax()} ({monthly.max():.3f}). Chỉ có khoảng một năm dữ liệu nên chưa đủ chứng minh mùa vụ lặp qua nhiều năm. Đặc trưng có permutation importance lớn nhất trên mẫu train là {importance.iloc[0].Feature} ({importance.iloc[0].Importance:.4f} RMSE).'''
    report = f'''# DỰ ĐOÁN DOANH SỐ BÁN SẢN PHẨM BẰNG MACHINE LEARNING

Trường: … | Khoa: … | Học phần: …

Giảng viên: … | Nhóm: … | Sinh viên và MSSV: … | Lớp: … | Ngày nộp: …

## Mục lục

1. Tổng quan đề tài
2. Cơ sở lý thuyết
3. Mô tả và phân tích dataset
4. Tiền xử lý và Feature Engineering
5. Xây dựng và huấn luyện mô hình
6. Đánh giá và so sánh
7. Triển khai website
8. Kết luận và hướng phát triển

## Lời mở đầu

Dự báo lượng bán hỗ trợ lập kế hoạch tồn kho và phân bổ nguồn lực. Đồ án xây dựng quy trình có thể tái tạo từ dữ liệu giao dịch công khai, so sánh mô hình và trình bày kết quả qua ứng dụng. Kết quả được tạo từ huấn luyện thực tế, không thay bằng số liệu minh họa.

## Chương 1. Tổng quan đề tài

Mục tiêu là ước lượng số sản phẩm bán trong một ngày cho từng mã hàng đã có lịch sử tại thị trường Anh. Một dự đoán tương ứng một sản phẩm-ngày, đơn vị sản phẩm/ngày. Đây là hồi quy sản lượng, không phải doanh thu bằng GBP. Phạm vi demo gồm 20 mã có lượng bán cao trong 60 ngày khởi tạo; không tuyên bố đại diện toàn bộ thị trường.

## Chương 2. Cơ sở lý thuyết Machine Learning

Học có giám sát tìm hàm f(X) gần y trên dữ liệu chưa dùng để fit. Linear Regression tối thiểu hóa tổng bình phương lỗi; Decision Tree chia không gian thành lá; Random Forest trung bình nhiều cây bootstrap; Gradient Boosting học tuần tự để sửa sai số. Baseline là trung bình nhãn train.

Linear: y_hat = beta0 + sum(beta_j*x_j). Forest: y_hat = mean(T_b(x)). Boosting: F_m = F_(m−1) + eta*h_m. Mọi ký hiệu, ưu/nhược điểm và tham số được giải thích đầy đủ trong algorithm_explanation.md, là phụ lục lý thuyết đi kèm.

MAE = mean(abs(y−y_hat)); MSE = mean((y−y_hat)^2); RMSE = sqrt(MSE); R² = 1−SSE/SST. n là số mẫu; SSE là tổng bình phương lỗi; SST là tổng bình phương độ lệch y so với trung bình tập đang đánh giá. MAE/RMSE cùng đơn vị nhãn, MSE có đơn vị bình phương. R² có thể âm và không phải phần trăm đúng.

## Chương 3. Mô tả và phân tích dataset

UCI Online Retail (Chen, 2015), CC BY 4.0; nguồn {SOURCE}. File thực có {quality['raw_rows']:,} dòng, {len(quality['raw_columns'])} cột. Tệp data_quality.json lưu hash SHA-256, số thiếu, kiểu dữ liệu và {quality['exact_duplicates']:,} dòng trùng hoàn toàn.

Sau lọc và tổng hợp có {len(sales):,} product-day được đưa vào chia tập, từ {sales.Date.min().date()} đến {sales.Date.max().date()}. Các cột nguồn là InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID và Country. Xem từ điển đầy đủ ở dataset_description.md.

{narrative}

![Phân phối lượng bán train](../results/figures/distribution_UnitsSold.png)

![Lượng bán theo ngày train](../results/figures/sales_over_time.png)

![Tương quan train](../results/figures/correlation.png)

Không có danh mục, quảng cáo, chiến dịch hoặc giảm giá, vì vậy không tạo biểu đồ cho những biến này. EDA chính dùng train để giảm nguy cơ điều chỉnh thiết kế theo test; UI cho phép xem toàn bộ dữ liệu phục vụ trình bày sau đánh giá.

## Chương 4. Tiền xử lý và Feature Engineering

Chỉ giữ giao dịch tại Anh, Quantity>0, UnitPrice>0, hóa đơn không hủy và mã sản phẩm hợp lệ. Bỏ ngày cuối có thể chưa đầy đủ. Chọn top 20 bằng 60 ngày đầu; khóa danh mục trước các mẫu train/test. Giữ dòng trùng vì không có khóa dòng để biết chắc đó là lỗi. Đếm missing/duplicates và thống kê mô tả trước khi xử lý.

Tạo lưới sản phẩm-ngày đầy đủ; ngày không có giao dịch ghi lượng bán quan sát bằng 0. Không biết tồn kho nên zero không đồng nghĩa không có nhu cầu. Không tạo đơn hàng hay khách giả. PriceHistory là giá median gần nhất trước ngày dự đoán; Lag1=y(t−1), Lag7=y(t−7), Mean7=mean(y(t−7)…y(t−1)), Mean28=mean(y(t−28)…y(t−1)). Các biến month, quarter, weekday, day-of-year được tính từ lịch biết trước. Không tính CLV/rating/holiday khi thiếu thông tin hỗ trợ.

ColumnTransformer: median imputation → clip X theo quantile 1%/99% → StandardScaler; nhánh mã dùng most-frequent và OneHotEncoder. Các giá trị median, quantile, trung bình/độ lệch chuẩn chỉ học từ train fold. Không cắt nhãn y và không loại test outlier. Đây là lựa chọn bảo toàn các đợt bán lớn nhưng có thể làm RMSE tăng.

## Chương 5. Xây dựng và huấn luyện mô hình

Train gồm {info['train_rows']:,} mẫu ({info['train_start']}–{info['train_end']}); test gồm {info['test_rows']:,} mẫu ({info['test_start']}–{info['test_end']}). Tỷ lệ khoảng 80:20 theo số ngày. Ba fold expanding-window trong train, tất cả mã cùng ngày luôn thuộc cùng tập. GridSearchCV tối ưu negative RMSE, chọn mean validation RMSE thấp nhất trước khi tính test.

Linear thử fit_intercept True/False. Tree thử max_depth 4/8, min_samples_leaf 5/15. Forest dùng 100 cây, max_depth 6/12, leaf 3/10. Boosting thử 80/140 cây, depth 2/3, learning_rate 0.1. Seed 42; một CPU. BestParams và thời gian thực nằm trong model_comparison.csv; kết quả từng cấu hình/fold trong cv_results.csv.

Đánh giá rolling one-day-ahead: dữ liệu thực của ngày đã kết thúc được dùng cho ngày tiếp theo trong CV/test. Không dùng nhãn cùng ngày hay ngày sau. Không diễn giải thành dự báo nhiều ngày tại một mốc cố định. Hệ thống chưa tối ưu theo chi phí tồn kho thực tế.

## Chương 6. Đánh giá và so sánh mô hình

{table}

Mô hình được chọn: **{info['best_model']}**, theo CV RMSE. Metrics trong bảng MAE/MSE/RMSE/R² là của test; Train_RMSE và CV_RMSE được ghi riêng. Các kết quả là đầu ra từ pipeline thực tế.

{chr(10).join(diagnostics)}

Đánh giá underfitting cần đối chiếu baseline cùng tập và mức nhiễu dữ liệu; không thể chỉ dựa vào một điểm số. Chênh lệch validation/test còn phản ánh mùa vụ cuối năm. Không thay cấu hình theo bảng test sau khi đã xem kết quả.

![So sánh RMSE test](../results/figures/comparison_RMSE.png)

![Thực tế và dự đoán](../results/figures/actual_predicted.png)

![Phần dư](../results/figures/residual.png)

![Permutation importance trên train](../results/figures/feature_importance.png)

Permutation importance dùng mẫu train, không dùng test để chọn đặc trưng. Xáo trộn Date có thể tạo tổ hợp lịch/lag không tự nhiên; importance chỉ dùng mô tả thăm dò. Các lag tương quan có thể chia sẻ thông tin.

## Chương 7. Triển khai website dự đoán doanh số

Joblib lưu toàn bộ pipeline calendar/preprocessing/model. Ứng dụng Streamlit có 6 trang: tổng quan, EDA, so sánh, dự đoán đơn, hàng loạt và thuật toán. Dự đoán chỉ nhận mã và ngày; feature được tính tự động từ lịch sử trước ngày đó để tránh nhập lag sai. CSV phải có StockCode/Date, định dạng YYYY-MM-DD, không quá 10.000 dòng, mã thuộc danh mục, có ít nhất 28 ngày lịch sử và không vượt ngày cuối lịch sử+1. Cho phép tải CSV mẫu/kết quả.

Chạy `python -m streamlit run app.py`, truy cập localhost:8501. Đây là triển khai demo cục bộ; chưa có hosting công khai, giám sát drift hoặc đồng bộ dữ liệu mới. Kết quả âm nếu có được giữ trong đánh giá và cảnh báo trong UI, không âm thầm cắt sau khi xem test.

## Chương 8. Kết luận và hướng phát triển

Đã xây dựng quy trình từ dữ liệu thực đến mô hình và ứng dụng, với kết quả được chọn theo validation. Dữ liệu cũ, danh mục cố định, thiếu tồn kho/marketing và chỉ khoảng một năm làm hạn chế khả năng khái quát. Mô hình không hỗ trợ cold-start hay tác động nhân quả của chiến dịch. Hướng phát triển: baseline seasonal-naive mạnh hơn, kiểm định nhiều năm, Poisson/Tweedie cho dữ liệu đếm, khoảng dự báo, kết nối tồn kho và giao dịch mới, backtest theo chi phí, triển khai Streamlit trên hạ tầng Python phù hợp.

## Tài liệu tham khảo

1. Chen, D. (2015). Online Retail [Dataset]. UCI. https://doi.org/10.24432/C5BW33 . Giấy phép CC BY 4.0.
2. Tài liệu Scikit-learn đi kèm bản cài: GridSearchCV, TimeSeriesSplit, Pipeline, ColumnTransformer; xem docstring trực tiếp bằng help() trong môi trường dự án.
3. Đề bài giảng viên: ML project_ Predicting Product Sales.pdf, 3 trang, bản người dùng cung cấp.
4. Mã nguồn và artifact thực nghiệm của đồ án: src/, results/, models/.

## Phụ lục kiểm thử

Xem docs/verification.md và results/test_results.txt để phân biệt kiểm thử đã thực hiện với phần chưa kiểm thử. Xem requirements_checklist.md để đối chiếu 6 bước PDF.
'''
    (docs/'report.md').write_text(report,encoding='utf-8')
    document = Document()
    for line in report.splitlines():
        if line.startswith('#'):
            document.add_heading(line.lstrip('# ').strip(),level=min(len(line)-len(line.lstrip('#')),3))
        elif line.startswith('!['):
            path = docs / re.search(r'\((.*?)\)',line).group(1)
            document.add_picture(str(path.resolve()),width=DocInches(6))
        elif line.strip(): document.add_paragraph(line)
    # Bảng Word chỉnh sửa được thay vì chỉ có các hàng Markdown.
    document.add_heading('Bảng so sánh thực nghiệm',level=1)
    columns = ['Model','CV_RMSE','MAE','MSE','RMSE','R2']
    word_table = document.add_table(rows=1,cols=len(columns)); word_table.style='Light Shading Accent 1'
    for cell,name in zip(word_table.rows[0].cells,columns): cell.text=name
    for row in comparison[columns].itertuples(index=False,name=None):
        for cell,value in zip(word_table.add_row().cells,row): cell.text=f'{value:.4f}' if isinstance(value,float) else str(value)
    document.save(docs/'report.docx')
    slides = [
        ('Predicting Product Sales','Dự đoán lượng bán sản phẩm bằng Machine Learning\nNhóm / Sinh viên / MSSV / Giảng viên: …',
         'Kính chào thầy cô. Nhóm trình bày bài toán dự đoán lượng bán theo sản phẩm mỗi ngày. Chúng em xây dựng toàn bộ quy trình trên dữ liệu giao dịch thật, từ tiền xử lý đến so sánh mô hình và demo ứng dụng.'),
        ('Giới thiệu đề tài','Bán lẻ trực tuyến · Hỗ trợ lập kế hoạch tồn kho\nMẫu dự đoán: một mã hàng × một ngày\nĐơn vị: sản phẩm/ngày, không phải GBP',
         'Nếu ước lượng được lượng bán ngày tiếp theo, doanh nghiệp có thêm thông tin để chuẩn bị hàng. Đồ án chỉ dự đoán sản lượng quan sát, chưa tối ưu tồn kho bằng hàm chi phí hay dự đoán nhu cầu bị mất khi hết hàng.'),
        ('Mục tiêu','Quy trình tái lập · Không rò rỉ dữ liệu\nBốn mô hình và baseline\nSo sánh validation, đánh giá test, triển khai Streamlit',
         'Ba mục tiêu chính là tạo quy trình đúng về thời gian, so sánh bốn mô hình bằng cùng giao thức và triển khai ứng dụng dễ demo. Điểm test chỉ được xem sau khi khóa lựa chọn bằng validation.'),
        ('Dataset',f"UCI Online Retail · Chen (2015) · CC BY 4.0\n{quality['raw_rows']:,} dòng gốc, 8 cột\n20 mã chọn từ 60 ngày đầu; {len(sales):,} product-day",
         'Nguồn UCI được đề bài gợi ý. Các cột gồm mã hóa đơn, mã hàng, mô tả, lượng, ngày, giá, khách và quốc gia. Chỉ lấy Anh và chọn danh mục từ giai đoạn khởi tạo để không nhìn tương lai. Nguồn không có quảng cáo hay giảm giá nên không tạo thêm cột giả.'),
        ('Phân tích dữ liệu',f'{zero:.2f}% mẫu train có lượng bán bằng zero\nĐỉnh tổng lượng bán train: {peak}\nTương quan giá lịch sử/lượng bán: {corr:.4f}',
         narrative),
        ('Tiền xử lý','Lọc hủy đơn/giá và lượng không dương\nGiữ duplicates có thể hợp lệ; thống kê rõ\nImpute → clip X → scale; one-hot mã hàng\nTất cả fit riêng trong từng fold',
         'Không có ID dòng nên không xóa trùng một cách máy móc. Pipeline học median, ngưỡng phân vị và scaler trên train của từng fold. Nhãn test và những đợt bán lớn không bị cắt, giúp phản ánh đúng sai số.'),
        ('Feature Engineering','Lag1=y(t−1), Lag7=y(t−7)\nMean7/Mean28: trung bình lịch sử shift(1)\nGiá gần nhất trước t · Tháng/quý/thứ/ngày năm',
         'Điểm quan trọng là shift trước rolling để không đưa y của ngày cần dự đoán vào X. Biến lịch biết trước được từ ngày dự đoán. Giá là giá đã quan sát trước t, không phải giá giả định của một chiến dịch. Không tính CLV hay rating khi thiếu dữ liệu.'),
        ('Linear Regression','y_hat = beta0 + tổng beta_j*x_j\nBình phương tối thiểu · fit_intercept True/False\nNhanh, dễ giải thích; khó học phi tuyến',
         'Beta0 là hệ số chặn, beta_j là trọng số của đặc trưng sau biến đổi. Mô hình tối thiểu hóa tổng bình phương lỗi. Đây là đối chứng đơn giản để xem những thuật toán cây có cải thiện được quan hệ phi tuyến hay không.'),
        ('Decision Tree','Chia ngưỡng để giảm tổng bình phương lỗi\nLá dự đoán trung bình nhãn\nDepth 4/8; leaf 5/15',
         'Cây chia dữ liệu thành những vùng có lượng bán gần nhau. Độ sâu và số mẫu tối thiểu mỗi lá kiểm soát độ phức tạp. Cây dễ minh họa nhưng nhạy với dữ liệu và có nguy cơ overfit nếu quá sâu.'),
        ('Random Forest','Trung bình 100 cây bootstrap\nDepth 6/12; leaf 3/10\nGiảm phương sai, học tương tác; tốn tài nguyên',
         'Random Forest dùng bagging: học nhiều cây trên mẫu bootstrap rồi lấy trung bình. Các tham số giới hạn cây nhằm phù hợp laptop. Ở cấu hình mặc định regressor, max_features là 1.0; ngẫu nhiên ở đây chủ yếu đến từ bootstrap.'),
        ('Gradient Boosting','F_m = F_(m−1) + eta*h_m\n80/140 cây; depth 2/3; eta=0.1\nHọc tuần tự để sửa sai số',
         'Boosting xây cây mới theo hướng giảm loss của mô hình hiện tại. Với loss bình phương, cây học phần dư. Khác với rừng trung bình các cây, boosting cộng dần những hiệu chỉnh và có thể nhạy ngoại lệ.'),
        ('Huấn luyện',f"Train: {info['train_rows']:,} · Test: {info['test_rows']:,}\n3 fold expanding-window theo ngày\nGridSearchCV tối ưu RMSE validation\nRolling one-day-ahead",
         'Tất cả sản phẩm cùng ngày nằm cùng fold. Trong đánh giá, sau khi ngày đã kết thúc thì số bán thật của ngày đó được dùng cho dự đoán ngày kế tiếp. Vì vậy đây là rolling một ngày, không phải dự báo nhiều ngày ngay từ đầu test. Test không tham gia tinh chỉnh.'),
        ('Đánh giá và so sánh',f"Chọn: {info['best_model']}\nCV RMSE: {info['metrics']['CV_RMSE']:.3f}\nTest MAE: {info['metrics']['MAE']:.3f} · RMSE: {info['metrics']['RMSE']:.3f}\nTest R²: {info['metrics']['R2']:.3f}",
         'Mô hình được chọn bằng RMSE validation thấp nhất. Bảng trong báo cáo có đủ MAE, MSE, RMSE, R² cho cả bốn mô hình và baseline. R² không phải tỷ lệ dự đoán đúng. Xem thêm residual để nhận biết lỗi tại các đợt bán lớn, và xem khoảng cách train-validation trước khi nhận xét overfit.'),
        ('Demo website','6 trang tiếng Việt · Biểu đồ tương tác\nChọn sản phẩm/ngày → tính lag từ lịch sử → dự đoán\nUpload CSV → kiểm tra → tải kết quả',
         'Em sẽ mở tổng quan, lọc dữ liệu và xem bảng so sánh. Sau đó chọn một sản phẩm để dự đoán ngày kế tiếp. Cuối cùng tải CSV mẫu, upload để dự đoán hàng loạt và thử mã sai để minh họa kiểm tra dữ liệu. Ứng dụng hiện chạy cục bộ, chưa phải hạ tầng production.'),
        ('Kết luận và phát triển','Quy trình thực nghiệm và demo đã có artifact\nGiới hạn: dữ liệu cũ, thiếu tồn kho/marketing\nTiếp theo: dữ liệu mới, baseline thời vụ, mô hình đếm, giám sát',
         'Đồ án tạo được quy trình có thể tái lập và công khai những giới hạn dữ liệu. Để vận hành thật cần cập nhật giao dịch, kiểm định thời gian dài hơn, theo dõi drift và đo chi phí thiếu/thừa hàng. Nhóm xin cảm ơn và sẵn sàng trả lời câu hỏi.')]
    presentation = Presentation(); presentation.slide_width=Inches(13.333); presentation.slide_height=Inches(7.5)
    markdown = ['# Nội dung 15 slide và lời thuyết trình']
    images = {4:'sales_over_time',12:'comparison_RMSE'}
    for index,(title,body,notes) in enumerate(slides):
        markdown.append(f'\n## Slide {index+1}: {title}\n\n{body}\n\n**Lời thuyết trình:** {notes}\n')
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.background.fill.solid(); slide.background.fill.fore_color.rgb=RGBColor.from_string('F5F7FB')
        heading=slide.shapes.add_textbox(Inches(.7), Inches(.5), Inches(12), Inches(.9)).text_frame
        heading.text=f'{index+1:02d}  {title}'
        heading.paragraphs[0].font.size=Pt(30); heading.paragraphs[0].font.bold=True
        heading.paragraphs[0].font.color.rgb=RGBColor.from_string('14344B')
        width=6 if index in images else 11.8
        content=slide.shapes.add_textbox(Inches(.8), Inches(1.7), Inches(width), Inches(4.8)).text_frame
        content.word_wrap=True
        for i,line in enumerate(body.splitlines()):
            paragraph=content.paragraphs[0] if i==0 else content.add_paragraph(); paragraph.text=line; paragraph.font.size=Pt(23); paragraph.space_after=Pt(20)
        if index in images:
            slide.shapes.add_picture(str(ROOT/f'results/figures/{images[index]}.png'), Inches(7), Inches(2), width=Inches(5.7))
        slide.notes_slide.notes_text_frame.text=notes
    presentation.save(docs/'presentation.pptx')
    (docs/'presentation.md').write_text('\n'.join(markdown),encoding='utf-8')
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [
        nbformat.v4.new_markdown_cell('# Predicting Product Sales\nEDA trên train; đọc kết quả thực nghiệm đã chạy. Chạy `python -m src.train` trước. Không fit lại dựa trên test.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport sys, json\nROOT = Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nsys.path.insert(0,str(ROOT))\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import display, Image\nsales=pd.read_csv(ROOT/'data/processed/sales.csv',parse_dates=['Date'],dtype={'StockCode':str})\ninfo=json.loads((ROOT/'results/best_model_info.json').read_text(encoding='utf-8'))\ntrain=sales[sales.Date<=info['train_end']]\nprint(sales.shape, train.shape)\ndisplay(train.head())"),
        nbformat.v4.new_code_cell("quality=json.loads((ROOT/'results/data_quality.json').read_text(encoding='utf-8'))\ndisplay(pd.Series(quality['missing'],name='Missing raw'))\nprint('Duplicates kept:',quality['exact_duplicates'])\ndisplay(train.dtypes)\ndisplay(train.describe())\ndisplay(train.isna().sum())"),
        nbformat.v4.new_markdown_cell('## EDA và đặc trưng\nMean7(t) chỉ sử dụng y trước t; danh mục chọn bằng 60 ngày khởi tạo. Biểu đồ không có cột quảng cáo/discount vì dữ liệu không cung cấp.'),
        nbformat.v4.new_code_cell("for name in ['distribution_UnitsSold','distribution_PriceHistory','sales_by_product','sales_over_time','sales_by_month','price_sales','outliers','correlation']:\n    display(Image(filename=str(ROOT/f'results/figures/{name}.png')))"),
        nbformat.v4.new_code_cell("from src.train import date_splits\nfor left,right in date_splits(train.reset_index(drop=True)):\n    print(train.iloc[left].Date.min(),train.iloc[left].Date.max(),'->',train.iloc[right].Date.min(),train.iloc[right].Date.max())\ndisplay(pd.read_csv(ROOT/'results/model_comparison.csv'))\ndisplay(pd.read_csv(ROOT/'results/feature_importance.csv'))"),
        nbformat.v4.new_code_cell("for name in ['comparison_MAE','comparison_MSE','comparison_RMSE','comparison_R2','actual_predicted','residual','feature_importance']:\n    display(Image(filename=str(ROOT/f'results/figures/{name}.png')))"),
        nbformat.v4.new_code_cell("from src.predict import predict_batch\nrequests=pd.read_csv(ROOT/'data/processed/prediction_template.csv',dtype={'StockCode':str})\ndisplay(predict_batch(requests))"),
        nbformat.v4.new_markdown_cell('## Nhận xét từ train\n'+narrative+'\n\n## Hạn chế\nDự báo một ngày với cập nhật thực tế; không dự báo cố định nhiều ngày. Không biết stockout, chưa kiểm định sản phẩm mới/marketing. Xem docs/report.md và docs/verification.md.')]
    notebook.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
    (ROOT/'notebooks').mkdir(exist_ok=True)
    nbformat.write(notebook, ROOT/'notebooks/analysis.ipynb')
    print('Created report.md, report.docx, presentation.md, presentation.pptx, analysis.ipynb')


if __name__ == '__main__':
    main()
