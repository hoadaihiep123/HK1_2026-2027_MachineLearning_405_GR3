"""Giao diện demo tiếng Việt: python -m streamlit run app.py."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import ROOT, FEATURES
from src.predict import predict_batch

st.set_page_config(page_title='SalesLab | Dự đoán doanh số', page_icon='📈', layout='wide')
st.markdown('''<style>
.stApp {background: #f5f7fb;} h1,h2,h3 {color:#14344b;}
[data-testid="stMetric"] {background:white;padding:18px;border-radius:14px;border:1px solid #dae4ef;}
[data-testid="stSidebar"] {background:#e8eff7;}
.block-container {padding-top:2rem;} .stButton>button {border-radius:9px;}
</style>''', unsafe_allow_html=True)
st.sidebar.title('📈 SalesLab')
st.sidebar.caption('PREDICTING PRODUCT SALES')
pages = ['Tổng quan', 'Phân tích dữ liệu', 'So sánh mô hình', 'Dự đoán doanh số', 'Dự đoán hàng loạt', 'Giới thiệu thuật toán']
page = st.sidebar.radio('Điều hướng', pages)
st.sidebar.info('Đơn vị: sản phẩm / ngày\n\nThị trường: United Kingdom\n\nGiao thức: dự đoán trước 1 ngày')

if not (ROOT / 'results/best_model_info.json').exists():
    st.warning('Chưa có mô hình. Chạy: python -m src.train'); st.stop()


@st.cache_data
def load_data():
    sales = pd.read_csv(ROOT / 'data/processed/sales.csv', parse_dates=['Date'], dtype={'StockCode':str})
    comparison = pd.read_csv(ROOT / 'results/model_comparison.csv')
    info = json.loads((ROOT / 'results/best_model_info.json').read_text(encoding='utf-8'))
    catalog = json.loads((ROOT / 'data/processed/catalog.json').read_text(encoding='utf-8'))
    predictions = pd.read_csv(ROOT / 'results/predictions.csv')
    importance = pd.read_csv(ROOT / 'results/feature_importance.csv')
    return sales, comparison, info, catalog, predictions, importance


sales, comparison, info, catalog, predictions, importance = load_data()
st.caption('ĐỒ ÁN MACHINE LEARNING · UCI ONLINE RETAIL')
st.title(page)

if page == pages[0]:
    st.subheader('Dự đoán doanh số bán sản phẩm bằng Machine Learning')
    st.write('Ước lượng số lượng bán ngày tiếp theo để hỗ trợ lập kế hoạch tồn kho. So sánh bốn thuật toán hồi quy với baseline trên dữ liệu giao dịch thực.')
    cols = st.columns(4)
    for col, label, value in zip(cols, ['Mẫu product-day', 'Đầu vào pipeline', 'Lượng bán trung bình', 'Sản phẩm'],
                                  [f'{len(sales):,}', len(FEATURES), f'{sales.UnitsSold.mean():.2f}', sales.StockCode.nunique()]):
        col.metric(label, value)
    st.success(f"Mô hình được chọn bằng validation: {info['best_model']}")
    cols = st.columns(4)
    for col, key in zip(cols, ['MAE','MSE','RMSE','R2']): col.metric(key, f"{info['metrics'][key]:.3f}")
    st.plotly_chart(px.line(sales.groupby('Date', as_index=False).UnitsSold.sum(), x='Date', y='UnitsSold', title='Tổng lượng bán quan sát theo ngày'), use_container_width=True)
    st.caption(f"Train: {info['train_start']} → {info['train_end']} | Test: {info['test_start']} → {info['test_end']}. Test 20% số ngày cuối; cập nhật lịch sử thực sau mỗi ngày.")
    st.info('Đây là lượng bán quan sát, chưa phải nhu cầu tiềm năng: dữ liệu không ghi nhận tồn kho hay hết hàng.')

elif page == pages[1]:
    chosen = st.multiselect('Sản phẩm', list(catalog), default=list(catalog)[:5], format_func=lambda x:f'{x} · {catalog[x]}')
    selected_range = st.date_input('Khoảng ngày', value=(sales.Date.min().date(), sales.Date.max().date()))
    if len(selected_range) != 2:
        st.info('Chọn đủ ngày bắt đầu và kết thúc.'); st.stop()
    start, end = selected_range
    subset = sales[sales.StockCode.isin(chosen) & sales.Date.between(pd.Timestamp(start), pd.Timestamp(end))]
    if subset.empty: st.info('Bộ lọc không có dữ liệu.'); st.stop()
    st.dataframe(subset, use_container_width=True)
    with st.expander('Thống kê mô tả'): st.dataframe(subset.describe())
    chart = st.selectbox('Biểu đồ', ['Theo thời gian','Theo sản phẩm','Theo tháng','Phân phối lượng bán','Phân phối giá','Giá và lượng bán','Boxplot','Tương quan'])
    if chart == 'Theo thời gian': fig = px.line(subset.groupby('Date', as_index=False).UnitsSold.sum(), x='Date', y='UnitsSold')
    elif chart == 'Theo sản phẩm': fig = px.bar(subset.groupby('StockCode', as_index=False).UnitsSold.sum(), x='StockCode', y='UnitsSold')
    elif chart == 'Theo tháng':
        monthly = subset.assign(Month=subset.Date.dt.to_period('M').astype(str)).groupby('Month',as_index=False).UnitsSold.sum()
        fig = px.bar(monthly,x='Month',y='UnitsSold')
    elif chart == 'Phân phối lượng bán': fig = px.histogram(subset, x='UnitsSold', nbins=50)
    elif chart == 'Phân phối giá': fig = px.histogram(subset, x='PriceHistory', nbins=50)
    elif chart == 'Giá và lượng bán': fig = px.scatter(subset, x='PriceHistory', y='UnitsSold', color='StockCode')
    elif chart == 'Boxplot': fig = px.box(subset, x='StockCode', y='UnitsSold')
    else: fig = px.imshow(subset.select_dtypes('number').corr(), text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1,zmax=1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Tương quan không chứng minh quan hệ nhân quả. Không có cột danh mục, quảng cáo hoặc giảm giá trong dữ liệu nguồn.')

elif page == pages[2]:
    st.success(f"Chọn {info['best_model']} vì RMSE validation thấp nhất ({info['metrics']['CV_RMSE']:.3f}).")
    st.dataframe(comparison, use_container_width=True)
    metric = st.selectbox('Chỉ số so sánh', ['RMSE','MAE','MSE','R2','CV_RMSE','Train_RMSE'])
    st.plotly_chart(px.bar(comparison,x='Model',y=metric,color='Model'),use_container_width=True)
    a,b = st.columns(2)
    a.plotly_chart(px.scatter(predictions,x='Actual',y='Predicted',title='Thực tế và dự đoán — test'),use_container_width=True)
    residual = predictions.assign(Residual=predictions.Actual-predictions.Predicted)
    b.plotly_chart(px.scatter(residual,x='Predicted',y='Residual',title='Phần dư — test'),use_container_width=True)
    st.plotly_chart(px.bar(importance,x='Importance',y='Feature',orientation='h',title='Permutation importance trên mẫu train'),use_container_width=True)
    st.caption('Importance mô tả độ nhạy của mô hình, không đo tác động nhân quả. Không dùng test để chọn mô hình hay chỉnh tham số.')

elif page == pages[3]:
    st.write('Chọn sản phẩm và ngày. Hệ thống tự lấy lịch sử trước ngày đó để tính lag và trung bình trượt.')
    last = sales.Date.max().date()
    with st.form('single_prediction'):
        product = st.selectbox('Sản phẩm', list(catalog), format_func=lambda x:f'{x} · {catalog[x]}')
        date = st.date_input('Ngày dự đoán', value=last+pd.Timedelta(days=1), min_value=sales.Date.min().date(), max_value=last+pd.Timedelta(days=1))
        submit = st.form_submit_button('Dự đoán lượng bán', type='primary')
    if submit:
        try:
            result = predict_batch(pd.DataFrame({'StockCode':[product], 'Date':[str(date)]}))
            value = result.PredictedUnits.iloc[0]
            st.metric('Lượng bán dự đoán', f'{value:.2f} sản phẩm / ngày')
            if value < 0: st.warning('Mô hình hồi quy trả giá trị âm. Không diễn giải thành lượng bán vật lý; cân nhắc mô hình đếm trong hướng phát triển.')
            st.dataframe(result)
        except ValueError as error: st.error(str(error))
    st.caption('Không hỗ trợ mô phỏng chiến dịch marketing vì nguồn không có dữ liệu chiến dịch. Giá đầu vào là giá lịch sử, không phải giá khuyến mại giả định.')

elif page == pages[4]:
    st.write('CSV UTF-8 có StockCode và Date. Mỗi dòng là một sản phẩm-ngày, không vượt quá ngày sau ngày cuối lịch sử.')
    st.download_button('Tải CSV mẫu', (ROOT / 'data/processed/prediction_template.csv').read_bytes(), 'prediction_template.csv', 'text/csv')
    upload = st.file_uploader('Chọn CSV (tối đa 10.000 dòng)', type=['csv'])
    if upload is not None:
        try:
            requests = pd.read_csv(upload, dtype={'StockCode':str})
            output = predict_batch(requests)
            st.dataframe(output, use_container_width=True)
            if (output.PredictedUnits < 0).any(): st.warning('Có dự đoán âm; xem hạn chế mô hình hồi quy.')
            st.download_button('Tải kết quả', output.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
        except (ValueError, pd.errors.ParserError, UnicodeError) as error: st.error(f'Dữ liệu không hợp lệ: {error}')

else:
    st.markdown((ROOT / 'docs/algorithm_explanation.md').read_text(encoding='utf-8'))
    st.subheader('Quy trình hệ thống')
    st.write('UCI → kiểm tra dữ liệu → chọn danh mục bằng 60 ngày đầu → đặc trưng quá khứ → chia theo ngày → CV theo thời gian → chọn bằng validation → đánh giá test → lưu pipeline → Streamlit.')
