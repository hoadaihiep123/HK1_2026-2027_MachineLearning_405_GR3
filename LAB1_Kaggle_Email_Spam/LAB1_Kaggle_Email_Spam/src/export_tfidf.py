
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# 1. Đường dẫn dự án
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "data_processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Đọc dữ liệu đã xử lý
df = pd.read_csv(DATA_DIR / "processed_emails.csv")
df = df.dropna(subset=["clean_text", "target"])

X = df["clean_text"]
y = df["target"].astype(int)

# 3. Chia Train/Test giống lúc huấn luyện
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Tải TF-IDF đã huấn luyện
tfidf = joblib.load(BASE_DIR / "models" / "tfidf.pkl")

# Chỉ transform, KHÔNG fit lại
X_train_vec = tfidf.transform(X_train)
X_test_vec = tfidf.transform(X_test)

# 5. Lấy tên các đặc trưng
feature_names = tfidf.get_feature_names_out()

# 6. Tạo DataFrame
train_df = pd.DataFrame(
    X_train_vec.toarray(),
    columns=feature_names
)

test_df = pd.DataFrame(
    X_test_vec.toarray(),
    columns=feature_names
)

# 7. Thêm nhãn Spam/Ham
train_df.insert(
    0, "Category",
    y_train.map({0: "ham", 1: "spam"}).to_numpy()
)

test_df.insert(
    0, "Category",
    y_test.map({0: "ham", 1: "spam"}).to_numpy()
)

# 8. Xuất CSV
train_df.to_csv(
    OUTPUT_DIR / "train_tfidf.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test_tfidf.csv",
    index=False
)

print("Xuat TF-IDF thanh cong!")
print("Train:", train_df.shape)
print("Test:", test_df.shape)
print("Thu muc:", OUTPUT_DIR)
