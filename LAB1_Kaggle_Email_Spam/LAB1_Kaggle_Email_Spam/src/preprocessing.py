
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Đọc dữ liệu Kaggle
df = pd.read_csv("data/spam_ham_dataset.csv")

print("5 dòng dữ liệu đầu tiên:")
print(df.head())

# 2. Chọn cột cần thiết
df = df[["text", "label"]].copy()

# 3. Xóa dữ liệu trống và trùng lặp
df = df.dropna()
df = df.drop_duplicates()

# 4. Hàm làm sạch văn bản
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

# Loại bỏ email rỗng sau làm sạch
df = df[df["clean_text"] != ""].copy()

# 5. Chuyển nhãn thành số
df["target"] = df["label"].str.lower().map({
    "ham": 0,
    "spam": 1
})

df = df.dropna(subset=["target"])
df["target"] = df["target"].astype(int)

# 6. Chia tập dữ liệu
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["target"],
    test_size=0.2,
    random_state=42,
    stratify=df["target"]
)

# 7. Chuyển văn bản thành vector TF-IDF
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 8. In kết quả
print("\nTổng số email:", len(df))
print("Tập huấn luyện:", len(X_train))
print("Tập kiểm tra:", len(X_test))
print("Số đặc trưng TF-IDF:", X_train_tfidf.shape[1])

# 9. Lưu dữ liệu đã làm sạch
df.to_csv(
    "data/processed_emails.csv",
    index=False
)

print("\nĐã lưu dữ liệu tiền xử lý thành công!")
