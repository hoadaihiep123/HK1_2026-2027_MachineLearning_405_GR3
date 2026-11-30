
import os
import re
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Đọc dữ liệu đã tiền xử lý
df = pd.read_csv("data/processed_emails.csv")
df = df.dropna(subset=["clean_text", "target"])

X = df["clean_text"]
y = df["target"].astype(int)

# 2. Chia dữ liệu 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. TF-IDF: chỉ fit trên tập Train
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# 4. Khởi tạo 3 mô hình
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),
    "Linear SVM": LinearSVC()
}

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []

# 5. Huấn luyện và đánh giá
for name, model in models.items():
    print(f"\nDang huan luyen: {name}")

    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    filename = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{filename}.pkl")

# 6. Lưu TF-IDF
joblib.dump(tfidf, "models/tfidf.pkl")

# 7. Lưu bảng kết quả
results_df = pd.DataFrame(results)
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\n===== KET QUA SO SANH =====")
print(results_df.to_string(index=False))
print("\nDa luu mo hinh va ket qua thanh cong!")
