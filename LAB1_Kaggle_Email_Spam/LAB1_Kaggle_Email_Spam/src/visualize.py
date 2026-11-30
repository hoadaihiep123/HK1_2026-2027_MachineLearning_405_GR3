
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

os.makedirs("results", exist_ok=True)

# 1. Đọc bảng kết quả
results = pd.read_csv("results/model_comparison.csv")

# 2. Biểu đồ so sánh 4 chỉ số
metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

plot_data = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))
sns.barplot(
    data=plot_data,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Comparison of Machine Learning Models")
plt.ylabel("Score")
plt.xlabel("Algorithm")
plt.ylim(0, 1.1)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)
plt.close()

print("Da tao bieu do so sanh mo hinh.")

# 3. Đọc dữ liệu đã xử lý
df = pd.read_csv("data/processed_emails.csv")
df = df.dropna(subset=["clean_text", "target"])

X = df["clean_text"]
y = df["target"].astype(int)

# Chia dữ liệu giống lúc huấn luyện
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Tải TF-IDF đã lưu
tfidf = joblib.load("models/tfidf.pkl")
X_test_vec = tfidf.transform(X_test)

# 5. Vẽ Confusion Matrix
model_files = {
    "Naive Bayes": "naive_bayes.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Linear SVM": "linear_svm.pkl"
}

for name, filename in model_files.items():
    model = joblib.load("models/" + filename)
    y_pred = model.predict(X_test_vec)

    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Spam", "Spam"],
        yticklabels=["Not Spam", "Spam"]
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    output_name = filename.replace(".pkl", "")
    plt.savefig(
        f"results/confusion_matrix_{output_name}.png",
        dpi=300
    )
    plt.close()

    print(f"Da tao Confusion Matrix: {name}")

print("\nHOAN THANH PHAN 5!")
