
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Thu muc goc du an
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed_emails.csv"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Doc du lieu da xu ly
df = pd.read_csv(DATA_PATH)

print("Cac cot du lieu:", df.columns.tolist())

# Kiem tra cac cot can thiet
required_columns = {"clean_text", "label"}
if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Du lieu can co cac cot: {required_columns}"
    )

# Chia du lieu giong luc huan luyen
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["target"],
    test_size=0.2,
    random_state=42,
    stratify=df["target"]
)

# Tai TF-IDF da huan luyen
tfidf = joblib.load(MODELS_DIR / "tfidf.pkl")
X_test_tfidf = tfidf.transform(X_test)

models = {
    "naive_bayes": "naive_bayes.pkl",
    "logistic_regression": "logistic_regression.pkl",
    "linear_svm": "linear_svm.pkl"
}

all_metrics = []

for model_name, filename in models.items():
    print(f"\nDang danh gia: {model_name}")

    model = joblib.load(MODELS_DIR / filename)
    y_pred = model.predict(X_test_tfidf)

    # 1. Metrics
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred)
    }

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / f"{model_name}_metrics.csv",
        index=False
    )

    all_metrics.append(metrics)

    # 2. Predictions
    predictions = pd.DataFrame({
        "Email": X_test.to_numpy(),
        "Actual": y_test.to_numpy(),
        "Predicted": y_pred
    })

    predictions.to_csv(
        OUTPUT_DIR / f"{model_name}_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 3. Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Ham", "Actual_Spam"],
        columns=["Predicted_Ham", "Predicted_Spam"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
    )

    print("Da xuat 3 file CSV thanh cong!")

# 4. Bang tong hop
summary = pd.DataFrame(all_metrics)

summary.to_csv(
    OUTPUT_DIR / "all_models_metrics.csv",
    index=False
)

print("\nHOAN THANH!")
print("Thu muc ket qua:", OUTPUT_DIR)
print(summary)
