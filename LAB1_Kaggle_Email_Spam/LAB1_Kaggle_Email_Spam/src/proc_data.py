"""LAB1 - Email Spam: ham xu ly van ban + du doan email moi (dung trong LAB1_code.ipynb)."""
import re


def clean_text(text) -> str:
    """Ve chu thuong, bo the HTML, dau cau/chu so, chuan hoa khoang trang."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_email(bundle, texts) -> list:
    """Phan loai email moi bang bundle da luu (tfidf + model). Tra ve SPAM / NOT SPAM."""
    matrix = bundle["tfidf"].transform([clean_text(t) for t in texts])
    return ["SPAM" if p == 1 else "NOT SPAM" for p in bundle["model"].predict(matrix)]
