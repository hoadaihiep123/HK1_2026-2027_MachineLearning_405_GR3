"""Du doan email moi. Chay: python src/predict.py "Your email text"""
from pathlib import Path
import sys, joblib
BASE=Path(__file__).resolve().parents[1]
model=joblib.load(BASE/'models'/'Linear_SVM.joblib')
message=' '.join(sys.argv[1:]) if len(sys.argv)>1 else input('Nhap noi dung email: ')
print('Ket qua:', 'SPAM' if model.predict([message])[0] else 'NOT SPAM')
