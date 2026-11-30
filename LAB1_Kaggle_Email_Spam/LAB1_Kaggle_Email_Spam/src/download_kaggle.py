"""Download authentic Kaggle dataset; run python src/download_kaggle.py"""
from pathlib import Path
import pandas as pd
import kagglehub
BASE=Path(__file__).resolve().parents[1]
folder=Path(kagglehub.dataset_download('venky73/spam-mails-dataset'))
files=list(folder.rglob('spam_ham_dataset.csv'))
if not files: raise FileNotFoundError(f'Cannot find spam_ham_dataset.csv in {folder}')
raw=pd.read_csv(files[0]); print('Kaggle columns:',raw.columns.tolist())
if not {'text','label'}.issubset(raw.columns): raise ValueError('Unexpected dataset columns')
clean=raw[['text','label']].dropna().copy()
clean['label']=clean['label'].astype(str).str.lower().str.strip()
clean=clean[clean['label'].isin(['spam','ham'])]
clean.to_csv(BASE/'data'/'emails.csv',index=False)
print('Saved',len(clean),'emails to data/emails.csv')
