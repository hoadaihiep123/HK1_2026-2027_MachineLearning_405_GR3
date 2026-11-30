from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parents[1]/'data'
raw=pd.read_csv(p/'spam_ham_dataset.csv')
if not {'text','label'}.issubset(raw.columns): raise ValueError(f'Columns: {list(raw.columns)}')
df=raw[['text','label']].dropna().copy();df['label']=df['label'].astype(str).str.lower().str.strip();df=df[df.label.isin(['spam','ham'])];df.to_csv(p/'emails.csv',index=False)
print('Imported',len(df),'rows')
