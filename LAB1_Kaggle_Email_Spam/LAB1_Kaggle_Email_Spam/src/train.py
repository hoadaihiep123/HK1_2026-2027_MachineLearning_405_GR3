"""LAB1 - Email Spam Classification. Chay: python src/train.py"""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib

BASE = Path(__file__).resolve().parents[1]

def load_data():
    df = pd.read_csv(BASE / 'data' / 'emails.csv')
    df = df[['text','label']].dropna().copy()
    df['text'] = df['text'].astype(str).str.replace(r'<[^>]*>', ' ', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()
    df = df[df['text'].str.len() > 0]
    df['target'] = (df['label'].str.lower() == 'spam').astype(int)
    return df

def train():
    (BASE / 'results').mkdir(exist_ok=True)
    (BASE / 'models').mkdir(exist_ok=True)
    df = load_data()
    x_train,x_test,y_train,y_test = train_test_split(df['text'],df['target'],test_size=0.2,random_state=42,stratify=df['target'])
    algorithms = {
        'Naive_Bayes': MultinomialNB(),
        'Logistic_Regression': LogisticRegression(max_iter=1500,random_state=42),
        'Linear_SVM': LinearSVC(random_state=42),
    }
    rows=[]
    for name, classifier in algorithms.items():
        pipe = Pipeline([('tfidf',TfidfVectorizer(lowercase=True,stop_words='english',max_features=10000,ngram_range=(1,2))),('classifier',classifier)])
        pipe.fit(x_train,y_train)
        predicted=pipe.predict(x_test)
        metrics={'model':name,'accuracy':accuracy_score(y_test,predicted),'precision':precision_score(y_test,predicted,zero_division=0),'recall':recall_score(y_test,predicted,zero_division=0),'f1':f1_score(y_test,predicted,zero_division=0)}
        rows.append(metrics)
        joblib.dump(pipe,BASE/'models'/f'{name}.joblib')
        (BASE/'results'/f'{name}_classification_report.txt').write_text(classification_report(y_test,predicted,target_names=['ham','spam'],zero_division=0),encoding='utf-8')
        cm=confusion_matrix(y_test,predicted,labels=[0,1])
        pd.DataFrame(cm,index=['true_ham','true_spam'],columns=['pred_ham','pred_spam']).to_csv(BASE/'results'/f'{name}_confusion_matrix.csv')
        fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=['ham','spam']).plot(ax=ax,cmap='Blues',colorbar=False);ax.set_title(name.replace('_',' '));fig.tight_layout();fig.savefig(BASE/'results'/f'{name}_confusion_matrix.png',dpi=160);plt.close(fig)
        print(name,metrics)
    summary=pd.DataFrame(rows).sort_values('f1',ascending=False)
    summary.to_csv(BASE/'results'/'model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4));summary.set_index('model')[['accuracy','precision','recall','f1']].plot(kind='bar',ax=ax);ax.set_ylim(0,1.05);ax.set_ylabel('Score');ax.set_title('Model comparison (test set)');ax.tick_params(axis='x',rotation=15);fig.tight_layout();fig.savefig(BASE/'results'/'model_comparison.png',dpi=160);plt.close(fig)
    pd.DataFrame({'text':x_test.values,'actual':y_test.values}).to_csv(BASE/'results'/'test_samples.csv',index=False)
    (BASE/'results'/'experiment_info.json').write_text(json.dumps({'total_emails':len(df),'train_samples':len(x_train),'test_samples':len(x_test),'random_state':42,'split':'80/20 stratified','tfidf_fit':'training data only','best_by_f1':summary.iloc[0]['model']},indent=2),encoding='utf-8')
    return summary

if __name__=='__main__': train()
