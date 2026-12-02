"""Train and evaluate a spam/ham text classifier."""
import argparse
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, make_scorer)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

UCI_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'


def load_data(path=None):
    if path is None:
        with urlopen(UCI_URL, timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                raw = archive.read('SMSSpamCollection')
        df = pd.read_csv(io.BytesIO(raw), sep='\t', header=None,
                         names=['Category', 'Message'], quoting=3)
    else:
        df = pd.read_csv(path)
    if not {'Category', 'Message'}.issubset(df.columns):
        raise ValueError('CSV must have Category and Message columns.')
    df = df[['Category', 'Message']].dropna().copy()
    df['Category'] = df['Category'].astype(str).str.strip().str.lower()
    if not df['Category'].isin(['ham', 'spam']).all():
        raise ValueError('Category values must be ham or spam.')
    df['Message'] = df['Message'].astype(str).str.strip()
    df = df[df['Message'].ne('')].copy()
    df['key'] = df['Message'].str.lower().str.split().str.join(' ')
    conflicts = df.groupby('key')['Category'].transform('nunique').gt(1)
    df = df[~conflicts].drop_duplicates('key').drop(columns='key')
    counts = df['Category'].value_counts()
    if set(counts.index) != {'spam', 'ham'} or counts.min() < 10:
        raise ValueError('At least 10 distinct messages per class are required.')
    return df.reset_index(drop=True)


def train(data, output='artifacts'):
    x_train, x_test, y_train, y_test = train_test_split(
        data['Message'], data['Category'], test_size=0.2,
        random_state=3, stratify=data['Category'])
    pipeline = Pipeline([('tfidf', TfidfVectorizer()),
                         ('model', LogisticRegression(max_iter=2000, random_state=3))])
    common = {'tfidf__ngram_range': [(1, 1), (1, 2)],
              'tfidf__stop_words': [None, 'english']}
    grid = [dict(common, model=[LogisticRegression(max_iter=2000, random_state=3)],
                 model__C=[1, 10]),
            dict(common, model=[MultinomialNB()], model__alpha=[0.1, 1]),
            dict(common, model=[LinearSVC(random_state=3)], model__C=[0.5, 1])]
    search = GridSearchCV(pipeline, grid, scoring=make_scorer(f1_score, pos_label='spam', zero_division=0),
                          cv=StratifiedKFold(3, shuffle=True, random_state=3),
                          n_jobs=1, error_score='raise')
    search.fit(x_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(x_test)
    results = {'rows': len(data), 'class_counts': data['Category'].value_counts().to_dict(),
               'train_rows': len(x_train), 'test_rows': len(x_test),
               'model': type(model.named_steps['model']).__name__,
               'best_parameters': {k: str(v) for k, v in search.best_params_.items()},
               'cv_spam_f1': float(search.best_score_),
               'train_accuracy': float(model.score(x_train, y_train)),
               'test_accuracy': float(accuracy_score(y_test, predictions)),
               'test_report': classification_report(y_test, predictions, labels=['ham', 'spam'],
                                                    output_dict=True, zero_division=0),
               'confusion_matrix_labels': ['ham', 'spam'],
               'confusion_matrix': confusion_matrix(y_test, predictions, labels=['ham', 'spam']).tolist()}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / 'model.joblib')
    (out / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Original Category/Message CSV; defaults to UCI SMS data')
    parser.add_argument('--output', default='artifacts')
    args = parser.parse_args()
    print(json.dumps(train(load_data(args.data), args.output), indent=2))
