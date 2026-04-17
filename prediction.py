# -*- coding: utf-8 -*-
"""
Created on Mon Dec  4 17:45:40 2017

@author: NishitP
"""

import pickle
import csv
import sys
import types
from pathlib import Path

from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

#doc_new = ['obama is running for president in 2016']


MODEL_PATH = Path(__file__).resolve().with_name('final_model.sav')
TRAIN_PATH = Path(__file__).resolve().with_name('train.csv')


def _register_legacy_sklearn_shims():
    legacy_logistic_module = types.ModuleType('sklearn.linear_model.logistic')
    legacy_logistic_module.LogisticRegression = LogisticRegression
    sys.modules.setdefault('sklearn.linear_model.logistic', legacy_logistic_module)


def _load_model():
    _register_legacy_sklearn_shims()
    with MODEL_PATH.open('rb') as model_file:
        model = pickle.load(model_file)

    try:
        model.predict(['compatibility check'])
    except NotFittedError:
        return _build_fallback_model()
    except Exception:
        return _build_fallback_model()

    return model


def _build_fallback_model():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError('train.csv was not found next to prediction.py')

    statements = []
    labels = []
    with TRAIN_PATH.open('r', encoding='utf-8', newline='') as training_file:
        reader = csv.DictReader(training_file)
        for row in reader:
            statements.append(str(row['Statement']))
            labels.append(str(row['Label']))

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 5), use_idf=True, smooth_idf=False)),
        ('clf', LogisticRegression(C=1, max_iter=1000)),
    ])
    pipeline.fit(statements, labels)

    with MODEL_PATH.open('wb') as model_file:
        pickle.dump(pipeline, model_file)

    return pipeline

var = input("Please enter the news text you want to verify: ")
print("You entered: " + str(var))


#function to run for prediction
def detecting_fake_news(var):    
#retrieving the best model for prediction call
    load_model = _load_model()
    prediction = load_model.predict([var])
    prob = load_model.predict_proba([var])

    return (print("The given statement is ",prediction[0]),
        print("The truth probability score is ",prob[0][1]))


if __name__ == '__main__':
    detecting_fake_news(var)