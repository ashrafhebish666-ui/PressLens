from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from model.preprocess import clean

@lru_cache(maxsize=1)
def load_model():
    return joblib.load(Path(__file__).with_name('presslens.pkl'))

def inference(data):
    if not isinstance(data, str) or len(data)>12000:
        raise ValueError('Provide an English article up to 12,000 characters.')
    model = load_model()
    vectorizer, clf = model.steps[0][1], model.steps[1][1]
    features = vectorizer.transform([clean(data)])
    if features.nnz < 3:
        raise ValueError('Add more context. At least three distinct known terms are needed.')
    scores = clf.decision_function(features)[0]
    first, second = np.argsort(-scores)[:2]
    idx = features.indices
    delta = features.data * (clf.coef_[first,idx] - clf.coef_[second,idx])
    terms = {word:value for word,value in zip(vectorizer.inverse_transform(features)[0],delta)}
    return dict(topic=str(clf.classes_[first]), runner=str(clf.classes_[second]),
                gap=float(scores[first]-scores[second]), count=int(features.nnz),
                scores={str(clf.classes_[i]):float(scores[i]) for i in np.argsort(-scores)},
                terms=sorted(terms.items(),key=lambda item:-item[1]),
                intercept=float(clf.intercept_[first]-clf.intercept_[second]))
