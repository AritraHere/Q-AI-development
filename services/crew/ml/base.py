"""Shared helpers for sklearn model artefacts."""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Callable, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def _load_or_train_classifier(
    model_prefix: str,
    data_generator: Callable[[], Tuple[list[str], list[str]]],
) -> Tuple[TfidfVectorizer, LogisticRegression]:
    os.makedirs(MODEL_DIR, exist_ok=True)
    vec_path = os.path.join(MODEL_DIR, f"{model_prefix}_vectorizer.pkl")
    clf_path = os.path.join(MODEL_DIR, f"{model_prefix}_classifier.pkl")

    if os.path.exists(vec_path) and os.path.exists(clf_path):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with open(vec_path, "rb") as f_vec, open(clf_path, "rb") as f_clf:
                    return pickle.load(f_vec), pickle.load(f_clf)
        except Exception:
            pass

    texts, labels = data_generator()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(vectorizer.fit_transform(texts), labels)
    with open(vec_path, "wb") as f_vec, open(clf_path, "wb") as f_clf:
        pickle.dump(vectorizer, f_vec)
        pickle.dump(clf, f_clf)
    return vectorizer, clf


def _predict_with_confidence(
    text: str,
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
) -> Tuple[str, float]:
    X = vectorizer.transform([text])
    label = clf.predict(X)[0]
    confidence = float(max(clf.predict_proba(X)[0])) if hasattr(clf, "predict_proba") else 1.0
    return str(label), confidence


def force_retrain_classifier(
    model_prefix: str,
    data_generator: Callable[[], Tuple[list[str], list[str]]],
) -> Tuple[TfidfVectorizer, LogisticRegression]:
    for suffix in ("vectorizer", "classifier"):
        path = os.path.join(MODEL_DIR, f"{model_prefix}_{suffix}.pkl")
        if os.path.exists(path):
            os.remove(path)
    return _load_or_train_classifier(model_prefix, data_generator)
