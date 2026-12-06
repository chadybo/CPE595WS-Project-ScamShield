"""Helpers to explain predictions of the linear text models (LR, Naive Bayes, SVM)."""
import numpy as np


def term_weights(clf) -> np.ndarray:
    """
    One weight per feature: positive pushes toward spam, negative toward ham.
    Works for logistic regression, Naive Bayes, and a calibrated linear SVM.
    """
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_).ravel()
    if hasattr(clf, "feature_log_prob_"):
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    if hasattr(clf, "calibrated_classifiers_"):
        return np.mean([c.estimator.coef_.ravel() for c in clf.calibrated_classifiers_], axis=0)
    raise TypeError(f"Can't get term weights from {type(clf).__name__}")


def top_terms(vectorizer, weights, text: str, k: int = 5) -> list[str]:
    """Words in this text that pushed the score toward spam the most."""
    vec = vectorizer.transform([text]).tocsr()
    contrib = vec.multiply(weights).tocsr()
    pairs = sorted(zip(contrib.indices, contrib.data), key=lambda p: p[1], reverse=True)
    vocab = vectorizer.get_feature_names_out()
    return [vocab[i] for i, v in pairs if v > 0][:k]
