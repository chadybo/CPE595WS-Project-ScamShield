"""
ScamShield: compare logistic regression, Naive Bayes, and a linear SVM.

Each model is tuned on the validation set for each feature set, using the same
cleaned data and the same 70/15/15 split as train_baseline.py.

Usage (from the ml/ folder):
    python train_models.py          # tune + compare on the validation set
    python train_models.py --test   # also run the final, one-time test set evaluation

Outputs (results/):
    model_comparison.csv      best settings + validation metrics for every model and feature set
    model_comparison.png      F1 by model and feature set
    cm_<model>_<split>.png    confusion matrices for the text models
    top_features.png          words the app model weighs most toward spam and ham
    test_metrics.csv          (--test only) test set metrics for every tuned model
Outputs (models/):
    best_app.joblib           best text model, loaded by serve.py
    best_app.json             which model it is and how it scored
"""
import argparse
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

from explain import term_weights
from train_baseline import (
    MODELS_DIR,
    NUMERIC,
    RESULTS_DIR,
    SEED,
    load_data,
    make_splits,
    text_vectorizer,
)

FEATURE_SETS = ["text_only", "subject_only", "numeric_only", "combined"]
MODEL_NAMES = {"logreg": "Logistic regression", "naive_bayes": "Naive Bayes", "linear_svm": "Linear SVM"}


def build_features(name: str, nonnegative: bool) -> ColumnTransformer:
    """Naive Bayes needs non-negative inputs, so it gets 0..1 scaling instead of z-scores."""
    scaler = MinMaxScaler() if nonnegative else StandardScaler()
    # Counts are very skewed; log1p makes them closer to the normal shape Gaussian NB assumes
    numeric_only = FunctionTransformer(np.log1p) if nonnegative else StandardScaler()
    blocks = {
        "text_only": [("text", text_vectorizer(), "text")],
        "subject_only": [("text", text_vectorizer(), "Subject")],
        "numeric_only": [("num", numeric_only, NUMERIC)],
        "combined": [("text", text_vectorizer(), "text"), ("num", scaler, NUMERIC)],
    }
    return ColumnTransformer(blocks[name])


def candidates(model: str, feature_set: str):
    """(settings, classifier) pairs to try for one model."""
    if model == "logreg":
        return [({"C": c}, LogisticRegression(C=c, max_iter=3000, random_state=SEED)) for c in [0.1, 1, 10, 100]]
    if model == "linear_svm":
        return [({"C": c}, LinearSVC(C=c, random_state=SEED)) for c in [0.01, 0.1, 1, 10]]
    if feature_set == "numeric_only":
        return [({"var_smoothing": v}, GaussianNB(var_smoothing=v)) for v in [1e-9, 1e-6, 1e-3]]
    return [({"alpha": a}, MultinomialNB(alpha=a)) for a in [0.01, 0.1, 1.0]]


def scores(clf, X) -> np.ndarray:
    """A spam score for ROC AUC: probability if the model has one, else the SVM margin."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def metrics(clf, X, y) -> dict:
    pred = clf.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, scores(clf, X)),
        "false_negatives": int(fn),
        "false_positives": int(fp),
    }


def save_confusion_matrix(clf, X, y, title: str, path):
    cm = confusion_matrix(y, clf.predict(X))
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_comparison(table: pd.DataFrame):
    pivot = table.pivot(index="feature_set", columns="model", values="f1").loc[FEATURE_SETS]
    pivot = pivot[list(MODEL_NAMES)].rename(columns=MODEL_NAMES)
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), rot=0, color=["#4C72B0", "#55A868", "#DD8452"])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1 (validation)")
    ax.set_xlabel("")
    ax.set_title("Model comparison by feature set")
    ax.legend(loc="lower left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=120)
    plt.close()


def plot_top_features(pipeline, k: int = 15):
    vocab = pipeline.named_steps["features"].named_transformers_["text"].get_feature_names_out()
    weights = term_weights(pipeline.named_steps["clf"])
    order = np.argsort(weights)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, idx, name, color in [
        (axes[0], order[::-1][:k], "spam", "#DD5555"),
        (axes[1], order[:k], "ham", "#4C72B0"),
    ]:
        ax.barh(vocab[idx][::-1], np.abs(weights[idx])[::-1], color=color)
        ax.set_title(f"Strongest {name} signals")
        ax.set_xlabel("Weight")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "top_features.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="also run the final test set evaluation")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = load_data()
    train, val, test = make_splits(df)
    print(f"Rows: {len(df)}  train={len(train)}  val={len(val)}  test={len(test)}\n")

    rows, best = [], {}
    for feature_set in FEATURE_SETS:
        # Fit each feature transformer once and reuse it for every classifier
        prepared = {}
        for nonneg in (False, True):
            features = build_features(feature_set, nonneg).fit(train)
            prepared[nonneg] = (features, features.transform(train), features.transform(val))

        for model in MODEL_NAMES:
            features, X_train, X_val = prepared[model == "naive_bayes"]

            top = None
            for settings, clf in candidates(model, feature_set):
                start = time.time()
                clf.fit(X_train, train["label"])
                result = metrics(clf, X_val, val["label"])
                if top is None or result["f1"] > top[1]["f1"]:
                    top = (settings, result, clf, time.time() - start)

            settings, result, clf, seconds = top
            best[(model, feature_set)] = (features, clf, settings)
            rows.append({"model": model, "feature_set": feature_set, "settings": json.dumps(settings),
                         **result, "fit_seconds": round(seconds, 2)})
            print(f"{feature_set:>13} | {MODEL_NAMES[model]:<19} {settings}  F1={result['f1']:.3f}")

    table = pd.DataFrame(rows)
    baseline_f1 = table[table.model == "logreg"].set_index("feature_set")["f1"]
    # Success criterion: share of the baseline's errors (1 - F1) that a model removes
    table["error_reduction_vs_logreg"] = [
        (1 - baseline_f1[r.feature_set] - (1 - r.f1)) / max(1 - baseline_f1[r.feature_set], 1e-9)
        for r in table.itertuples()
    ]
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_comparison(table)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print("\nValidation results\n")
        print(table.drop(columns=["settings", "fit_seconds"]).to_string(index=False))

    # Confusion matrices for the text models (the ones the app can use)
    for model in MODEL_NAMES:
        features, clf, _ = best[(model, "text_only")]
        save_confusion_matrix(clf, features.transform(val), val["label"],
                              f"{MODEL_NAMES[model]}: text_only (val)", RESULTS_DIR / f"cm_{model}_val.png")

    # Export the best text model for the web app. SVM gets calibrated so it can output probabilities.
    text_rows = table[table.feature_set == "text_only"].sort_values("f1", ascending=False)
    winner = text_rows.iloc[0]
    features, clf, settings = best[(winner.model, "text_only")]
    if winner.model == "linear_svm":
        clf = CalibratedClassifierCV(LinearSVC(**settings, random_state=SEED), cv=3)
        clf.fit(features.transform(train), train["label"])
    app_model = Pipeline([("features", features), ("clf", clf)])
    joblib.dump(app_model, MODELS_DIR / "best_app.joblib")
    info = {"model": winner.model, "model_name": MODEL_NAMES[winner.model], "feature_set": "text_only",
            "settings": settings, "val_f1": round(winner.f1, 4), "val_accuracy": round(winner.accuracy, 4)}
    (MODELS_DIR / "best_app.json").write_text(json.dumps(info, indent=2))
    plot_top_features(app_model)
    print(f"\nApp model: {info['model_name']} {settings} (val F1 {winner.f1:.3f}) -> {MODELS_DIR / 'best_app.joblib'}")

    if args.test:
        test_rows = []
        for (model, feature_set), (features, clf, settings) in best.items():
            X_test = features.transform(test)
            test_rows.append({"model": model, "feature_set": feature_set, **metrics(clf, X_test, test["label"])})
            if feature_set == "text_only":
                save_confusion_matrix(clf, X_test, test["label"], f"{MODEL_NAMES[model]}: text_only (test)",
                                      RESULTS_DIR / f"cm_{model}_test.png")
        test_table = pd.DataFrame(test_rows)
        test_table.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
            print("\nFinal test set results\n")
            print(test_table.to_string(index=False))

    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
