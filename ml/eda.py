"""
ScamShield EDA: quick look at the Enron spam dataset.

Usage (from the ml/ folder):
    python eda.py

Outputs (results/eda/):
    summary.csv           row counts, duplicates, class balance, average lengths
    class_balance.png     spam vs ham counts
    message_length.png    message word count by class
    top_words.png         words most typical of spam vs ham
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from train_baseline import DATA_PATH, RESULTS_DIR, load_data

EDA_DIR = RESULTS_DIR / "eda"
COLORS = {"ham": "#4C72B0", "spam": "#DD5555"}


def summary(raw: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = {
        "rows_in_csv": len(raw),
        "rows_after_cleaning": len(df),
        "duplicates_removed": len(raw.dropna(subset=["Spam/Ham"])) - len(df),
        "spam_share": round(df["label"].mean(), 3),
        "avg_words_spam": round(df.loc[df.label == 1, "Message Word Count"].mean(), 1),
        "avg_words_ham": round(df.loc[df.label == 0, "Message Word Count"].mean(), 1),
    }
    return pd.DataFrame(rows.items(), columns=["metric", "value"])


def plot_class_balance(df: pd.DataFrame):
    counts = df["label"].map({0: "ham", 1: "spam"}).value_counts().reindex(["ham", "spam"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(counts.index, counts.values, color=[COLORS["ham"], COLORS["spam"]])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_ylabel("Emails")
    ax.set_title("Class balance")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "class_balance.png", dpi=120)
    plt.close(fig)


def plot_message_length(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.logspace(0, 4, 40)
    for label, name in [(0, "ham"), (1, "spam")]:
        words = df.loc[df.label == label, "Message Word Count"].clip(lower=1)
        ax.hist(words, bins=bins, alpha=0.6, label=name, color=COLORS[name])
    ax.set_xscale("log")
    ax.set_xlabel("Words in message (log scale)")
    ax.set_ylabel("Emails")
    ax.set_title("Message length by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EDA_DIR / "message_length.png", dpi=120)
    plt.close(fig)


def plot_top_words(df: pd.DataFrame, n: int = 15):
    """Words with the biggest spam-vs-ham frequency ratio (smoothed log odds)."""
    vec = CountVectorizer(stop_words="english", min_df=20, token_pattern=r"(?u)\b[a-z]{3,}\b")
    X = vec.fit_transform(df["text"].str.lower())
    words = vec.get_feature_names_out()
    spam = np.asarray(X[df.label.values == 1].sum(axis=0)).ravel() + 1
    ham = np.asarray(X[df.label.values == 0].sum(axis=0)).ravel() + 1
    log_odds = np.log(spam / spam.sum()) - np.log(ham / ham.sum())
    order = np.argsort(log_odds)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, idx, name in [(axes[0], order[::-1][:n], "spam"), (axes[1], order[:n], "ham")]:
        ax.barh(words[idx][::-1], np.abs(log_odds[idx])[::-1], color=COLORS[name])
        ax.set_title(f"Most typical of {name}")
        ax.set_xlabel("Log odds ratio")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "top_words.png", dpi=120)
    plt.close(fig)


def main():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH)
    df = load_data()

    table = summary(raw, df)
    table.to_csv(EDA_DIR / "summary.csv", index=False)
    print(table.to_string(index=False))

    plot_class_balance(df)
    plot_message_length(df)
    plot_top_words(df)
    print(f"\nSaved EDA figures to {EDA_DIR}")


if __name__ == "__main__":
    main()
