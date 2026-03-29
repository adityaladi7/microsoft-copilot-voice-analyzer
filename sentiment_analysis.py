"""
Microsoft Copilot - Sentiment Analysis
========================================
Labels each review as Positive / Neutral / Negative
Uses VADER (primary) + TextBlob (secondary) for confidence

Author: Aditya Gaur
Project: Microsoft Copilot Voice Analyzer
"""

import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # for Colab compatibility

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import nltk

# ─────────────────────────────────────────────
# DOWNLOAD RESOURCES
# ─────────────────────────────────────────────

print("📦 Downloading resources...")
nltk.download("vader_lexicon", quiet=True)
print("✅ Ready\n")

OUTPUT_DIR = "data"
PLOTS_DIR  = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)


# ─────────────────────────────────────────────
# VADER SENTIMENT
# ─────────────────────────────────────────────

def get_vader_sentiment(text):
    """
    Uses VADER to score text.
    Returns: compound score (-1 to +1) and label
    VADER is optimized for social media / informal text — perfect for Reddit
    """
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(str(text))
    compound = scores["compound"]

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return compound, label


# ─────────────────────────────────────────────
# TEXTBLOB SENTIMENT
# ─────────────────────────────────────────────

def get_textblob_sentiment(text):
    """
    Uses TextBlob to score text.
    Returns: polarity (-1 to +1) and subjectivity (0 to 1)
    Good as a second opinion alongside VADER
    """
    analysis = TextBlob(str(text))
    polarity = analysis.sentiment.polarity
    subjectivity = analysis.sentiment.subjectivity

    if polarity > 0.05:
        label = "positive"
    elif polarity < -0.05:
        label = "negative"
    else:
        label = "neutral"

    return polarity, subjectivity, label


# ─────────────────────────────────────────────
# COMBINED SENTIMENT LABEL
# ─────────────────────────────────────────────

def combined_sentiment(vader_label, textblob_label):
    """
    Combines VADER + TextBlob labels.
    If both agree → use that label (high confidence)
    If they disagree → use VADER (more reliable for Reddit)
    """
    if vader_label == textblob_label:
        return vader_label, "high"
    else:
        return vader_label, "low"  # VADER wins on disagreement


# ─────────────────────────────────────────────
# MAIN SENTIMENT PIPELINE
# ─────────────────────────────────────────────

def run_sentiment_analysis(
    input_path="data/master_clean.csv",
    output_path="data/master_sentiment.csv"
):
    """
    Full sentiment analysis pipeline.
    Reads master_clean.csv → scores → saves master_sentiment.csv
    """

    # ── Load ──────────────────────────────────
    print(f"📂 Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"✅ Loaded {len(df)} rows\n")

    # ── VADER ─────────────────────────────────
    print("🔍 Running VADER sentiment...")
    vader_results = df["text_clean"].apply(get_vader_sentiment)
    df["vader_score"] = vader_results.apply(lambda x: x[0])
    df["vader_label"] = vader_results.apply(lambda x: x[1])

    # ── TextBlob ──────────────────────────────
    print("🔍 Running TextBlob sentiment...")
    tb_results = df["text_clean"].apply(get_textblob_sentiment)
    df["textblob_score"]        = tb_results.apply(lambda x: x[0])
    df["textblob_subjectivity"] = tb_results.apply(lambda x: x[1])
    df["textblob_label"]        = tb_results.apply(lambda x: x[2])

    # ── Combined ──────────────────────────────
    print("🔗 Combining scores...")
    combined = df.apply(
        lambda row: combined_sentiment(row["vader_label"], row["textblob_label"]),
        axis=1
    )
    df["sentiment"]            = combined.apply(lambda x: x[0])
    df["sentiment_confidence"] = combined.apply(lambda x: x[1])

    # ── Sentiment Score (normalized 0-100) ────
    # Makes it easier to visualize and explain to stakeholders
    df["sentiment_score"] = ((df["vader_score"] + 1) / 2 * 100).round(1)

    # ── Save ──────────────────────────────────
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved → {output_path}")

    return df


# ─────────────────────────────────────────────
# ANALYSIS & VISUALIZATION
# ─────────────────────────────────────────────

def analyze_sentiment(df):
    """
    Prints key insights + generates visualizations.
    """

    print("\n" + "="*55)
    print("  SENTIMENT ANALYSIS RESULTS")
    print("="*55)

    # ── Overall breakdown ─────────────────────
    counts = df["sentiment"].value_counts()
    total  = len(df)

    print("\n📊 Overall Sentiment Breakdown:")
    for label, count in counts.items():
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {label.upper():10} {bar} {count} ({pct:.1f}%)")

    # ── Confidence breakdown ──────────────────
    print("\n🎯 Confidence Breakdown:")
    conf = df["sentiment_confidence"].value_counts()
    for label, count in conf.items():
        print(f"  {label.upper():10} {count} ({count/total*100:.1f}%)")

    # ── Average scores ────────────────────────
    print(f"\n📈 Average Sentiment Score : {df['sentiment_score'].mean():.1f}/100")
    print(f"   (0=very negative, 50=neutral, 100=very positive)")

    # ── Most negative posts ───────────────────
    print("\n🔴 Top 5 Most Negative Posts:")
    top_neg = df.nsmallest(5, "vader_score")[["text", "vader_score"]]
    for _, row in top_neg.iterrows():
        print(f"  Score {row['vader_score']:.2f} | {str(row['text'])[:100]}...")

    # ── Most positive posts ───────────────────
    print("\n🟢 Top 5 Most Positive Posts:")
    top_pos = df.nlargest(5, "vader_score")[["text", "vader_score"]]
    for _, row in top_pos.iterrows():
        print(f"  Score {row['vader_score']:.2f} | {str(row['text'])[:100]}...")

    return counts


def plot_sentiment(df):
    """
    Generates and saves sentiment visualizations.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Microsoft Copilot — Sentiment Analysis", fontsize=14, fontweight="bold")

    colors = {
        "positive": "#2ecc71",
        "neutral":  "#f39c12",
        "negative": "#e74c3c"
    }

    # ── Plot 1: Pie chart ─────────────────────
    counts = df["sentiment"].value_counts()
    pie_colors = [colors.get(l, "#95a5a6") for l in counts.index]
    axes[0].pie(
        counts.values,
        labels=counts.index,
        colors=pie_colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 11}
    )
    axes[0].set_title("Sentiment Distribution", fontweight="bold")

    # ── Plot 2: Bar chart ─────────────────────
    bar_colors = [colors.get(l, "#95a5a6") for l in counts.index]
    axes[1].bar(counts.index, counts.values, color=bar_colors, edgecolor="white", linewidth=1.5)
    axes[1].set_title("Sentiment Count", fontweight="bold")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Number of Posts")
    for i, (label, val) in enumerate(zip(counts.index, counts.values)):
        axes[1].text(i, val + 5, str(val), ha="center", fontsize=10, fontweight="bold")

    # ── Plot 3: Score distribution ────────────
    neg_scores = df[df["sentiment"] == "negative"]["vader_score"]
    pos_scores = df[df["sentiment"] == "positive"]["vader_score"]
    neu_scores = df[df["sentiment"] == "neutral"]["vader_score"]

    axes[2].hist(neg_scores, bins=30, alpha=0.7, color="#e74c3c", label="Negative")
    axes[2].hist(neu_scores, bins=30, alpha=0.7, color="#f39c12", label="Neutral")
    axes[2].hist(pos_scores, bins=30, alpha=0.7, color="#2ecc71", label="Positive")
    axes[2].set_title("Score Distribution", fontweight="bold")
    axes[2].set_xlabel("VADER Score (-1 to +1)")
    axes[2].set_ylabel("Frequency")
    axes[2].legend()
    axes[2].axvline(x=0, color="black", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = f"{PLOTS_DIR}/sentiment_analysis.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n💾 Plot saved → {plot_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Microsoft Copilot — Sentiment Analysis")
    print("=" * 55)

    # Run sentiment analysis
    df_sentiment = run_sentiment_analysis(
        input_path="data/master_clean.csv",
        output_path="data/master_sentiment.csv"
    )

    # Print insights
    analyze_sentiment(df_sentiment)

    # Generate plots
    plot_sentiment(df_sentiment)

    print("\n✅ Sentiment analysis complete!")
    print("➡️  Next Step: Topic Modeling on master_sentiment.csv")
