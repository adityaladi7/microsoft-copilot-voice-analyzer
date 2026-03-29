"""
Microsoft Copilot - Topic Modeling
=====================================
Discovers what themes people complain about using LDA
Focuses on NEGATIVE posts for maximum insight

Author: Aditya Gaur
Project: Microsoft Copilot Voice Analyzer
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "data"
PLOTS_DIR  = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)


# ─────────────────────────────────────────────
# TOPIC LABELS (we assign these after seeing results)
# ─────────────────────────────────────────────

# These will be auto-assigned based on top words
# You can rename them after running
TOPIC_LABELS = {
    0: "Performance & Speed",
    1: "Privacy & Data Concerns",
    2: "Unwanted Installation",
    3: "Wrong / Inaccurate Answers",
    4: "UI & Feature Issues",
}


# ─────────────────────────────────────────────
# LDA TOPIC MODELING
# ─────────────────────────────────────────────

def run_lda(texts, n_topics=5, n_top_words=10):
    """
    Runs LDA topic modeling on a list of texts.
    Returns: lda model, vectorizer, document-topic matrix
    """

    # Vectorize text
    vectorizer = CountVectorizer(
        max_df=0.90,       # ignore words in >90% of docs (too common)
        min_df=5,          # ignore words in <5 docs (too rare)
        max_features=1000, # keep top 1000 words
        ngram_range=(1, 2) # unigrams + bigrams
    )

    dtm = vectorizer.fit_transform(texts)
    print(f"  Vocabulary size: {len(vectorizer.get_feature_names_out())} terms")
    print(f"  Document-term matrix: {dtm.shape}")

    # Fit LDA
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20,
        learning_method="online"
    )
    lda.fit(dtm)

    return lda, vectorizer, dtm


def get_top_words(lda, vectorizer, n_top_words=10):
    """
    Extracts top words for each topic.
    """
    feature_names = vectorizer.get_feature_names_out()
    topics = {}

    for topic_idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[:-n_top_words - 1:-1]
        top_words   = [feature_names[i] for i in top_indices]
        topics[topic_idx] = top_words

    return topics


def assign_topics(lda, vectorizer, dtm):
    """
    Assigns dominant topic to each document.
    Returns array of topic indices.
    """
    doc_topic_matrix = lda.transform(dtm)
    dominant_topics  = doc_topic_matrix.argmax(axis=1)
    topic_probs      = doc_topic_matrix.max(axis=1)
    return dominant_topics, topic_probs, doc_topic_matrix


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_topic_modeling(
    input_path="data/master_sentiment.csv",
    output_path="data/master_topics.csv",
    n_topics=5
):
    """
    Full topic modeling pipeline.
    Runs LDA on negative posts → assigns topics → saves results.
    """

    # ── Load ──────────────────────────────────
    print(f"📂 Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"✅ Loaded {len(df)} rows\n")

    # ── Filter negative posts ─────────────────
    df_neg = df[df["sentiment"] == "negative"].copy()
    df_neg.reset_index(drop=True, inplace=True)
    print(f"🔴 Negative posts selected: {len(df_neg)}")

    # ── Prepare texts ─────────────────────────
    texts = df_neg["text_lemma"].fillna("").tolist()
    texts = [t for t in texts if len(t.split()) >= 5]
    print(f"📝 Valid texts for modeling: {len(texts)}\n")

    # ── Run LDA ───────────────────────────────
    print(f"🔍 Running LDA with {n_topics} topics...")
    lda, vectorizer, dtm = run_lda(texts, n_topics=n_topics)

    # ── Get top words ─────────────────────────
    topics = get_top_words(lda, vectorizer, n_top_words=12)

    print("\n📋 Discovered Topics:")
    print("=" * 55)
    for topic_idx, words in topics.items():
        label = TOPIC_LABELS.get(topic_idx, f"Topic {topic_idx}")
        print(f"\n  Topic {topic_idx} — {label}")
        print(f"  Keywords: {', '.join(words)}")

    # ── Assign topics ─────────────────────────
    dominant_topics, topic_probs, doc_topic_matrix = assign_topics(lda, vectorizer, dtm)

    df_neg = df_neg.iloc[:len(dominant_topics)].copy()
    df_neg["topic_id"]    = dominant_topics
    df_neg["topic_prob"]  = topic_probs.round(3)
    df_neg["topic_label"] = df_neg["topic_id"].map(
        lambda x: TOPIC_LABELS.get(x, f"Topic {x}")
    )

    # ── Also run on ALL posts for full picture ─
    print("\n🔍 Running LDA on ALL posts for full picture...")
    texts_all = df["text_lemma"].fillna("").tolist()
    texts_all = [t for t in texts_all if len(t.split()) >= 5]
    lda_all, vec_all, dtm_all = run_lda(texts_all, n_topics=n_topics)
    dom_all, prob_all, _ = assign_topics(lda_all, vec_all, dtm_all)

    df_trimmed = df.iloc[:len(dom_all)].copy()
    df_trimmed["topic_id"]    = dom_all
    df_trimmed["topic_prob"]  = prob_all.round(3)
    df_trimmed["topic_label"] = df_trimmed["topic_id"].map(
        lambda x: TOPIC_LABELS.get(x, f"Topic {x}")
    )

    # ── Save ──────────────────────────────────
    df_trimmed.to_csv(output_path, index=False)
    print(f"\n💾 Saved → {output_path}")

    return df_neg, df_trimmed, topics, lda, vectorizer


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────

def plot_topics(df_neg, topics):
    """
    Generates topic distribution + word importance charts.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Microsoft Copilot — What Are People Complaining About?",
        fontsize=15, fontweight="bold"
    )

    colors = ["#e74c3c","#e67e22","#9b59b6","#2980b9","#16a085"]

    # ── Plot 1: Topic distribution (top left) ─
    topic_counts = df_neg["topic_label"].value_counts()
    axes[0, 0].barh(
        topic_counts.index,
        topic_counts.values,
        color=colors[:len(topic_counts)]
    )
    axes[0, 0].set_title("Complaint Topics — Frequency", fontweight="bold")
    axes[0, 0].set_xlabel("Number of Posts")
    for i, val in enumerate(topic_counts.values):
        axes[0, 0].text(val + 1, i, str(val), va="center", fontsize=9)

    # ── Plots 2-6: Top words per topic ────────
    plot_positions = [(0,1),(0,2),(1,0),(1,1),(1,2)]
    for idx, (row, col) in enumerate(plot_positions):
        if idx >= len(topics):
            axes[row, col].axis("off")
            continue

        words  = topics[idx][:8]
        scores = list(range(len(words), 0, -1))
        label  = TOPIC_LABELS.get(idx, f"Topic {idx}")

        axes[row, col].barh(words, scores, color=colors[idx % len(colors)], alpha=0.8)
        axes[row, col].set_title(f"Topic {idx}: {label}", fontweight="bold", fontsize=10)
        axes[row, col].set_xlabel("Importance")
        axes[row, col].invert_yaxis()

    plt.tight_layout()
    path = f"{PLOTS_DIR}/topic_modeling.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"💾 Plot saved → {path}")


def plot_wordclouds(df_neg, topics):
    """
    Generates a wordcloud for each topic.
    """
    n = len(topics)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    fig.suptitle(
        "Microsoft Copilot — Topic Word Clouds",
        fontsize=14, fontweight="bold"
    )

    colors_wc = ["Reds","Oranges","Purples","Blues","Greens"]

    for idx in range(n):
        words = topics[idx]
        text  = " ".join(words * 10)  # repeat for weight

        wc = WordCloud(
            width=400, height=300,
            background_color="white",
            colormap=colors_wc[idx % len(colors_wc)],
            max_words=50
        ).generate(text)

        label = TOPIC_LABELS.get(idx, f"Topic {idx}")
        axes[idx].imshow(wc, interpolation="bilinear")
        axes[idx].axis("off")
        axes[idx].set_title(f"Topic {idx}\n{label}", fontweight="bold", fontsize=9)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/wordclouds.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"💾 Wordclouds saved → {path}")


def print_topic_insights(df_neg, topics):
    """
    Prints actionable insights per topic — the KEY finding for Microsoft.
    """
    print("\n" + "="*55)
    print("  KEY INSIGHTS FOR MICROSOFT")
    print("="*55)

    topic_counts = df_neg["topic_label"].value_counts()
    total = len(df_neg)

    print(f"\n📊 Total negative posts analyzed: {total}")
    print(f"\n🔍 Top Pain Points (ranked by volume):\n")

    for i, (label, count) in enumerate(topic_counts.items(), 1):
        pct = count / total * 100
        print(f"  #{i} {label}")
        print(f"     {count} complaints ({pct:.1f}% of negative feedback)")

        # Sample post for this topic
        sample = df_neg[df_neg["topic_label"] == label]["text"].iloc[0]
        print(f"     Example: \"{str(sample)[:120]}...\"")
        print()

    print("💡 Recommendation to Microsoft:")
    top_issue = topic_counts.index[0]
    print(f"   → Focus on '{top_issue}' first — highest complaint volume")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Microsoft Copilot — Topic Modeling")
    print("=" * 55)

    df_neg, df_all, topics, lda, vectorizer = run_topic_modeling(
        input_path="data/master_sentiment.csv",
        output_path="data/master_topics.csv",
        n_topics=5
    )

    print_topic_insights(df_neg, topics)

    print("\n📊 Generating plots...")
    plot_topics(df_neg, topics)

    print("\n☁️  Generating wordclouds...")
    plot_wordclouds(df_neg, topics)

    print("\n✅ Topic modeling complete!")
    print("➡️  Next Step: Build the Streamlit Dashboard!")
