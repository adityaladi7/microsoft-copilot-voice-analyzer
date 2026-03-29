"""
Microsoft Copilot - NLP Preprocessing
=======================================
Cleans and prepares master_reviews.csv for sentiment + topic modeling.

Steps:
1. Remove URLs, emojis, special characters
2. Lowercase
3. Remove stopwords
4. Lemmatize
5. Add metadata columns (word count, text length)
6. Save as master_clean.csv

Author: Aditya Gaur
Project: Microsoft Copilot Voice Analyzer
"""

import pandas as pd
import re
import os
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ─────────────────────────────────────────────
# DOWNLOAD NLTK RESOURCES
# ─────────────────────────────────────────────

print("📦 Downloading NLTK resources...")
nltk.download("stopwords",    quiet=True)
nltk.download("punkt",        quiet=True)
nltk.download("punkt_tab",    quiet=True)
nltk.download("wordnet",      quiet=True)
nltk.download("omw-1.4",      quiet=True)
print("✅ NLTK resources ready\n")

# ─────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────

lemmatizer  = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))

# Add custom stopwords irrelevant to our analysis
custom_stops = {
    "microsoft", "copilot", "use", "using", "used",
    "get", "got", "one", "would", "could", "also",
    "like", "just", "really", "even", "still", "want",
    "make", "way", "thing", "things", "know", "think",
    "said", "say", "go", "going", "see", "look",
}
stop_words.update(custom_stops)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# CLEANING FUNCTIONS
# ─────────────────────────────────────────────

def remove_urls(text):
    """Remove http/https URLs and www links."""
    return re.sub(r"http\S+|www\.\S+", "", text)

def remove_emojis(text):
    """Remove emoji characters."""
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002700-\U000027BF"  # dingbats
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub("", text)

def remove_special_chars(text):
    """Keep only letters, numbers, and spaces."""
    return re.sub(r"[^a-zA-Z0-9\s]", " ", text)

def remove_extra_spaces(text):
    """Remove extra whitespace."""
    return re.sub(r"\s+", " ", text).strip()

def clean_text(text):
    """
    Full cleaning pipeline:
    URL → emoji → special chars → lowercase → spaces
    """
    if not isinstance(text, str):
        return ""
    text = remove_urls(text)
    text = remove_emojis(text)
    text = remove_special_chars(text)
    text = text.lower()
    text = remove_extra_spaces(text)
    return text

def lemmatize_text(text):
    """
    Tokenize → remove stopwords → lemmatize → rejoin.
    Returns cleaned string.
    """
    if not text:
        return ""
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]           # letters only
    tokens = [t for t in tokens if t not in stop_words]   # remove stopwords
    tokens = [t for t in tokens if len(t) > 2]            # remove very short words
    tokens = [lemmatizer.lemmatize(t) for t in tokens]    # lemmatize
    return " ".join(tokens)


# ─────────────────────────────────────────────
# MAIN PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

def preprocess(input_path="data/master_reviews.csv",
               output_path="data/master_clean.csv"):
    """
    Full preprocessing pipeline.
    Reads master_reviews.csv → cleans → saves master_clean.csv
    """

    # ── Load ──────────────────────────────────
    print(f"📂 Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"✅ Loaded {len(df)} rows\n")

    # ── Drop nulls ────────────────────────────
    df.dropna(subset=["text"], inplace=True)
    df = df[df["text"].str.strip().str.len() > 0]
    print(f"📊 After null removal: {len(df)} rows")

    # ── Clean text ────────────────────────────
    print("\n🧹 Cleaning text...")
    df["text_clean"] = df["text"].apply(clean_text)

    # ── Lemmatize ─────────────────────────────
    print("🔤 Lemmatizing text (this may take 1-2 mins)...")
    df["text_lemma"] = df["text_clean"].apply(lemmatize_text)

    # ── Remove empty rows after cleaning ──────
    df = df[df["text_lemma"].str.strip().str.len() > 10]
    df.reset_index(drop=True, inplace=True)

    # ── Add metadata columns ──────────────────
    print("📐 Adding metadata columns...")
    df["word_count"]   = df["text_clean"].apply(lambda x: len(x.split()))
    df["char_count"]   = df["text_clean"].apply(len)
    df["unique_words"] = df["text_clean"].apply(lambda x: len(set(x.split())))

    # ── Save ──────────────────────────────────
    df.to_csv(output_path, index=False)
    print(f"\n✅ Preprocessing complete!")
    print(f"💾 Saved → {output_path}")
    print(f"📊 Final row count: {len(df)}")

    # ── Quick stats ───────────────────────────
    print("\n📈 Dataset Statistics:")
    print(f"  Avg word count  : {df['word_count'].mean():.1f} words")
    print(f"  Avg char count  : {df['char_count'].mean():.1f} chars")
    print(f"  Max word count  : {df['word_count'].max()} words")
    print(f"  Min word count  : {df['word_count'].min()} words")

    return df


# ─────────────────────────────────────────────
# PREVIEW FUNCTION
# ─────────────────────────────────────────────

def preview_cleaning(df, n=5):
    """
    Shows before vs after cleaning for n random rows.
    Useful to verify cleaning is working correctly.
    """
    print("\n🔍 Before vs After Cleaning (sample):\n")
    sample = df.sample(n=n, random_state=42)

    for i, row in sample.iterrows():
        print(f"--- Row {i} ---")
        print(f"ORIGINAL : {str(row['text'])[:150]}")
        print(f"CLEANED  : {str(row['text_clean'])[:150]}")
        print(f"LEMMA    : {str(row['text_lemma'])[:150]}")
        print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Microsoft Copilot — NLP Preprocessing")
    print("=" * 55)

    df_clean = preprocess(
        input_path="data/master_reviews.csv",
        output_path="data/master_clean.csv"
    )

    # Show before/after sample
    preview_cleaning(df_clean, n=3)

    print("\n➡️  Next Step: Sentiment Analysis on master_clean.csv")
