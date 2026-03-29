"""
Microsoft Copilot - Expanded Data Collector v3
===============================================
More subreddits + more keywords = bigger dataset
Target: 500+ rows

Author: Aditya Gaur
Project: Microsoft Copilot Voice Analyzer
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# SOURCE 1: REDDIT via PullPush.io (EXPANDED)
# ─────────────────────────────────────────────

def fetch_reddit_pullpush(subreddit, keyword, max_posts=100):
    """
    Fetches posts from pullpush.io Reddit mirror.
    """
    posts = []
    url = "https://api.pullpush.io/reddit/search/submission/"

    params = {
        "subreddit": subreddit,
        "q":         keyword,
        "size":      100,
        "sort":      "desc",
        "sort_type": "score",
    }

    try:
        response = requests.get(url, headers=HEADERS, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()

        for post in data.get("data", []):
            text  = post.get("selftext", "").strip()
            title = post.get("title", "").strip()

            if text in ["[deleted]", "[removed]", ""]:
                text = ""

            combined_text = f"{title}. {text}".strip()

            if len(combined_text) > 30:
                posts.append({
                    "source":    "reddit",
                    "subreddit": subreddit,
                    "title":     title,
                    "text":      combined_text,
                    "score":     post.get("score", 0),
                    "date":      datetime.utcfromtimestamp(
                                     post.get("created_utc", 0)
                                 ).strftime("%Y-%m-%d"),
                    "url":       f"https://reddit.com{post.get('permalink', '')}"
                })

    except Exception as e:
        print(f"  ⚠️  Failed r/{subreddit} '{keyword}': {e}")

    return posts


def collect_reddit_expanded():
    """
    Expanded Reddit collection — more subreddits + more keywords.
    Target: 500+ posts
    """

    # ── Subreddits ──────────────────────────────
    subreddits = [
        "Copilot",
        "MicrosoftCopilot",
        "windows11",
        "windows10",
        "Microsoft365",
        "Office365",
        "artificialIntelligence",
        "ChatGPT",            # comparison complaints
        "productivity",
        "sysadmin",
        "techsupport",
        "technology",
        "ArtificialIntelligence",
        "MachineLearning",
        "bing",
    ]

    # ── Keywords ────────────────────────────────
    keywords = [
        "copilot problem",
        "copilot issue",
        "copilot broken",
        "copilot bad",
        "copilot slow",
        "copilot wrong",
        "copilot useless",
        "copilot annoying",
        "copilot hate",
        "copilot feedback",
        "copilot review",
        "copilot complaint",
        "microsoft copilot",
        "copilot not working",
        "copilot disappointed",
        "copilot frustrating",
        "copilot experience",
        "copilot worse",
        "copilot helpful",       # positive too — for balance
        "copilot love",
    ]

    all_posts = []
    total_calls = 0

    print("🔴 Starting expanded Reddit collection...")
    print(f"   {len(subreddits)} subreddits × {len(keywords)} keywords\n")

    for subreddit in subreddits:
        for keyword in keywords:
            posts = fetch_reddit_pullpush(subreddit, keyword)
            if posts:
                all_posts.extend(posts)
                print(f"  ✅ r/{subreddit} + '{keyword}' → {len(posts)} posts")
            total_calls += 1
            time.sleep(0.8)  # polite delay

    print(f"\n📦 Raw total before dedup: {len(all_posts)}")

    if not all_posts:
        print("⚠️  No data collected.")
        df = pd.DataFrame(columns=["source","subreddit","title","text","score","date","url"])
    else:
        df = pd.DataFrame(all_posts)
        df.drop_duplicates(subset=["url"], inplace=True)
        df = df[df["text"].str.len() > 30]
        df.reset_index(drop=True, inplace=True)

    print(f"✅ After dedup: {len(df)} unique posts")
    df.to_csv(f"{OUTPUT_DIR}/reddit_reviews.csv", index=False)
    print(f"💾 Saved → {OUTPUT_DIR}/reddit_reviews.csv")

    return df


# ─────────────────────────────────────────────
# SOURCE 2: G2 REVIEWS (EXPANDED)
# ─────────────────────────────────────────────

def fetch_g2_reviews(max_pages=15):
    """
    Scrapes Microsoft Copilot reviews from G2.
    Increased to 15 pages for more data.
    """
    reviews = []
    print(f"\n🟡 Fetching G2 reviews (up to {max_pages} pages)...")

    # Try multiple Copilot-related G2 pages
    products = [
        "microsoft-copilot",
        "microsoft-365-copilot",
        "microsoft-copilot-for-microsoft-365",
    ]

    for product in products:
        base_url = f"https://www.g2.com/products/{product}/reviews"

        for page in range(1, max_pages + 1):
            url = f"{base_url}?page={page}"

            try:
                response = requests.get(url, headers=HEADERS, timeout=15)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "html.parser")

                review_cards = (
                    soup.find_all("div", attrs={"itemprop": "review"}) or
                    soup.find_all("div", class_="paper paper--white paper--box mb-2 position-relative border-bottom")
                )

                if not review_cards:
                    break  # no more pages for this product

                for card in review_cards:
                    rating_tag = card.find("meta", attrs={"itemprop": "ratingValue"})
                    rating = rating_tag["content"] if rating_tag else "N/A"

                    title_tag = card.find("a", class_="link--header-color")
                    title = title_tag.get_text(strip=True) if title_tag else ""

                    body_tag = (
                        card.find("div", attrs={"itemprop": "reviewBody"}) or
                        card.find("p", class_="formatted-text")
                    )
                    body = body_tag.get_text(strip=True) if body_tag else ""

                    date_tag = card.find("meta", attrs={"itemprop": "datePublished"})
                    date = date_tag["content"] if date_tag else ""

                    if len(body) > 30:
                        reviews.append({
                            "source":  "g2",
                            "title":   title,
                            "text":    body,
                            "rating":  rating,
                            "date":    date,
                            "url":     url
                        })

                print(f"  ✅ {product} page {page}: {len(review_cards)} reviews")
                time.sleep(2)

            except Exception as e:
                print(f"  ⚠️  {product} page {page}: {e}")
                break

    if not reviews:
        print("\n⚠️  G2 blocked. Skipping G2 — Reddit data should be enough.")
        df = pd.DataFrame(columns=["source","title","text","rating","date","url"])
    else:
        df = pd.DataFrame(reviews)
        df.drop_duplicates(subset=["text"], inplace=True)
        print(f"\n✅ Total G2 reviews: {len(df)}")
        df.to_csv(f"{OUTPUT_DIR}/g2_reviews.csv", index=False)
        print(f"💾 Saved → {OUTPUT_DIR}/g2_reviews.csv")

    return df


# ─────────────────────────────────────────────
# COMBINE ALL SOURCES
# ─────────────────────────────────────────────

def combine_all_sources():
    """
    Combines all sources into one master dataset.
    """
    dfs = []

    for filename, source_name in [("reddit_reviews.csv", "Reddit"), ("g2_reviews.csv", "G2")]:
        path = f"{OUTPUT_DIR}/{filename}"
        if os.path.exists(path):
            df = pd.read_csv(path)
            if not df.empty and "text" in df.columns:
                df = df[["source","title","text","date","url"]]
                dfs.append(df)
                print(f"✅ {source_name}: {len(df)} rows")

    if not dfs:
        print("⚠️  No data to combine.")
        return None

    df_combined = pd.concat(dfs, ignore_index=True)
    df_combined.dropna(subset=["text"], inplace=True)
    df_combined = df_combined[df_combined["text"].str.len() > 30]
    df_combined.drop_duplicates(subset=["text"], inplace=True)
    df_combined.reset_index(drop=True, inplace=True)

    df_combined.to_csv(f"{OUTPUT_DIR}/master_reviews.csv", index=False)

    print(f"\n🎯 Master dataset: {len(df_combined)} total rows")
    print(f"💾 Saved → {OUTPUT_DIR}/master_reviews.csv")
    print("\n📊 Breakdown:")
    print(df_combined["source"].value_counts().to_string())

    return df_combined


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Microsoft Copilot — Expanded Data Collector v3")
    print("=" * 55)

    print("\n🔴 STEP 1: Reddit (Expanded)")
    collect_reddit_expanded()

    print("\n🟡 STEP 2: G2 Reviews (Expanded)")
    fetch_g2_reviews(max_pages=15)

    print("\n🔵 STEP 3: Combining All Sources")
    df_final = combine_all_sources()

    if df_final is not None:
        print(f"\n🎉 Final dataset size: {len(df_final)} rows")
        print(df_final.head())
        print("\n➡️  Next: NLP Preprocessing")
