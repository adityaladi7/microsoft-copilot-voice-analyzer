# 🤖 Microsoft Copilot — Voice of Customer Analyzer

> **NLP-powered analysis of 1,640+ Reddit posts to identify Microsoft Copilot's biggest user pain points**
> Built to demonstrate real-world NLP skills and deliver actionable insights to Microsoft's product team.

![Dashboard Preview](plots/sentiment_analysis.png)

---

## 🎯 Project Goal

Microsoft Copilot is one of the most ambitious AI products of our time — but what do real users actually think?

This project scrapes, cleans, and analyzes **1,640+ Reddit posts** across 15 subreddits to answer:
- What percentage of users are unhappy with Copilot?
- What are the **top 5 pain points** ranked by complaint volume?
- Which issues should Microsoft's product team fix **first**?

---

## 🔍 Key Findings

| Metric | Result |
|---|---|
| 📊 Total posts analyzed | **1,640** |
| 🟢 Positive sentiment | **63.9%** |
| 🔴 Negative sentiment | **22.8%** |
| 🟡 Neutral sentiment | **13.3%** |
| 📉 Avg VADER score | **+0.22** |

### 🔥 Top 5 Pain Points (Negative Posts Only)

| Rank | Pain Point | Complaints | % of Negative |
|---|---|---|---|
| #1 | 🔴 Unwanted Installation | 110 | 29.6% |
| #2 | 🟠 Performance & Speed | 80 | 21.6% |
| #3 | 🟣 Wrong / Inaccurate Answers | 63 | 17.0% |
| #4 | 🔵 UI & Feature Issues | 57 | 15.4% |
| #5 | 🟢 Privacy & Data Concerns | 40 | 10.8% |

> **💡 Key Insight:** Fixing the top 2 issues alone would address ~51% of all negative feedback

---

## 🛠️ Tech Stack

```
Data Collection   →  Python · Requests · BeautifulSoup · PullPush.io API
NLP Pipeline      →  NLTK · spaCy · VADER · TextBlob
Topic Modeling    →  Scikit-learn · LDA (Latent Dirichlet Allocation)
Visualization     →  Matplotlib · WordCloud · Streamlit
Deployment        →  Streamlit · ngrok
```

---

## 📁 Project Structure

```
📁 microsoft-copilot-voice-analyzer/
│
├── 📁 data/
│   ├── reddit_reviews.csv       # Raw Reddit posts
│   ├── master_reviews.csv       # Combined dataset
│   ├── master_clean.csv         # After NLP preprocessing
│   ├── master_sentiment.csv     # With VADER + TextBlob scores
│   └── master_topics.csv        # With LDA topic assignments
│
├── 📁 plots/
│   ├── sentiment_analysis.png   # Sentiment charts
│   ├── topic_modeling.png       # Topic frequency charts
│   └── wordclouds.png           # Word clouds per topic
│
├── data_collection_v3.py        # Reddit scraper (15 subreddits × 20 keywords)
├── nlp_preprocessing.py         # Text cleaning + lemmatization
├── sentiment_analysis.py        # VADER + TextBlob scoring
├── topic_modeling.py            # LDA topic discovery
├── dashboard.py                 # Streamlit dashboard
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/adityaladi7/microsoft-copilot-voice-analyzer
cd microsoft-copilot-voice-analyzer
```

### 2. Install dependencies
```bash
pip install requests pandas beautifulsoup4 nltk textblob scikit-learn wordcloud matplotlib streamlit
```

### 3. Collect data
```bash
python data_collection_v3.py
```

### 4. Run NLP pipeline
```bash
python nlp_preprocessing.py
python sentiment_analysis.py
python topic_modeling.py
```

### 5. Launch dashboard
```bash
streamlit run dashboard.py
```

---

## 📊 Pipeline Overview

```
Reddit Posts (15 subreddits)
        ↓
Data Collection (PullPush.io API)
        ↓
NLP Preprocessing (clean + lemmatize)
        ↓
Sentiment Analysis (VADER + TextBlob)
        ↓
Topic Modeling (LDA — 5 topics)
        ↓
Live Dashboard (Streamlit)
```

---

## 💡 Business Recommendations for Microsoft

Based on analysis of 371 negative posts:

1. **Fix unwanted auto-installation** — highest complaint volume (110 posts). Users feel Copilot is being forced on them, damaging brand trust.

2. **Improve response speed** — 80 complaints about slow performance. Speed directly impacts daily productivity use cases.

3. **Reduce hallucinations** — 63 complaints about wrong/inaccurate answers. This is a core trust issue for enterprise adoption.

4. **Revamp UI/UX** — 57 complaints about confusing interface. Better onboarding could convert neutral users to positive.

5. **Address privacy concerns** — 40 complaints. Enterprise customers won't adopt Copilot without clear data policies.

---

## 👤 Author

**Aditya Gaur** — Data Analyst / NLP Engineer

- 🔗 GitHub: [github.com/adityaladi7](https://github.com/adityaladi7)
- 💼 Skills: Python · SQL · NLP · Machine Learning · Tableau · Power BI
- 🏆 Certifications: Azure PL-300 · AWS · Google BI · Tableau Certified

---

## ⭐ If you found this useful

Give it a star ⭐ and share it with the Microsoft data team!

> *This project was built independently to demonstrate NLP and analytics skills,*
> *and to provide genuine, data-driven insights to Microsoft's Copilot product team.*
