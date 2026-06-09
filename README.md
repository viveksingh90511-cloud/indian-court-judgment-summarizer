---
title: Indian Court Judgment Summarizer
emoji: ⚖️
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.40.0
app_file: app/streamlit_app.py
pinned: false
---

# Indian Court Judgment Summarizer

An AI-powered legal-tech application designed to automatically summarize lengthy Indian court judgments into concise, plain-language summaries (approx. 500 words) while extracting key legal entities.

## 🌐 Live Demo

🔗 **Try it now:** [https://indian-court-cmo9kvbtvyeoo3zbw8mhiv.streamlit.app/](https://indian-court-cmo9kvbtvyeoo3zbw8mhiv.streamlit.app/)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://indian-court-cmo9kvbtvyeoo3zbw8mhiv.streamlit.app/)

---

## ✨ Key Features
* **Hybrid Summarization Pipeline**: Compresses long judgments (30–40 pages) using TF-IDF sentence scoring (extractive) followed by deep learning seq2seq models (abstractive) to generate human-like summaries.
* **Custom Legal NER (Named Entity Recognition)**: Custom rules and matchers built on spaCy to extract:
  * **Parties**: Petitioner & Respondent names.
  * **Statutory Sections**: IPC, CrPC, and Constitutional articles.
  * **Judges**: Members of the bench.
  * **Citations**: Indian citations like AIR, SCC, and SCR.
  * **Verdict Outcomes**: Court directions (e.g. Appeal Allowed, Conviction Set Aside, Bail Granted).
* **Precedent Search Engine**: Fast SQLite-backed text search to locate past judgments and extracted legal tags.
* **Legal Insights & Analytics**: Visual charts summarizing citation distribution, outcomes, and caseloads.

---

## 🚀 Setup & Execution

### 1. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Locally

#### Option A: Run Backend API & Streamlit Frontend together
Start the FastAPI server:
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then, launch the Streamlit frontend in a separate terminal:
```bash
python -m streamlit run app/streamlit_app.py
```

#### Option B: Run Streamlit Frontend only (Fallback mode)
If the API is offline, the Streamlit dashboard automatically switches to **local fallback mode** and executes the NLP pipeline in-process directly:
```bash
python -m streamlit run app/streamlit_app.py
```

---

## 🧪 Automated Testing
Run the test suite to verify pipeline integrity:
```bash
python tests/test_pipeline.py
```

---

## 📈 Fine-Tuning LegalBERT
The template script for fine-tuning `nlpaueb/legal-bert-base-uncased` under an Encoder-Decoder structure can be found in `scripts/train_legalbert.py`. Run it with:
```bash
python scripts/train_legalbert.py --train_data data/train.json --val_data data/val.json
```
