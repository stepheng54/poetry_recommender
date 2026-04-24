---
title: Poetry Recommender
emoji: 📚
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Poetry Recommender

A multilingual poetry recommendation app. Browse and search 229k poems across 5 languages (English, German, French, Italian, Spanish), like the ones you enjoy, and get semantic recommendations — with alliteration scoring as a secondary signal.

## Running locally

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Requires `poem_multilingual_embeddings_5lang.npy` and `poems_multilingual_5lang.csv` in the project root (not in git — too large).
