import json
import os
import re
import sqlite3
import uuid
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, session, render_template
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.middleware.proxy_fix import ProxyFix

app = Flask(__name__)
# Needed so Flask sees the real client IP/protocol when running behind HF Spaces' proxy
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.secret_key = os.environ.get("FLASK_SECRET", "dev-secret-change-in-prod")
app.config["PERMANENT_SESSION_LIFETIME"] = 60 * 60 * 24 * 30  # 30 days
if os.environ.get("PRODUCTION"):
    # HF Spaces embeds the app in an iframe over HTTPS; cookies require SameSite=None;Secure to be sent cross-origin
    app.config["SESSION_COOKIE_SAMESITE"] = "None"
    app.config["SESSION_COOKIE_SECURE"] = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "poem_multilingual_embeddings_5lang.npy")
CSV_PATH = os.path.join(BASE_DIR, "poems_multilingual_5lang.csv")
DB_PATH = os.path.join(BASE_DIR, "poetry.db")

embeddings = np.load(EMBEDDINGS_PATH)
df = pd.read_csv(CSV_PATH, low_memory=False)
df["url"] = df["url"].fillna("")
df["body"] = df["body"].fillna("")
df["title"] = df["title"].fillna("")
df["author"] = df["author"].fillna("")

PAGE_SIZE = 20
ALLITERATION_WEIGHT = 0.2


def _alliteration_score(text):
    pairs = alliterating = 0
    for line in text.split("\n"):
        words = [w for w in re.sub(r"[^\w\s]", "", line.lower()).split() if w and w[0].isalpha()]
        for a, b in zip(words, words[1:]):
            pairs += 1
            if a[0] == b[0]:
                alliterating += 1
    return alliterating / pairs if pairs else 0.0


ALLITERATION_CACHE = os.path.join(BASE_DIR, "alliteration_scores.npy")

if os.path.exists(ALLITERATION_CACHE):
    alliteration_scores = np.load(ALLITERATION_CACHE)
else:
    # First-run only: ~30-60s for 229k poems; result is cached so subsequent starts are instant
    _raw = df["body"].apply(_alliteration_score).values
    _max = _raw.max()
    alliteration_scores = _raw / _max if _max > 0 else _raw
    np.save(ALLITERATION_CACHE, alliteration_scores)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS likes (
                user_id TEXT NOT NULL,
                poem_index INTEGER NOT NULL,
                liked_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, poem_index)
            )
        """)


init_db()


def get_user_id():
    if "user_id" not in session:
        session.permanent = True
        session["user_id"] = str(uuid.uuid4())
        session.modified = True
    return session["user_id"]


def get_liked_indices(user_id):
    with sqlite3.connect(DB_PATH) as conn:
        return [r[0] for r in conn.execute(
            "SELECT poem_index FROM likes WHERE user_id = ? ORDER BY liked_at",
            (user_id,)
        ).fetchall()]


def recommend_for_user(liked_indices, top_n=10, lang=""):
    liked_set = set(liked_indices)
    user_vec = np.mean(embeddings[liked_indices], axis=0)
    cosine_scores = cosine_similarity([user_vec], embeddings)[0]
    final_scores = (1 - ALLITERATION_WEIGHT) * cosine_scores + ALLITERATION_WEIGHT * alliteration_scores
    ranked = final_scores.argsort()[::-1]
    if lang:
        lang_vals = df["lang"].str.lower().values
        target = lang.lower()
        filtered = [i for i in ranked if i not in liked_set and lang_vals[i] == target]
    else:
        filtered = [i for i in ranked if i not in liked_set]
    ranked = np.array(filtered[:top_n])
    if len(ranked) == 0:
        return []
    results = df.iloc[ranked][["title", "author", "url", "lang", "body"]].copy()
    results = results.reset_index(drop=True)
    results["index"] = ranked
    results["similarity_score"] = cosine_scores[ranked].round(3)
    results["alliteration_score"] = alliteration_scores[ranked].round(3)
    # json.loads+to_json avoids NaN serialization errors that break JSON.parse in the browser
    return json.loads(results.to_json(orient="records"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/discover")
def discover_page():
    return render_template("discover.html")


@app.route("/recommendations-page")
def recommendations_page():
    return render_template("recommendations.html")


@app.route("/poems")
def poems():
    q = request.args.get("q", "").strip().lower()
    lang = request.args.get("lang", "").strip()
    page = max(int(request.args.get("page", 1)), 1)

    filtered = df.copy()

    if lang:
        filtered = filtered[filtered["lang"].str.lower() == lang.lower()]

    if q:
        mask = (
            filtered["title"].str.lower().str.contains(q, na=False)
            | filtered["author"].str.lower().str.contains(q, na=False)
            | filtered["body"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    total = len(filtered)
    start = (page - 1) * PAGE_SIZE
    page_df = filtered.iloc[start : start + PAGE_SIZE]

    results = []
    for orig_idx, row in zip(page_df.index, page_df.itertuples(index=False)):
        results.append({
            "index": int(orig_idx),
            "title": row.title,
            "author": row.author,
            "lang": row.lang,
            "body": row.body,
            "url": getattr(row, "url", "") or "",
        })

    return jsonify({
        "poems": results,
        "total": total,
        "page": page,
        "pages": max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE),
    })


@app.route("/like", methods=["POST", "DELETE"])
def like():
    user_id = get_user_id()
    data = request.get_json(force=True)
    idx = data.get("index")

    if idx is None or not isinstance(idx, int) or not (0 <= idx < len(df)):
        return jsonify({"error": "invalid index"}), 400

    with sqlite3.connect(DB_PATH) as conn:
        if request.method == "POST":
            conn.execute(
                "INSERT OR IGNORE INTO likes (user_id, poem_index) VALUES (?, ?)",
                (user_id, idx)
            )
        else:
            conn.execute(
                "DELETE FROM likes WHERE user_id = ? AND poem_index = ?",
                (user_id, idx)
            )
        liked = [r[0] for r in conn.execute(
            "SELECT poem_index FROM likes WHERE user_id = ? ORDER BY liked_at",
            (user_id,)
        ).fetchall()]

    session.modified = True
    return jsonify({"liked": liked})


@app.route("/recommend")
def recommend():
    user_id = get_user_id()
    liked = get_liked_indices(user_id)
    if not liked:
        return jsonify({"error": "no liked poems yet"}), 400

    top_n = int(request.args.get("n", 10))
    lang = request.args.get("lang", "").strip()
    recs = recommend_for_user(liked, top_n=top_n, lang=lang)
    return jsonify({"recommendations": recs, "liked_count": len(liked)})


@app.route("/liked")
def liked_poems():
    user_id = get_user_id()
    liked_indices = get_liked_indices(user_id)
    results = []
    for idx in liked_indices:
        row = df.iloc[idx]
        results.append({
            "index": idx,
            "title": row["title"],
            "author": row["author"],
            "lang": row["lang"],
            "url": row["url"],
            "body": row["body"],
        })
    return jsonify({"liked": results})


@app.route("/languages")
def languages():
    langs = sorted(df["lang"].dropna().unique().tolist())
    return jsonify({"languages": langs})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
