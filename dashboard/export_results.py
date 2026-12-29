"""Print the project's results as JSON (numbers for the report and slides). Used by get_results.bat."""
import json
import os
from collections import Counter

from pymongo import MongoClient

from metrics import compare_models, evaluate
from phrases import telling_phrases


def benchmark(db):
    task = db.tasks.find_one({"_id": "benchmark", "state": "done"})
    if not task:
        return None
    return {
        "train_size": task["train_size"], "train_seconds": task["train_seconds"], "finished_at": task["finished_at"],
        "models": {name: evaluate(list(zip(task["people"], given))) for name, given in task["answers"].items()},
    }


def export(db):
    docs = list(db.comments.find())
    groups = {}
    for doc in docs:
        groups.setdefault(doc["sentiment"], []).append(doc)

    def average(items, field):
        return sum(item.get(field) or 0 for item in items) / len(items) if items else 0

    def brief(doc):
        return {
            "text": doc["text"], "sentiment": doc["sentiment"], "confidence": doc["confidence"],
            "like_count": doc.get("like_count") or 0,
        }

    def samples(items):
        # evenly spaced over the list, so they are not hand-picked
        step = max(len(items) // 6, 1)
        return [brief(doc) for doc in sorted(items, key=lambda d: d["_id"])[::step][:6]]

    def words(items):
        counts = Counter(word for doc in items for word in doc.get("tokens") or [])
        return [{"_id": word, "n": n} for word, n in counts.most_common(15)]

    def phrases(items):
        counts = Counter(phrase for doc in items for phrase in doc.get("phrases") or [])
        return [{"_id": phrase, "n": n} for phrase, n in counts.most_common(15)]

    bands = Counter(
        0 if d["confidence"] < 0.5 else 0.5 if d["confidence"] < 0.7 else 0.7 if d["confidence"] < 0.9 else 0.9
        for d in docs
    )
    months = Counter((d["published_at"].strftime("%Y-%m"), d["sentiment"]) for d in docs)
    videos = Counter((d["video_id"], d["video_title"]) for d in docs)
    try:
        storage = db.command("dbStats")
        storage = {key: storage.get(key) for key in ("dataSize", "storageSize", "indexSize", "indexes")}
    except Exception:
        storage = {}
    return {
        "total": len(docs),
        "by_source": [{"_id": source, "n": n} for source, n in Counter(d.get("source") for d in docs).items()],
        "by_video": [{"_id": {"id": id_, "title": title}, "n": n} for (id_, title), n in videos.items()],
        "by_sentiment": [
            {"_id": name, "n": len(items), "avg_conf": average(items, "confidence"),
             "avg_likes": average(items, "like_count")}
            for name, items in groups.items()
        ],
        "confidence_bands": [{"_id": low, "n": n} for low, n in sorted(bands.items())],
        "published_range": [{"first": min(d["published_at"] for d in docs), "last": max(d["published_at"] for d in docs)}]
        if docs else [],
        "per_month": [{"_id": {"m": m, "s": s}, "n": n} for (m, s), n in sorted(months.items())],
        "most_liked": [brief(d) for d in sorted(docs, key=lambda d: d.get("like_count") or 0, reverse=True)[:10]],
        "top_words": {name: words(groups.get(name, [])) for name in ("positive", "negative", "neutral")},
        "samples": {name: samples(groups.get(name, [])) for name in ("positive", "neutral", "negative")},
        "avg_text_length": [{"chars": sum(len(d["text"]) for d in docs) / len(docs) if docs else 0}],
        "storage": storage,
        "top_phrases": {name: phrases(groups.get(name, [])) for name in ("positive", "negative", "neutral")},
        "typical_phrases": {name: telling_phrases(db.comments, {}, name) for name in ("positive", "negative")},
        "sentiment_by_video": [
            {"title": title, "sentiment": name, "n": n}
            for (title, name), n in sorted(Counter((d["video_title"], d["sentiment"]) for d in docs).items())
        ],
        "accuracy": dict(zip(("roberta", "vader"), compare_models(db))),
        "labels_by_person": dict(Counter(d["labelled_by"] for d in db.label_set.find({"label": {"$ne": None}}))),
        "model_mistakes": [
            {key: d[key] for key in ("text", "label", "model", "confidence")}
            for d in db.label_set.find({"label": {"$in": ["negative", "neutral", "positive"]}}) if d["label"] != d["model"]
        ],
        "public_benchmark": benchmark(db),
        "speed_test": db.tasks.find_one({"_id": "speed_test"}),
    }


if __name__ == "__main__":
    database = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017"))[os.getenv("MONGO_DB", "yt_sentiment")]
    print(json.dumps(export(database), default=lambda value: value.isoformat() + "Z", indent=1))
