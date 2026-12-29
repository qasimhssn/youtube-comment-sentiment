"""Speed test: how many comments per second can Spark and the sentiment model handle on this computer?

It is started with a button in the app (page "Speed test"), which writes a request to MongoDB. The same
comments are analysed again and again while one setting changes at a time:
  workers      1, 2 or 4 Spark tasks side by side, each with its own copy of the model
  batch size   how many comments the model reads at once
  model        the Hugging Face model against the rule-based VADER
Loading the model is not part of the measured time. Nothing is saved to the comments.
"""
import os
import time
from datetime import datetime, timezone

import pandas as pd
from pyspark.sql import functions as F

import sentiment

COMMENTS = 200          # comments analysed in every measurement
MIN_COMMENTS = 50
GB_PER_WORKER = 1.5     # free memory needed for one more copy of the model


def set_state(db, task="speed_test", **values):
    db.tasks.update_one(
        {"_id": task}, {"$set": {**values, "updated_at": datetime.now(timezone.utc)}}, upsert=True
    )


def is_requested(db, task="speed_test"):
    return db.tasks.count_documents({"_id": task, "state": "requested"}, limit=1) > 0


def clear_interrupted(db):
    """A test that was running when the app was closed will never finish - say so."""
    db.tasks.update_many(
        {"state": "running"},
        {"$set": {"state": "error", "error": "The app was closed during the test. Start it again."}},
    )


def free_memory_gb():
    try:
        with open("/proc/meminfo") as lines:
            values = {line.split(":")[0]: int(line.split()[1]) for line in lines}
        return values["MemAvailable"] / 1024 / 1024
    except (OSError, KeyError, ValueError):
        return 0.0


def measure(spark, texts, workers, batch_size, engine, threads):
    """Seconds Spark needs to label `texts` with these settings."""

    @F.pandas_udf("string")
    def label(column: pd.Series) -> pd.Series:
        if engine != "vader":
            import torch
            torch.set_num_threads(threads)
        return pd.Series(sentiment.classify(column.tolist(), engine=engine, batch_size=batch_size)[0])

    def run(items):
        # one partition per worker: Spark runs them at the same time
        table = spark.sparkContext.parallelize([(text,) for text in items], workers).toDF("text string")
        started = time.perf_counter()
        answers = table.select(label("text")).collect()
        assert len(answers) == len(items)
        return time.perf_counter() - started

    run(texts[: workers * 8])  # warm-up: every worker loads its model now, outside the measured time
    return run(texts)


def plan(cores, memory_gb, engine=sentiment.ENGINE):
    """The list of measurements: (group, name on the chart, settings)."""
    def settings(workers=1, batch_size=16, model=engine, threads=1):
        return {"workers": workers, "batch_size": batch_size, "engine": model, "threads": threads}

    # one processor thread per worker, so that only the number of workers changes
    tests = [
        ("workers", str(n), settings(workers=n))
        for n in (1, 2, 4) if n == 1 or (n <= cores and memory_gb >= n * GB_PER_WORKER)
    ]
    tests += [("batch_size", str(n), settings(batch_size=n)) for n in (1, 8, 32)]
    if engine != "vader":
        tests.append(("model", "VADER", settings(model="vader")))
    return tests


def run(spark, db):
    cores, memory_gb = os.cpu_count() or 1, free_memory_gb()
    results = []
    try:
        texts = [doc["text"] for doc in db.comments.find({}, {"text": 1}).sort("_id", 1).limit(COMMENTS)]
        if len(texts) < MIN_COMMENTS:
            raise ValueError(f"At least {MIN_COMMENTS} analysed comments are needed. Analyse a video first.")
        tests = plan(cores, memory_gb)
        set_state(
            db, state="running", error=None, results=[], done=0, total=len(tests), comments=len(texts),
            cores=cores, memory_gb=round(memory_gb, 1), started_at=datetime.now(timezone.utc),
        )
        for number, (group, name, settings) in enumerate(tests):
            set_state(db, done=number, step=f"{group.replace('_', ' ').capitalize()}: {name}")
            seconds = measure(spark, texts, **settings)
            results.append({
                "group": group, "name": name, **settings,
                "seconds": round(seconds, 2), "per_second": round(len(texts) / seconds, 2),
            })
            print(f"[speed] {group}={name}: {len(texts) / seconds:.1f} comments/s", flush=True)
            set_state(db, results=results, done=number + 1)
        set_state(db, state="done", step="", finished_at=datetime.now(timezone.utc))
    except Exception as error:  # the stream must continue, whatever happens here
        print(f"[speed] test failed: {error}", flush=True)
        message = str(error) if isinstance(error, ValueError) else "The test stopped with an error, probably too little memory."
        set_state(db, state="error", error=message, results=results)
