"""Model comparison on public data: nobody has to label anything for this test.

TweetEval (https://github.com/cardiffnlp/tweeteval) holds tweets whose sentiment was judged by people:
45,615 for training and 12,284 for testing. This file
  1. trains our own model on the training tweets with Spark MLlib (word counts + logistic regression),
  2. lets three models label the same 1,000 randomly chosen test tweets: RoBERTa, our own model and VADER,
  3. stores the answers in MongoDB; the page "Accuracy check" turns them into accuracy and F1.
None of the test tweets are used for training. It is started with a button in the app.
"""
import os
import random
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import IDF, CountVectorizer, RegexTokenizer
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

import sentiment
from speed_test import set_state

TASK = "benchmark"
# a fixed version of the data, so everybody gets the same result
SOURCE = (
    "https://raw.githubusercontent.com/cardiffnlp/tweeteval/"
    "4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66/datasets/sentiment/"
)
FOLDER = os.getenv("DATA_DIR", "/tmp/tweeteval")
NAMES = ["negative", "neutral", "positive"]  # label 0, 1, 2 in the files
TEST_TWEETS = 1000
CHUNK = 100


def load(split):
    """-> list of (text, label number) for "train" or "test"; downloaded once, then read from disk."""
    os.makedirs(FOLDER, exist_ok=True)
    parts = []
    for kind in ("text", "labels"):
        path = os.path.join(FOLDER, f"{split}_{kind}.txt")
        if not os.path.exists(path):
            with urllib.request.urlopen(f"{SOURCE}{split}_{kind}.txt", timeout=60) as response:
                content = response.read()
            with open(path + ".part", "wb") as file:
                file.write(content)
            os.replace(path + ".part", path)  # a broken download never looks like a finished one
        with open(path, encoding="utf-8", newline="\n") as file:
            parts.append(file.read().rstrip("\n").split("\n"))
    texts, labels = parts
    if len(texts) != len(labels):
        raise ValueError("The downloaded test data is incomplete. Try again.")
    return [(text.strip(), int(label)) for text, label in zip(texts, labels)]


def train_own_model(spark, rows):
    """TF-IDF word features and logistic regression, all Spark MLlib."""
    table = spark.createDataFrame(rows, "text string, label int").withColumn("label", F.col("label").cast("double"))
    # there are far fewer negative tweets than others, so every class gets the same total weight
    counts = {row["label"]: row["count"] for row in table.groupBy("label").count().collect()}
    weight = F.create_map(*[F.lit(x) for label, n in counts.items() for x in (label, len(rows) / len(counts) / n)])
    table = table.withColumn("weight", weight[F.col("label")]).repartition(4).cache()
    model = Pipeline(stages=[
        # words with apostrophes stay whole, ! and ? count as words; "not" is kept, it matters here
        RegexTokenizer(inputCol="text", outputCol="words", pattern=r"[^\p{L}\p{N}'@#!?]+|(?=[!?])"),
        CountVectorizer(inputCol="words", outputCol="counts", minDF=3, vocabSize=30000, binary=True),
        IDF(inputCol="counts", outputCol="features"),
        LogisticRegression(regParam=0.05, maxIter=60, weightCol="weight"),
    ]).fit(table)
    table.unpersist()
    return model


@F.pandas_udf(StringType())
def roberta_label(texts: pd.Series) -> pd.Series:
    return pd.Series(sentiment.classify(texts.tolist(), engine="hf")[0])


def run(spark, db):
    def state(**values):
        set_state(db, task=TASK, **values)

    try:
        use_roberta = sentiment.ENGINE != "vader"
        chunks = TEST_TWEETS // CHUNK if use_roberta else 0
        state(state="running", error=None, done=0, total=chunks + 3, step="Downloading the labelled tweets")
        train, test = load("train"), load("test")
        test = random.Random(42).sample(test, TEST_TWEETS)
        texts = [text for text, _ in test]

        state(done=1, step=f"Training our own Spark model on {len(train):,} tweets")
        started = time.perf_counter()
        own = train_own_model(spark, train)
        train_seconds = round(time.perf_counter() - started, 1)
        print(f"[benchmark] trained the Spark model in {train_seconds} s", flush=True)

        numbered = spark.createDataFrame(list(enumerate(texts)), "id int, text string")
        found = own.transform(numbered).select("id", "prediction").collect()
        answers = {
            "spark": [NAMES[int(row["prediction"])] for row in sorted(found, key=lambda row: row["id"])],
            "vader": sentiment.classify(texts, engine="vader")[0],
        }
        if use_roberta:
            answers["roberta"] = []
            for number in range(chunks):
                state(done=2 + number, step=f"RoBERTa: {number * CHUNK} of {TEST_TWEETS} tweets")
                part = [(text,) for text in texts[number * CHUNK:(number + 1) * CHUNK]]
                table = spark.sparkContext.parallelize(part, 1).toDF("text string")
                answers["roberta"] += [row[0] for row in table.select(roberta_label("text")).collect()]
        state(
            state="done", step="", done=chunks + 3, people=[NAMES[label] for _, label in test], answers=answers,
            train_size=len(train), train_seconds=train_seconds, finished_at=datetime.now(timezone.utc),
        )
        print("[benchmark] done", flush=True)
    except Exception as error:  # the stream must continue, whatever happens here
        print(f"[benchmark] failed: {error}", flush=True)
        if isinstance(error, ValueError):
            message = str(error)
        elif isinstance(error, OSError):
            message = "The labelled tweets could not be downloaded. Check the internet connection and try again."
        else:
            message = "The test stopped with an error, probably too little memory."
        state(state="error", error=message)
