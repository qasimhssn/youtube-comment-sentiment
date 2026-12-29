"""Steps 3, 4 and 5 of the pipeline: Kafka -> Spark Structured Streaming -> sentiment -> MongoDB.

Spark reads the comment messages from Kafka in small batches. For every batch it
  1. parses the JSON and drops empty or duplicate comments,
  2. cleans the text and splits it into keywords (stop words removed),
  3. runs the sentiment model on every comment (as a pandas UDF),
  4. saves the result to MongoDB, one document per comment.

Between batches it also looks after things people can ask for in the app: the speed test (speed_test.py),
the model comparison (benchmark.py) and the second opinion of VADER on comments labelled by hand.
"""
import os
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd
import pyspark
from pymongo import MongoClient, UpdateOne
from pyspark.ml.feature import NGram, RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

import benchmark
import sentiment
import speed_test

# Spark's Python workers must use the same Python (with the same packages) as this script.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "youtube-comments")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "yt_sentiment")
MAX_PER_BATCH = os.getenv("MAX_COMMENTS_PER_BATCH", "100")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/tmp/checkpoints/yt-sentiment")

# the shape of one Kafka message (see collector.py)
SCHEMA = (
    "comment_id STRING, video_id STRING, video_title STRING, text STRING, "
    "like_count INT, reply_count INT, published_at STRING, source STRING"
)

URL = r"https?://\S+|www\.\S+"
MENTION = r"@[\w.-]+"

# words that say nothing about the topic, on top of Spark's built-in English list
EXTRA_STOPWORDS = [
    # English leftovers ("don't" becomes "dont" once the apostrophe is removed)
    "dont", "doesnt", "didnt", "cant", "wont", "isnt", "arent", "wasnt", "ive", "youre",
    "thats", "theres", "whats", "lets", "also", "just", "really", "like", "get", "got",
    "one", "much", "even", "still", "video", "videos", "channel", "please",
    # a starter list of Roman Urdu / Hindi filler words - extend it for your own videos
    "hai", "hain", "tha", "thi", "hua", "hui", "kar", "kya", "kyun", "aur", "bhi", "nahi",
    "nhi", "yeh", "woh", "koi", "kuch", "mein", "main", "par", "liye", "raha", "rahi", "rahe",
]


SENTIMENT_RESULT = StructType([StructField("label", StringType()), StructField("score", DoubleType())])


@F.pandas_udf(SENTIMENT_RESULT)
def sentiment_udf(texts: pd.Series) -> pd.DataFrame:
    """Spark hands over a whole column of texts at once; the model labels them in one go."""
    labels, scores = sentiment.classify(texts.tolist())
    return pd.DataFrame({"label": labels, "score": scores})


def add_keywords(comments):
    """Adds `tokens` (single words) and `phrases` (two words in a row) to a table with a `text` column."""
    # links, @names and apostrophes are taken out first
    comments = comments.withColumn(
        "keyword_text", F.regexp_replace(F.regexp_replace("text", f"{URL}|{MENTION}", " "), r"['\u2019]", "")
    )
    tokenizer = RegexTokenizer(inputCol="keyword_text", outputCol="words", pattern=r"[^\p{L}]+", minTokenLength=3)
    remover = StopWordsRemover(inputCol="words", outputCol="tokens")
    stop_words = remover.getStopWords() + EXTRA_STOPWORDS
    remover.setStopWords(stop_words)

    # Phrases need every word, short ones too: in "battery is bad" the words battery and bad are not neighbours.
    # A phrase is kept if both words have 3+ letters, are not stop words and are not the same word twice.
    # Punctuation and numbers end a phrase, so they are replaced by a filler word ("a") that is never kept.
    comments = comments.withColumn("phrase_text", F.regexp_replace("keyword_text", r"[^\p{L}\s-]+", " a "))
    all_words = RegexTokenizer(inputCol="phrase_text", outputCol="all_words", pattern=r"[^\p{L}]+")
    pairs = NGram(n=2, inputCol="all_words", outputCol="pairs")
    stop_list = F.array(*[F.lit(word) for word in sorted(set(stop_words))])

    def is_useful(pair):
        first, second = F.split(pair, " ")[0], F.split(pair, " ")[1]
        return (
            (F.length(first) >= 3) & (F.length(second) >= 3) & (first != second)
            & ~F.array_contains(stop_list, first) & ~F.array_contains(stop_list, second)
        )

    for step in (tokenizer, remover, all_words, pairs):
        comments = step.transform(comments)
    return comments.withColumn("phrases", F.array_distinct(F.filter("pairs", is_useful)))


def transform(raw):
    """raw: a DataFrame with a Kafka-style `value` column holding one JSON comment per row."""
    comments = (
        raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("c"))
        .select("c.*")
        .filter(F.col("comment_id").isNotNull() & (F.length(F.trim("text")) > 0))
        .dropDuplicates(["comment_id"])
        .fillna({"like_count": 0, "reply_count": 0, "source": "youtube"})
        .withColumn("text", F.trim(F.regexp_replace("text", r"\s+", " ")))
        # what the model reads: links become "http" and @names become "@user" (as in the model card)
        .withColumn("model_text", F.regexp_replace(F.regexp_replace("text", URL, "http"), MENTION, "@user"))
        # seconds since 1970 (UTC); falls back to "now" if YouTube's timestamp cannot be read
        .withColumn(
            "published_ts",
            F.coalesce(F.try_to_timestamp("published_at"), F.current_timestamp()).cast("long"),
        )
    )

    scored = add_keywords(comments).withColumn("result", sentiment_udf("model_text"))
    return scored.select(
        "comment_id", "video_id", "video_title", "text", "like_count", "reply_count",
        "published_ts", "source", "tokens", "phrases",
        F.col("result.label").alias("sentiment"),
        F.col("result.score").alias("confidence"),
    )


_collection = None


def comments_collection():
    global _collection
    if _collection is None:
        collection = MongoClient(MONGO_URI)[MONGO_DB]["comments"]
        collection.create_index([("published_at", -1)])
        collection.create_index([("video_title", 1), ("sentiment", 1)])
        collection.create_index([("phrases", 1)])
        _collection = collection
    return _collection


def set_status(state):
    """Tell the dashboard whether the sentiment model is still loading."""
    comments_collection().database["status"].update_one(
        {"_id": "spark"}, {"$set": {"state": state, "updated_at": datetime.now(timezone.utc)}}, upsert=True
    )


def skip_known(raw):
    """Drop comments that are already in MongoDB. The model is the slow part of the pipeline, so after
    a restart (when Spark reads the Kafka topic again) nothing is analysed twice."""
    comment_id = F.get_json_object(F.col("value").cast("string"), "$.comment_id")
    ids = [row[0] for row in raw.select(comment_id).collect() if row[0]]
    known = [doc["_id"] for doc in comments_collection().find({"_id": {"$in": ids}}, {"_id": 1})]
    return raw.filter(~comment_id.isin(known)) if known else raw


def process_batch(raw, batch_id):
    """Called by Spark for every micro-batch of new Kafka messages."""
    rows = transform(skip_known(raw)).collect()
    if not rows:
        return
    now = datetime.now(timezone.utc)
    writes = []
    for row in rows:
        doc = row.asDict()
        doc["published_at"] = datetime.fromtimestamp(doc.pop("published_ts"), tz=timezone.utc)
        doc["processed_at"] = now
        # the comment id is the document id, so re-reading a comment updates it instead of duplicating it
        writes.append(UpdateOne({"_id": doc.pop("comment_id")}, {"$set": doc}, upsert=True))
    comments_collection().bulk_write(writes, ordered=False)

    counts = pd.Series([row["sentiment"] for row in rows]).value_counts().to_dict()
    print(f"[spark] batch {batch_id}: saved {len(rows)} comment(s) {counts}", flush=True)


def add_missing_phrases(spark):
    """Comments saved by an older version have no phrases yet. This adds them without running the model again."""
    collection = comments_collection()
    rows = [(doc["_id"], doc["text"]) for doc in collection.find({"phrases": {"$exists": False}}, {"text": 1})]
    if not rows:
        return
    table = add_keywords(spark.createDataFrame(rows, "comment_id string, text string"))
    collection.bulk_write([
        UpdateOne({"_id": row["comment_id"]}, {"$set": {"phrases": row["phrases"]}})
        for row in table.select("comment_id", "phrases").collect()
    ], ordered=False)
    print(f"[spark] added phrases to {len(rows)} older comment(s)", flush=True)


def add_second_opinion():
    """Accuracy check: let VADER label the hand-labelled comments too, so both models can be compared."""
    labels = comments_collection().database["label_set"]
    waiting = list(labels.find({"vader": {"$exists": False}}, {"text": 1}))
    if waiting:
        answers, _ = sentiment.classify([doc["text"] for doc in waiting], engine="vader")
        labels.bulk_write([
            UpdateOne({"_id": doc["_id"]}, {"$set": {"vader": answer}}) for doc, answer in zip(waiting, answers)
        ])


def start_stream(spark):
    stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")       # on a fresh start, begin with the oldest message
        .option("failOnDataLoss", "false")           # keep going if Kafka was reset in between
        .option("maxOffsetsPerTrigger", MAX_PER_BATCH)  # small batches -> the dashboard fills up steadily
        .load()
    )
    return (
        stream.writeStream.foreachBatch(process_batch)
        .option("checkpointLocation", CHECKPOINT_DIR)  # remembers how far we have read in Kafka
        .trigger(processingTime="5 seconds")
        .start()
    )


def look_after(spark, query, start):
    """One round between batches. Returns the running stream (a new one after a test)."""
    database = comments_collection().database
    add_second_opinion()
    for name, test in (("speed_test", speed_test), ("benchmark", benchmark)):
        if speed_test.is_requested(database, name):
            # the stream is stopped so that the test has the computer to itself; it continues where it was
            query.stop()
            test.run(spark, database)
            query = start(spark)
    return query


def main():
    # Load the model once in a throwaway process first. On the very first run this downloads it,
    # so a slow download shows up here in the logs instead of looking like a stuck first batch.
    set_status("loading")
    print("[spark] preparing the sentiment model (the first run downloads it - this can take a few minutes)", flush=True)
    subprocess.run(
        [sys.executable, "-c", "import sentiment; print('[spark] model check:', sentiment.classify(['this is great']))"],
        check=True,
    )

    spark = (
        SparkSession.builder.appName("yt-sentiment")
        # up to 4 tasks at once; the stream itself uses one (see below), the speed test compares 1, 2 and 4
        .master(os.getenv("SPARK_MASTER", "local[4]"))
        # the Kafka connector is not part of Spark itself; its version must match Spark's
        .config("spark.jars.packages", f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}")
        # one partition after the de-duplication = one Python worker = one copy of the model in memory
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    speed_test.clear_interrupted(comments_collection().database)
    add_missing_phrases(spark)
    query = start_stream(spark)
    set_status("ready")
    print(f"[spark] streaming from Kafka topic '{TOPIC}' into MongoDB '{MONGO_DB}.comments'", flush=True)
    while not query.awaitTermination(3):  # False = still running after 3 seconds
        query = look_after(spark, query, start_stream)


if __name__ == "__main__":
    main()
