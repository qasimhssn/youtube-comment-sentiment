# Social Media Sentiment at Scale

Search for a YouTube video, click **Analyse**, and see what its commenters think: how many are positive, neutral or
negative, how that changes over time, and what people praise or complain about.

Big Data Analytics course project (BS Computer Science, NASTP, Fall 2026) by Muhammad Bilal, Syed Qasim Hassan,
Malik Habib and Vishal.

![Dashboard](docs/dashboard.png)

## How it works

![Architecture](docs/architecture.png)

A Python collector reads public comments from the YouTube Data API and sends them to **Kafka**. **Spark Structured
Streaming** cleans them, extracts words and phrases and labels each one with a RoBERTa model. Results go to **MongoDB**
and show up live in a **Streamlit** app. Everything runs in Docker.

## Results

Three models on the same 1,000 tweets labelled by people ([TweetEval](https://github.com/cardiffnlp/tweeteval)):

| Model | Accuracy | Macro F1 |
|---|---|---|
| RoBERTa (used in the app) | 67.8% | 0.68 |
| Our own Spark MLlib model, trained on 45,615 tweets | 55.5% | 0.55 |
| VADER (rule-based) | 51.8% | 0.51 |

These are tweets, not YouTube comments, and RoBERTa was tuned on tweets from the same collection.

## Get the code

Click **Code** -> **Download ZIP** and unzip it, or `git clone https://github.com/qasimhssn/youtube-comment-sentiment.git`.

## Use it (Windows)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop) and a free YouTube API key (below).

1. Double-click **start.bat**. The first time it asks for the API key and prepares the app, which takes
   10-20 minutes. After that it starts in about a minute. The dashboard opens by itself.
2. Type a topic, channel or title into **Find a YouTube video**, press Enter, and click **Analyse** under the
   video you want. Pasting a link works too. Each video shows its own progress.
3. **Accuracy check** (menu at the top): one click compares three models on 1,000 tweets labelled by people.
   You can also label some of your own comments there.
   **Speed test**: measure how fast Spark and the model work on this computer.
4. When you are finished, double-click **stop.bat**. Results are kept for next time.

No key yet? Press Enter when it asks, and the app runs on made-up demo comments.
On Mac or Linux: `cp .env.example .env`, put the key in `.env`, then `docker compose up --build -d` and open
http://localhost:8501.

### Get a YouTube API key (once)

1. Go to https://console.cloud.google.com and sign in.
2. Project drop-down at the top -> **New Project** -> name it -> **Create**, then select it.
3. Menu -> **APIs & Services** -> **Library** -> search **YouTube Data API v3** -> **Enable**.
4. **APIs & Services** -> **Credentials** -> **Create credentials** -> **API key**. Under API restrictions pick
   YouTube Data API v3, leave application restrictions on None, click **Create** and copy the key.

The key is stored only in the `.env` file. Do not share that file or put it on GitHub.

Searching is limited to 100 searches a day (repeating one within 6 hours is free). For comments the quota is
10,000 units/day. Reading 100 comments costs 1 unit, and so does each check for new comments. With many
videos the app checks less often by itself, so it stays under the limit.

Start again from zero (deletes all results and the downloaded model): `docker compose down -v`.

## What each file does

| File | Proposal step | What it does |
|---|---|---|
| `docker-compose.yml` | Docker | Starts Kafka, MongoDB, collector, Spark job and dashboard, and creates the Kafka topic |
| `start.bat`, `stop.bat` | - | Double-click to start or stop everything |
| `get_results.bat` | - | Saves the numbers for the report to `results.json` (uses `dashboard/export_results.py`) |
| `collector/collector.py` | 1, 2 | Reads the video list from MongoDB, polls YouTube for new comments and publishes each one to Kafka as JSON (or sample comments in demo mode) |
| `spark/job.py` | 3, 5 | Structured Streaming job: reads Kafka, cleans text, extracts keywords, scores sentiment, upserts into MongoDB |
| `spark/sentiment.py` | 4 | Loads the model once and labels texts positive / neutral / negative (`hf` or `vader` engine) |
| `spark/speed_test.py` | 3 | Measures comments per second with 1, 2 and 4 workers, other batch sizes and VADER |
| `spark/benchmark.py` | 4 | Trains our own Spark MLlib model on public labelled tweets and compares it with RoBERTa and VADER |
| `dashboard/app.py` | 6 | Menu of the app: opens one of the three pages below |
| `dashboard/live.py` | 6 | Page Dashboard: find and add videos, sentiment charts, words, typical phrases, alert, newest comments |
| `dashboard/accuracy.py` | 4 | Page Accuracy check: automatic test on public data, and labelling our own comments by hand (`metrics.py` does the maths) |
| `dashboard/speed.py` | 3 | Page Speed test: starts `spark/speed_test.py` and shows the results |
| `dashboard/phrases.py` | 6 | Finds the two-word phrases that are typical for positive or negative comments |
| `dashboard/common.py` | 6 | Database connection, colours and chart style shared by the pages |
| `.env.example` | - | All settings: API key, videos, poll interval, model, time zone |

The video list is in `yt_sentiment.videos`. One document in MongoDB (`yt_sentiment.comments`):

```
_id (comment id), video_id, video_title, text, like_count, reply_count, source,
published_at, processed_at, tokens [keywords], phrases [two-word phrases], sentiment, confidence
```

## Handy commands

```
docker compose ps
docker compose logs -f collector
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic youtube-comments --from-beginning --max-messages 5
docker compose exec mongo mongosh yt_sentiment --eval "db.comments.countDocuments()"
docker compose restart spark             (after changing a file in spark/)
docker compose up -d --build collector   (after changing collector.py)
```

Spark UI: http://localhost:4050. MongoDB Compass: `mongodb://localhost:27018`.

## Proposal features: done vs left

| Feature | Status |
|---|---|
| Automatic collection of public comments | Done (top-level comments; replies not yet) |
| Positive / negative / neutral classification | Done |
| Percentages and summaries | Done (dashboard tiles) |
| Trending keywords | Done (words, and two-word phrases that are typical for positive or negative comments) |
| Sentiment trends over time | Done |
| Comparison across videos | Done |
| Negative monitoring and alerts | Basic (banner on the dashboard). No notification or alert history yet |
| Auto-refreshing dashboard | Done |
| Live chat (optional) | Not started |

## If something breaks

- **`port is already allocated`** - another container (your lab stack) is using that port. Stop it.
- **Dashboard says "No results yet"** - Spark is still loading. Check `docker compose logs -f spark`.
- **Spark keeps restarting / `Python worker exited unexpectedly`** - usually not enough memory. Give Docker
  Desktop more RAM, or set `SENTIMENT_ENGINE=vader` in `.env` to confirm that is the cause.
- **Build fails on the `torch` line** - replace that line in `spark/Dockerfile` with
  `RUN pip install --no-cache-dir torch` (bigger download, same result).
- **`quotaExceeded` in the collector log** - the daily limit is used up. It resets daily and collecting continues by itself.

## Known limits

- The automatic accuracy test uses tweets (TweetEval, https://github.com/cardiffnlp/tweeteval), not YouTube comments.
- The default model is English-only; Roman Urdu comments mostly come out neutral.
- Sarcasm and slang are often misread (as the proposal already says).
- Demo-mode data is made up and is labelled as such on the dashboard. Do not use it in the report's results.
