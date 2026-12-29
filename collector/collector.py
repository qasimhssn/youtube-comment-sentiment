"""Steps 1 and 2 of the pipeline: collect public YouTube comments and publish them to Kafka.

The list of videos lives in MongoDB (collection `videos`). People add and remove videos on the
dashboard; this program looks at that list every few seconds, so a new video starts right away.
Videos in VIDEO_IDS (.env) are added to the list on start.

For every video it first reads the older comments (up to the number chosen on the dashboard),
then asks YouTube for new ones about once a minute. Each comment goes to a Kafka topic as one
JSON message.

If YOUTUBE_API_KEY is empty it runs in DEMO mode instead and publishes made-up sample
comments, so the rest of the pipeline can be built and tested without an API key.
"""
import json
import os
import random
import re
import time
import uuid
from datetime import datetime, timezone

import requests
from confluent_kafka import Producer
from pymongo import MongoClient
from pymongo.errors import PyMongoError

API = "https://www.googleapis.com/youtube/v3"
API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "youtube-comments")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "5"))  # only for videos that come from VIDEO_IDS
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "yt_sentiment")
CHECK_LIST_SECONDS = 3          # how often to look for videos added on the dashboard
DAILY_POLL_BUDGET = 8000        # free quota is 10,000 units/day; the rest is kept for older comments

producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP, "client.id": "yt-collector"})


def log(message):
    print(f"[collector] {message}", flush=True)


def utcnow():
    return datetime.now(timezone.utc)


def set_status(db, mode, message=""):
    """Tell the dashboard what the collector is doing."""
    db.status.update_one(
        {"_id": "collector"}, {"$set": {"mode": mode, "message": message, "updated_at": utcnow()}}, upsert=True
    )


# ------------------------------------------------------------------ Kafka

def _on_delivery(error, _message):
    if error is not None:
        log(f"Kafka delivery failed: {error}")


def publish(comments):
    """Send each comment as one JSON message. The key is the video id, so all comments
    of a video stay in order even if the topic gets more partitions later."""
    for comment in comments:
        producer.produce(
            TOPIC,
            key=comment["video_id"],
            value=json.dumps(comment, ensure_ascii=False),
            on_delivery=_on_delivery,
        )
        producer.poll(0)
    producer.flush(30)


# ------------------------------------------------------------------ YouTube

class SkipVideo(Exception):
    """This video cannot be read (comments turned off, deleted, private)."""


class QuotaExceeded(Exception):
    """The daily API quota is used up."""


class BadKey(Exception):
    """YouTube does not accept the API key."""


SKIP_REASONS = {
    "commentsDisabled": "Comments are turned off for this video",
    "videoNotFound": "Video not found - it may be private or deleted",
    "forbidden": "YouTube does not allow reading comments on this video",
}


def parse_video_ids(raw):
    """Accept plain 11-character video IDs or full YouTube links, separated by commas."""
    ids = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.search(r"(?:[?&]v=|youtu\.be/|/shorts/|/live/|/embed/)([\w-]{11})", part)
        video_id = match.group(1) if match else part
        if video_id not in ids:
            ids.append(video_id)
    return ids


def api_get(path, **params):
    """One GET request to the YouTube Data API (each call costs 1 quota unit)."""
    response = requests.get(f"{API}/{path}", params={**params, "key": API_KEY}, timeout=30)
    if response.ok:
        return response.json()
    try:
        error = response.json()["error"]
        reason = (error.get("errors") or [{}])[0].get("reason", "")
        message = error.get("message", "")
    except (ValueError, KeyError, AttributeError):
        reason, message = "", response.text[:200]
    if "api key" in message.lower() or reason in ("keyInvalid", "accessNotConfigured"):
        raise BadKey(message)
    if reason in SKIP_REASONS:
        raise SkipVideo(reason)
    if reason in ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"):
        raise QuotaExceeded(reason)
    raise RuntimeError(f"YouTube API error {response.status_code} {reason}: {message}")


def fetch_title(video_id):
    items = api_get("videos", part="snippet", id=video_id).get("items", [])
    if not items:
        raise SkipVideo("videoNotFound")
    return items[0]["snippet"]["title"]


def comment_pages(video_id, seen, limit=None):
    """Yield the comments we do not have yet, newest first, one page (up to 100) at a time.

    limit=None  normal check: stop as soon as a page reaches comments we already have.
    limit=N     first read of a video: keep going through the newest N comments.
    """
    page_token, read = None, 0
    while True:
        data = api_get(
            "commentThreads",
            part="snippet",
            videoId=video_id,
            order="time",
            maxResults=100 if limit is None else min(100, limit - read),
            textFormat="plainText",
            pageToken=page_token,
        )
        items = data.get("items", [])
        read += len(items)
        fresh = [item for item in items if item["snippet"]["topLevelComment"]["id"] not in seen]
        yield fresh
        page_token = data.get("nextPageToken")
        if not page_token or not items:
            return
        if limit is None and len(fresh) < len(items):
            return
        if limit is not None and read >= limit:
            return


def to_comment(item, video_id, video_title):
    """Keep only the fields the pipeline needs. No author names or channel ids are stored."""
    top = item["snippet"]["topLevelComment"]
    snippet = top["snippet"]
    return {
        "comment_id": top["id"],
        "video_id": video_id,
        "video_title": video_title,
        "text": snippet.get("textDisplay") or snippet.get("textOriginal") or "",
        "like_count": int(snippet.get("likeCount", 0)),
        "reply_count": int(item["snippet"].get("totalReplyCount", 0)),
        "published_at": snippet["publishedAt"],
        "source": "youtube",
    }


class Tracked:
    """What the collector remembers about one video while it runs."""

    def __init__(self, doc, seen):
        self.added_at = doc["added_at"]  # changes when somebody adds the video again
        self.limit = doc.get("max_comments") or 500
        self.title = doc.get("title")
        self.seen = seen
        self.first_read = True
        self.next_check = 0.0


def seed_from_env(db, video_ids):
    """Put the videos from .env on the list, unless they are already there (or were removed)."""
    for video_id in video_ids:
        db.videos.update_one(
            {"_id": video_id},
            {"$setOnInsert": {"added_at": utcnow(), "max_comments": MAX_PAGES * 100, "state": "waiting"}},
            upsert=True,
        )


def check_video(db, video_id, video):
    """Read one video's new comments and send them to Kafka, page by page."""
    mine = {"_id": video_id, "added_at": video.added_at}  # no longer matches if it was removed meanwhile
    if video.title is None:
        video.title = fetch_title(video_id)
        db.videos.update_one(mine, {"$set": {"title": video.title}})
    if video.first_read:
        db.videos.update_one(mine, {"$set": {"state": "collecting", "collected": len(video.seen)}})

    new = 0
    for items in comment_pages(video_id, video.seen, video.limit if video.first_read else None):
        comments = [to_comment(item, video_id, video.title) for item in items]
        comments = [comment for comment in comments if comment["text"].strip()]
        publish(comments)
        video.seen.update(comment["comment_id"] for comment in comments)
        new += len(comments)
        result = db.videos.update_one(mine, {"$set": {"collected": len(video.seen)}})
        if result.matched_count == 0:
            return
        if video.first_read:
            set_status(db, "youtube")
    video.first_read = False
    db.videos.update_one(mine, {"$set": {"state": "ok", "error": None, "checked_at": utcnow()}})
    log(f"{video_id}: {new} new comment(s)")


def youtube_round(db, tracked):
    """Go through the video list once. Returns how many seconds to wait before the next round."""
    # comments of removed videos can still arrive from Kafka for a while, so keep clearing them
    removed = [doc["_id"] for doc in db.videos.find({"state": "removed"})]
    if removed:
        db.comments.delete_many({"video_id": {"$in": removed}})
    db.comments.delete_many({"source": "sample"})  # left over from demo mode

    docs = list(db.videos.find({"state": {"$ne": "removed"}}).sort("added_at", 1))
    for video_id in set(tracked) - {doc["_id"] for doc in docs}:
        del tracked[video_id]
    set_status(db, "youtube")

    # one check costs one quota unit, so check less often when there are many videos
    interval = max(POLL_SECONDS, len(docs) * 86400 / DAILY_POLL_BUDGET)
    for doc in docs:
        video_id = doc["_id"]
        video = tracked.get(video_id)
        if video is None or video.added_at != doc["added_at"]:
            # comments that are already analysed do not have to be sent again
            seen = {c["_id"] for c in db.comments.find({"video_id": video_id}, {"_id": 1})}
            video = tracked[video_id] = Tracked(doc, seen)
        if time.time() < video.next_check:
            continue
        video.next_check = time.time() + interval
        mine = {"_id": video_id, "added_at": video.added_at}
        try:
            check_video(db, video_id, video)
        except SkipVideo as reason:
            log(f"{video_id}: cannot be read ({reason})")
            db.videos.update_one(mine, {"$set": {"state": "error", "error": SKIP_REASONS[str(reason)]}})
            video.next_check = float("inf")  # adding it again on the dashboard retries it
        except QuotaExceeded as reason:
            log(f"YouTube quota reached ({reason}) - pausing for 15 minutes")
            video.next_check = 0
            set_status(db, "quota", "YouTube's daily limit is used up. Collecting continues by itself after it resets.")
            return 900
        except BadKey as error:
            log(f"YouTube does not accept the API key: {error}")
            video.next_check = 0
            set_status(db, "bad_key", "YouTube does not accept the API key. A new key can take 5 minutes to work, "
                                      "and YouTube Data API v3 must be enabled for it.")
            return 30
        except PyMongoError:
            raise
        except Exception as error:  # network hiccup, Kafka not ready yet, ...
            # the request address contains the API key, so it must never reach the log
            log(f"{video_id}: {str(error).replace(API_KEY, '***')} - will try again")
            video.next_check = time.time() + 15
            db.videos.update_one(mine, {"$set": {"state": "retrying", "error": "Connection problem - trying again"}})
    return CHECK_LIST_SECONDS


def run_youtube(db, video_ids):
    log("ready - add videos on the dashboard: http://localhost:8501")
    seed_from_env(db, video_ids)
    tracked = {}
    while True:
        try:
            wait = youtube_round(db, tracked)
        except PyMongoError as error:
            log(f"MongoDB problem: {error} - will try again")
            wait = 5
        time.sleep(wait)


# ------------------------------------------------------------------ demo mode (made-up data)

DEMO_VIDEOS = {
    # video id: (title, chance of a positive / neutral / negative comment)
    "demo-video-1": ("Demo video 1 - product launch (sample data)", (0.60, 0.25, 0.15)),
    "demo-video-2": ("Demo video 2 - tutorial (sample data)", (0.40, 0.40, 0.20)),
    "demo-video-3": ("Demo video 3 - controversial update (sample data)", (0.20, 0.30, 0.50)),
}

DEMO_TEXT = {
    "positive": [
        "This is honestly the best explanation I have seen, thank you so much!",
        "Loved every second of this video, great work as always",
        "Amazing quality, the editing keeps getting better and better",
        "This helped me a lot with my project, really appreciate it",
        "Brilliant! Subscribed straight away",
        "The new design looks fantastic, well done to the whole team",
        "So happy with this update, it works perfectly for me",
        "What a wonderful video, clear and super helpful",
    ],
    "neutral": [
        "What software did you use to record this?",
        "Is there a part two coming next week?",
        "I watched this on my phone during the bus ride",
        "The video is about twelve minutes long",
        "Which camera is that in the background?",
        "Can you share the link from the description again?",
        "First time watching this channel",
        "Timestamp 3:45 is where the main topic starts",
    ],
    "negative": [
        "This update is terrible, everything is slower now",
        "Really disappointed, the audio quality is awful",
        "Worst video on this channel so far, total waste of time",
        "The new price is ridiculous, I am cancelling my subscription",
        "It keeps crashing, this is so frustrating",
        "Misleading title, the video never answers the question",
        "I hate the new layout, please bring the old one back",
        "Very poor support, nobody replied to my complaint",
    ],
}


def run_demo(db):
    log("DEMO mode - publishing made-up sample comments (set YOUTUBE_API_KEY for real data)")
    moods = ["positive", "neutral", "negative"]
    while True:
        # one minute in every five is a "bad minute" so the negative-spike alert can be seen
        bad_minute = int(time.time() // 60) % 5 == 4
        comments = []
        for _ in range(random.randint(3, 8)):
            video_id = random.choice(list(DEMO_VIDEOS))
            title, weights = DEMO_VIDEOS[video_id]
            mood = random.choices(moods, weights=(0.15, 0.20, 0.65) if bad_minute else weights)[0]
            comments.append({
                "comment_id": f"demo-{uuid.uuid4().hex[:16]}",
                "video_id": video_id,
                "video_title": title,
                "text": random.choice(DEMO_TEXT[mood]),
                "like_count": random.randint(0, 40),
                "reply_count": random.randint(0, 5),
                "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source": "sample",
            })
        publish(comments)
        set_status(db, "demo")
        log(f"published {len(comments)} sample comment(s)")
        time.sleep(5)


if __name__ == "__main__":
    database = MongoClient(MONGO_URI)[MONGO_DB]
    if API_KEY:
        run_youtube(database, parse_video_ids(os.getenv("VIDEO_IDS", "")))
    else:
        run_demo(database)
