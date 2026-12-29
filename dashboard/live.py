"""Page "Dashboard" (step 6 of the pipeline): a live dashboard over the analysed comments stored in MongoDB.

Videos are found (YouTube search), added and removed here too: the list is saved in MongoDB
(collection `videos`), where the collector picks it up within a few seconds.

MongoDB does the counting (aggregation pipelines), pandas only reshapes the small results,
and Plotly draws them. The part below the filters re-runs by itself every few seconds.
"""
import os
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from pymongo.errors import PyMongoError

from common import COLORS, DISPLAY_TZ, INK, SENTIMENTS, SURFACE, get_database, plain, shorten, show, styled
from phrases import telling_phrases

YOUTUBE_API = "https://www.googleapis.com/youtube/v3"
API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
ALERT_WINDOW = 50  # the alert looks at this many of the newest comments
ROW_HEIGHT = 76  # table rows with comments: room for about three lines

TIME_RANGES = {
    "All time": None,
    "Last hour": timedelta(hours=1),
    "Last 24 hours": timedelta(days=1),
    "Last 7 days": timedelta(days=7),
}
# how many comments to read when a video is added
AMOUNTS = {"Newest 500 (quick)": 500, "Newest 2,000": 2000, "All (up to 20,000)": 20000}
REFRESH = {"Every 10 seconds": 10, "Every 30 seconds": 30, "Off": None}
# possible widths of one bar in the time chart: pandas name -> (name on screen, length)
BUCKETS = {
    "1min": ("minute", timedelta(minutes=1)),
    "5min": ("5 minutes", timedelta(minutes=5)),
    "1h": ("hour", timedelta(hours=1)),
    "6h": ("6 hours", timedelta(hours=6)),
    "1D": ("day", timedelta(days=1)),
    "7D": ("week", timedelta(days=7)),
    "30D": ("30 days", timedelta(days=30)),
}


# ------------------------------------------------------------------ the list of videos

class YouTubeProblem(Exception):
    """Something the person should read, in plain words."""


def youtube_get(path, **params):
    try:
        response = requests.get(f"{YOUTUBE_API}/{path}", params={**params, "key": API_KEY}, timeout=20)
        data = response.json()
    except (requests.RequestException, ValueError):
        # "from None": the original error holds the request address, which contains the API key
        raise YouTubeProblem("Could not reach YouTube. Check the internet connection and try again.") from None
    if response.ok:
        return data
    error = data.get("error", {})
    reason = (error.get("errors") or [{}])[0].get("reason", "")
    if "quota" in reason.lower() or "limit" in reason.lower() or response.status_code == 429:
        raise YouTubeProblem("Today's YouTube searches are used up (100 a day). Pasting a video link still works.")
    if "api key" in error.get("message", "").lower() or reason == "accessNotConfigured":
        raise YouTubeProblem(
            "YouTube does not accept the API key. A new key can take 5 minutes to work, "
            "and YouTube Data API v3 must be enabled for it."
        )
    raise YouTubeProblem("YouTube could not answer this search. Try other words.")


def links_to_ids(text):
    """The video ids of all YouTube links in the text (none if it is just search words)."""
    found = re.findall(r"(?:[?&]v=|youtu\.be/|/shorts/|/live/|/embed/)([\w-]{11})(?![\w-])", text)
    return list(dict.fromkeys(found)) if "youtu" in text.lower() else []


@st.cache_data(ttl=timedelta(hours=6), show_spinner="Searching YouTube...")
def find_videos(text):
    """Search words or YouTube links -> list of videos. Remembered for 6 hours, so repeating a search is free."""
    ids = links_to_ids(text)
    if not ids:
        found = youtube_get(
            "search", part="snippet", q=text, type="video", maxResults=15,
            relevanceLanguage="en",  # the sentiment model reads English
        )
        ids = [item["id"]["videoId"] for item in found.get("items", [])]
    if not ids:
        return []
    details = youtube_get("videos", part="snippet,statistics", id=",".join(ids[:50]))
    by_id = {item["id"]: item for item in details.get("items", [])}
    videos = []
    for video_id in ids:
        if video_id not in by_id:
            continue
        snippet, numbers = by_id[video_id]["snippet"], by_id[video_id].get("statistics", {})
        pictures = snippet.get("thumbnails", {})
        videos.append({
            "id": video_id,
            "title": snippet["title"],
            "channel": snippet.get("channelTitle", ""),
            "posted": snippet.get("publishedAt", "")[:10],
            "picture": (pictures.get("medium") or pictures.get("high") or pictures.get("default") or {}).get("url"),
            "comments": int(numbers.get("commentCount", 0)),  # missing when comments are turned off
        })
    return videos


def add_video(db, video, max_comments):
    db.videos.update_one(
        {"_id": video["id"]},
        {"$set": {
            "title": video["title"], "added_at": datetime.now(timezone.utc), "max_comments": max_comments,
            "state": "waiting", "error": None,
        }},
        upsert=True,
    )


def remove_video(db, video_id):
    db.videos.update_one({"_id": video_id}, {"$set": {"state": "removed"}})
    db.comments.delete_many({"video_id": video_id})


def progress_of(video, analysed, model_loading):
    """-> (text, share done from 0 to 1 or None) for one video on the list."""
    state, collected = video.get("state"), video.get("collected") or 0
    if state == "error":
        return video.get("error") or "This video cannot be read", None
    if state == "retrying":
        return video.get("error") or "Trying again", None
    if state == "waiting":
        return "Waiting to start", 0.0
    if collected == 0:
        return ("Reading comments from YouTube", 0.0) if state == "collecting" else ("No comments yet", None)
    share = min(analysed / collected, 1.0)
    if state == "collecting":
        return f"Reading comments: {collected:,} so far, {analysed:,} analysed", share
    if analysed < collected:
        if model_loading:
            return f"{collected:,} comments ready, the sentiment model is still loading", share
        return f"Analysing: {analysed:,} of {collected:,} comments", share
    return f"Done: {analysed:,} comments analysed. New ones are added automatically", None


# ------------------------------------------------------------------ questions we ask MongoDB

def count_by_video(collection, match):
    """Table with one row per video and one column per sentiment (number of comments)."""
    rows = collection.aggregate([
        {"$match": match},
        {"$group": {"_id": {"video": "$video_title", "sentiment": "$sentiment"}, "comments": {"$sum": 1}}},
    ])
    frame = pd.DataFrame([{**row["_id"], "comments": row["comments"]} for row in rows])
    if frame.empty:
        return frame
    return (
        frame.pivot_table(index="video", columns="sentiment", values="comments", aggfunc="sum", fill_value=0)
        .reindex(columns=SENTIMENTS, fill_value=0)
    )


def count_over_time(collection, match, first, last):
    """Comments per time bucket and sentiment.

    MongoDB groups by minute (short time span) or hour, in UTC. pandas then moves the buckets
    to local time and widens them until the chart has at most about 60 bars.
    """
    short = (last - first) <= timedelta(hours=3)
    bucket = "%Y-%m-%dT%H:%M:00Z" if short else "%Y-%m-%dT%H:00:00Z"
    rows = collection.aggregate([
        {"$match": match},
        {"$group": {
            "_id": {
                "time": {"$dateToString": {"format": bucket, "date": "$published_at"}},
                "sentiment": "$sentiment",
            },
            "comments": {"$sum": 1},
        }},
    ])
    frame = pd.DataFrame([{**row["_id"], "comments": row["comments"]} for row in rows])
    frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
    wide = (
        frame.pivot_table(index="time", columns="sentiment", values="comments", aggfunc="sum", fill_value=0)
        .reindex(columns=SENTIMENTS, fill_value=0)
    )
    span = wide.index.max() - wide.index.min()
    steps = ["1min", "5min"] if short else ["1h", "6h", "1D", "7D", "30D"]
    step = next((s for s in steps if span / BUCKETS[s][1] <= 60), steps[-1])
    return wide.resample(step).sum(), step


def top_words(collection, match, sentiment, limit=10):
    """The most used keywords in comments of one sentiment (Spark stored them in `tokens`)."""
    rows = collection.aggregate([
        {"$match": {**match, "sentiment": sentiment}},
        {"$unwind": "$tokens"},
        {"$group": {"_id": "$tokens", "times_used": {"$sum": 1}}},
        {"$sort": {"times_used": -1, "_id": 1}},
        {"$limit": limit},
    ])
    return pd.DataFrame(
        [{"word": row["_id"], "times_used": row["times_used"]} for row in rows],
        columns=["word", "times_used"],
    )


# ------------------------------------------------------------------ charts

def split_chart(counts):
    """One bar per video: negative share to the left, positive to the right, neutral centred in the middle."""
    share = counts.div(counts.sum(axis=1), axis=0) * 100
    totals = counts.sum(axis=1)
    if len(counts) > 1:
        share.loc["All selected videos"] = counts.sum() / counts.to_numpy().sum() * 100
        totals.loc["All selected videos"] = counts.to_numpy().sum()
    share, totals = share.iloc[::-1], totals.iloc[::-1]  # Plotly draws the first row at the bottom
    videos = list(share.index)
    half_neutral = share["neutral"] / 2

    # (sentiment, where the segment starts, how far it runs): neutral straddles the centre line
    segments = [
        ("negative", -half_neutral, -share["negative"]),
        ("neutral", -half_neutral, share["neutral"]),
        ("positive", half_neutral, share["positive"]),
    ]
    fig = go.Figure()
    for sentiment, start, length in segments:
        pole = sentiment != "neutral"
        fig.add_bar(
            y=videos, x=length, base=start, orientation="h", name=sentiment.capitalize(),
            marker=dict(
                color=COLORS[sentiment],
                line=dict(color=SURFACE, width=2),  # white gap between neighbouring segments
                cornerradius=4 if pole else 0,      # only the two outer ends are rounded
            ),
            text=[f"{value:.0f}%" for value in share[sentiment]] if pole else None,
            textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color="#ffffff"),
            customdata=list(zip(share[sentiment], (share[sentiment] / 100 * totals).round(), videos)),
            hovertemplate="<b>%{customdata[0]:.0f}%</b> " + sentiment
                          + " (%{customdata[1]:,.0f} comments)<br>%{customdata[2]}<extra></extra>",
        )
    reach = (half_neutral + share[["negative", "positive"]].max(axis=1)).max()
    fig.update_layout(barmode="overlay", bargap=0.45)
    fig.update_xaxes(visible=False, range=[-reach * 1.02, reach * 1.02])
    styled(fig, 70 + 44 * len(videos))
    fig.update_yaxes(
        tickmode="array", tickvals=videos, ticktext=[shorten(video) for video in videos],
        showgrid=False, showline=False,
    )
    return fig


def trend_chart(trend, step):
    """Stacked columns: how many comments were posted in each time bucket, split by sentiment."""
    fig = go.Figure()
    for sentiment in SENTIMENTS:  # negative sits on the baseline, positive on top
        fig.add_bar(
            x=trend.index, y=trend[sentiment], name=sentiment.capitalize(),
            marker=dict(color=COLORS[sentiment], line=dict(color=SURFACE, width=1)),
            hovertemplate="<b>%{y:,}</b> " + sentiment + "<extra></extra>",
        )
    # always leave room for at least 30 buckets, so a few bars do not turn into wide blocks
    width = BUCKETS[step][1]
    last = trend.index.max()
    start = min(trend.index.min(), last - 29 * width)
    fig.update_layout(barmode="stack", bargap=0.3, hovermode="x unified")
    fig.update_xaxes(range=[start - width / 2, last + width / 2], showgrid=False, hoverformat="%d %b %Y, %H:%M")
    fig.update_yaxes(rangemode="tozero", dtick=1 if trend.sum(axis=1).max() <= 5 else None)
    return styled(fig, 320)


def words_chart(words, color):
    words = words.iloc[::-1]  # most used word on top
    fig = go.Figure(go.Bar(
        x=words["times_used"], y=words["word"], orientation="h", marker=dict(color=color),
        text=words["times_used"], textposition="outside", textfont=dict(color=INK), cliponaxis=False,
        hovertemplate="<b>%{x:,}</b> times: %{y}<extra></extra>",
    ))
    fig.update_layout(bargap=0.4, showlegend=False)
    fig.update_xaxes(visible=False, range=[0, words["times_used"].max() * 1.12])
    fig.update_yaxes(showgrid=False)
    return styled(fig, 44 + 30 * len(words))


# ------------------------------------------------------------------ page

st.title("YouTube comment sentiment")

db = get_database()
collection = db["comments"]

# Persistent negative sentiment alert history
alerts_collection = db["sentiment_alerts"]


def known_titles():
    return sorted(title for title in collection.distinct("video_title") if title)

def save_sentiment_alert(negative_share, alert_level, comment_count, latest):
    """Save a new negative sentiment spike without duplicating active alerts."""

    video_titles = sorted({
        comment.get("video_title", "Unknown video")
        for comment in latest
    })

    alert_key = "|".join(video_titles) or "all-videos"

    state_collection = db["sentiment_alert_state"]

    state = state_collection.find_one({"_id": alert_key})

    if state and state.get("active", False):
        return

    alert = {
        "scope": alert_key,
        "videos": video_titles,
        "negative_percentage": round(negative_share, 2),
        "threshold": alert_level,
        "comment_count": comment_count,
        "detected_at": datetime.now(timezone.utc),
    }

    alerts_collection.insert_one(alert)

    state_collection.update_one(
        {"_id": alert_key},
        {"$set": {"active": True}},
        upsert=True,
    )


def reset_sentiment_alert(alert_key):
    """Reset an alert state when sentiment returns to normal."""

    db["sentiment_alert_state"].update_one(
        {"_id": alert_key},
        {"$set": {"active": False}},
        upsert=True,
    )


try:
    video_titles = known_titles()
except PyMongoError:
    st.error("The database is not running. Double-click start.bat and refresh this page.", icon=":material/error:")
    st.stop()

# ---- find a video on YouTube and add it with one click
def close_results():
    st.session_state["search"] = ""


def search_area():
    field_text, field_button, field_amount = st.columns([4, 1, 1.6], vertical_alignment="bottom")
    text = field_text.text_input(
        "Find a YouTube video", key="search", disabled=not API_KEY,
        placeholder="Type a topic, a channel or a video title",
    ).strip()
    # leaving the text box already starts the search; the button is there because people look for one
    field_button.button("Search", type="primary", width="stretch", disabled=not API_KEY)
    amount = field_amount.selectbox(
        "Comments to read", list(AMOUNTS),
        help="Analysing takes roughly 1.5 minutes per 500 comments on a laptop.",
    )
    if not text or not API_KEY:
        return
    try:
        results = find_videos(text)
    except YouTubeProblem as problem:
        st.error(str(problem), icon=":material/error:")
        return

    with_comments = [video for video in results if video["comments"] > 0][:8]
    if not with_comments:
        st.info("No videos with comments found. Try other words.", icon=":material/search_off:")
        return
    on_list = {doc["_id"] for doc in db.videos.find({"state": {"$ne": "removed"}}, {"_id": 1})}
    with st.container(border=True):
        heading, close = st.columns([6, 1], vertical_alignment="center")
        heading.markdown("##### Pick a video")
        close.button("Close", width="stretch", on_click=close_results)
        for start in range(0, len(with_comments), 4):
            for column, video in zip(st.columns(4), with_comments[start:start + 4]):
                with column:
                    if video["picture"]:
                        st.image(video["picture"], width="stretch")
                    st.markdown(f"**{plain(shorten(video['title'], 55))}**")
                    st.caption(f"{plain(video['channel'])} · {video['posted']} · {video['comments']:,} comments")
                    added = video["id"] in on_list
                    if st.button(
                        "Added" if added else "Analyse", key=f"add-{video['id']}", disabled=added, width="stretch",
                        icon=":material/check:" if added else None,
                    ):
                        add_video(db, video, AMOUNTS[amount])
                        st.rerun()


search_area()


@st.fragment(run_every=3)
def video_list():
    """The videos being followed, with live progress."""
    status = {doc["_id"]: doc for doc in db.status.find()}
    collector = status.get("collector", {})
    model_loading = status.get("spark", {}).get("state") != "ready"
    listed = list(db.videos.find({"state": {"$ne": "removed"}}).sort("added_at", -1))

    if collector.get("mode") == "demo":
        st.warning(
            "Demo mode: no YouTube API key is set, so searching is switched off. Close this page, double-click "
            "stop.bat, then start.bat, and paste your key when it asks.",
            icon=":material/key:",
        )
    elif collector.get("mode") in ("quota", "bad_key"):
        st.warning(collector["message"], icon=":material/key:")

    for video in listed:
        analysed = collection.count_documents({"video_id": video["_id"]})
        text, share = progress_of(video, analysed, model_loading)
        with st.container(border=True):
            info, button = st.columns([6, 1], vertical_alignment="center")
            # plain st.text for the title: it comes from YouTube and must not be read as markdown
            info.text(video.get("title") or f"Video {video['_id']}")
            info.caption(text)
            if share is not None:
                info.progress(share)
            with button.popover("Remove", width="stretch"):
                st.write("Remove this video and its analysed comments?")
                if st.button("Yes, remove", key=f"remove-{video['_id']}"):
                    remove_video(db, video["_id"])
                    st.rerun()

    # a video that just got its first comments has to appear in the filter below
    if known_titles() != video_titles:
        st.rerun()


video_list()

# one row of filters; everything below follows them
filter_videos, filter_range, filter_alert, filter_refresh = st.columns([3, 1.2, 1.4, 1.2])
# forget a selected video that has been removed in the meantime
st.session_state["videos"] = [title for title in st.session_state.get("videos", []) if title in video_titles]
videos = filter_videos.multiselect("Show", video_titles, placeholder="All videos", key="videos")
range_name = filter_range.selectbox("Comments posted", list(TIME_RANGES))
alert_level = filter_alert.number_input("Alert when negative reaches (%)", min_value=5, max_value=100, value=40, step=5)
refresh = filter_refresh.selectbox("Refresh", list(REFRESH))


@st.fragment(run_every=REFRESH[refresh])
def live_view():
    match = {}
    if videos:
        match["video_title"] = {"$in": videos}
    if TIME_RANGES[range_name]:
        match["published_at"] = {"$gte": datetime.now(timezone.utc) - TIME_RANGES[range_name]}

    counts = count_by_video(collection, match)
    if counts.empty:
        st.info(
            "No results yet. Search for a video above to start. Right after starting the app, the first "
            "results take a few minutes because the sentiment model has to load.",
            icon=":material/hourglass_empty:",
        )
        return

    latest = list(collection.find(match, {"tokens": 0}).sort("published_at", -1).limit(200))
    first = collection.find_one(match, sort=[("published_at", 1)])["published_at"]
    per_sentiment = counts.sum()
    total = int(per_sentiment.sum())

    if collection.count_documents({**match, "source": "sample"}, limit=1):
        st.warning(
            "This is made-up demo data from the collector's demo mode, not real YouTube comments.",
            icon=":material/science:",
        )


    # ---- alert: share of negative comments among the newest ones
    newest = latest[:ALERT_WINDOW]

    negative_share = (
        100 * sum(comment["sentiment"] == "negative" for comment in newest)
        / len(newest)
    )

    video_titles = sorted({
        comment.get("video_title", "Unknown video")
        for comment in newest
    })

    alert_key = "|".join(video_titles) or "all-videos"

    status = (
        f"{negative_share:.0f}% of the newest {len(newest)} comments "
        f"are negative (alert level: {alert_level}%)."
    )

    if negative_share >= alert_level:

        save_sentiment_alert(
            negative_share,
            alert_level,
            len(newest),
            newest,
        )

        st.error(
            f"Negative spike - {status}",
            icon=":material/warning:",
        )

    else:

        reset_sentiment_alert(alert_key)

        st.success(
            f"Normal - {status}",
            icon=":material/check_circle:",
        )

    # ---- headline numbers
    tiles = st.columns(5)
    tiles[0].metric("Comments analysed", f"{total:,}", border=True)
    for tile, sentiment in zip(tiles[1:4], ("positive", "neutral", "negative")):
        tile.metric(
            sentiment.capitalize(), f"{per_sentiment[sentiment] / total:.0%}",
            help=f"{int(per_sentiment[sentiment]):,} comments", border=True,
        )
    tiles[4].metric("Videos", f"{len(counts):,}", border=True)

    # ---- sentiment split per video  |  comments over time
    left, right = st.columns(2)
    with left:
        st.markdown("##### Sentiment split by video")
        st.caption("Share of each video's comments. Negative grows to the left, positive to the right.")
        show(split_chart(counts), "split")
        with st.expander("Show as table"):
            table = counts.rename(columns=str.capitalize).rename_axis(index="Video", columns=None).reset_index()
            st.dataframe(table, width="stretch", hide_index=True)
    with right:
        trend, step = count_over_time(collection, match, first, latest[0]["published_at"])
        st.markdown("##### Comments over time")
        st.caption(f"Comments posted per {BUCKETS[step][0]}, in {DISPLAY_TZ} time.")
        show(trend_chart(trend, step), "trend")
        with st.expander("Show as table"):
            table = trend.rename(columns=str.capitalize).rename_axis(index="Time", columns=None).reset_index()
            st.dataframe(table, width="stretch", hide_index=True)

    # ---- keywords
    left, right = st.columns(2)
    for column, sentiment in ((left, "positive"), (right, "negative")):
        with column:
            st.markdown(f"##### Most used words in {sentiment} comments")
            words = top_words(collection, match, sentiment)
            if words.empty:
                st.caption(f"No {sentiment} comments yet.")
            else:
                show(words_chart(words, COLORS[sentiment]), f"words-{sentiment}")

    # ---- phrases that are typical for happy and unhappy comments
    left, right = st.columns(2)
    for column, sentiment, title in ((left, "positive", "What people praise"), (right, "negative", "What people complain about")):
        with column:
            st.markdown(f"##### {title}")
            st.caption(f"Phrases that appear clearly more often in {sentiment} comments than in the others.")
            phrases = pd.DataFrame(telling_phrases(collection, match, sentiment))
            if phrases.empty:
                st.caption("Not enough comments yet to find typical phrases.")
            else:
                st.dataframe(
                    phrases, width="stretch", hide_index=True, row_height=ROW_HEIGHT,
                    column_config={"Most liked example": st.column_config.TextColumn(width="large")},
                )

    # ---- newest comments
    st.markdown("##### Newest comments")
    table = pd.DataFrame(latest)
    table["Posted"] = (
        pd.to_datetime(table["published_at"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.strftime("%d %b %Y, %H:%M")
    )
    table = table.rename(columns={
        "video_title": "Video", "sentiment": "Sentiment", "confidence": "Confidence",
        "like_count": "Likes", "text": "Comment",
    })
    st.dataframe(
        table[["Posted", "Video", "Sentiment", "Confidence", "Likes", "Comment"]],
        width="stretch", hide_index=True, row_height=ROW_HEIGHT,
        column_config={
            "Confidence": st.column_config.NumberColumn(format="%.2f"), "Comment": st.column_config.TextColumn(width="large"),
        },
    )

    st.caption(
        f"Showing the newest {len(latest)} of {total:,} comments. "
        f"Last refreshed {pd.Timestamp.now(tz=DISPLAY_TZ):%H:%M:%S}."
    )

    # ---- persistent negative sentiment alert history
    st.markdown("##### Negative sentiment alert history")

    alert_history = list(
        alerts_collection.find(
            {},
            {"_id": 0}
        ).sort("detected_at", -1).limit(50)
    )

    if alert_history:
        history_table = pd.DataFrame(alert_history)

        history_table["Detected at"] = (
            pd.to_datetime(history_table["detected_at"], utc=True)
            .dt.tz_convert(DISPLAY_TZ)
            .dt.strftime("%d %b %Y, %H:%M:%S")
        )

        history_table["Videos"] = history_table["videos"].apply(
            lambda names: ", ".join(names)
        )

        history_table = history_table.rename(columns={
            "negative_percentage": "Negative %",
            "threshold": "Alert threshold %",
            "comment_count": "Comments checked",
        })

        st.dataframe(
            history_table[
                ["Detected at", "Videos", "Negative %",
                 "Alert threshold %", "Comments checked"]
            ],
            width="stretch",
            hide_index=True,
        )

    else:
        st.info("No negative sentiment alerts have been recorded yet.")


live_view()
