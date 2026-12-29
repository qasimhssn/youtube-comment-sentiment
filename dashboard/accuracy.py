"""Page "Accuracy check": how often is the model right?

Two independent tests:
  Public test data   tweets that were labelled by people for a research project. Nobody has to label anything:
                     the Spark job (spark/benchmark.py) trains our own model on them and compares three models.
  Our own comments   people label some of the YouTube comments in the app. They are picked at random once and stored
                     in MongoDB (collection `label_set`). While labelling, the model's answer is not shown, so it
                     cannot influence the person. The Spark job adds the answers of VADER by itself.
"""
import random
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pymongo import ReturnDocument

from common import INK, INK_SOFT, SURFACE, get_database, plain, show, styled
from metrics import CLASSES, compare_models, evaluate

GOAL = 200          # comments to label
FEW = 30            # below this many labels the results come with a warning
ROW_HEIGHT = 76  # table rows with comments: room for about three lines
MODELS = {
    "roberta": "RoBERTa (used in the app)",
    "spark": "Our own Spark model",
    "vader": "VADER (rule-based)",
}

db = get_database()
labels = db["label_set"]


def pick_comments():
    """Choose the comments at random. The model's answer is stored next to them, but not shown."""
    ids = [doc["_id"] for doc in db.comments.find({"source": "youtube"}, {"_id": 1})]
    chosen = random.sample(ids, min(GOAL, len(ids)))
    comments = {doc["_id"]: doc for doc in db.comments.find({"_id": {"$in": chosen}})}
    labels.delete_many({})
    labels.insert_many([
        {
            "_id": id_, "order": number, "text": comments[id_]["text"], "video_title": comments[id_]["video_title"],
            "model": comments[id_]["sentiment"], "confidence": comments[id_]["confidence"],
            "label": None, "labelled_by": None, "reserved_by": None, "reserved_at": None,
        }
        for number, id_ in enumerate(chosen) if id_ in comments
    ])


def next_comment(name):
    """The next comment for this person. It is reserved for 10 minutes, so two people never get the same one."""
    now = datetime.now(timezone.utc)
    mine = labels.find_one({"label": None, "reserved_by": name}, sort=[("order", 1)])
    if mine:
        return mine
    return labels.find_one_and_update(
        {"label": None, "$or": [{"reserved_by": None}, {"reserved_at": {"$lt": now - timedelta(minutes=10)}}]},
        {"$set": {"reserved_by": name, "reserved_at": now}},
        sort=[("order", 1)], return_document=ReturnDocument.AFTER,
    )


def save_label(comment_id, label, name):
    labels.update_one(
        {"_id": comment_id},
        {"$set": {"label": label, "labelled_by": name, "labelled_at": datetime.now(timezone.utc)}},
    )
    st.session_state["last_labelled"] = comment_id


def undo():
    labels.update_one({"_id": st.session_state.pop("last_labelled")}, {"$set": {"label": None, "labelled_by": None}})


def start_over():
    labels.delete_many({})
    st.session_state.pop("last_labelled", None)


def request_benchmark():
    db.tasks.update_one(
        {"_id": "benchmark"},
        {"$set": {
            "state": "requested", "error": None, "step": "", "done": 0, "total": 0,
            "updated_at": datetime.now(timezone.utc),
        }},
        upsert=True,
    )


# ------------------------------------------------------------------ results, used by both tests

def confusion_chart(confusion):
    """Rows: what people said. Columns: what the model said. Darker = more comments."""
    numbers = [[confusion[real][guess] for guess in CLASSES] for real in CLASSES]
    highest = max(max(row) for row in numbers) or 1
    names = [name.capitalize() for name in CLASSES]
    fig = go.Figure(go.Heatmap(
        z=numbers, x=[f"Model: {name}" for name in names], y=[f"People: {name}" for name in names],
        colorscale=[[0, "#d3dae1"], [1, "#3672b0"]], zmin=0, zmax=highest, showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y}<br>%{x}<br><b>%{z}</b> comments<extra></extra>",
    ))
    for y, row in enumerate(numbers):
        for x, number in enumerate(row):
            fig.add_annotation(
                x=x, y=y, text=str(number), showarrow=False,
                font=dict(size=16, color="#ffffff" if number > highest * 0.6 else INK),
            )
    styled(fig, 280)
    fig.update_xaxes(side="top", showgrid=False, showline=False, tickfont=dict(color=INK_SOFT))
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    fig.update_layout(plot_bgcolor=SURFACE)
    return fig


def model_cards(results):
    """results: {model name: numbers from metrics.evaluate}"""
    for column, (model, result) in zip(st.columns(len(results)), results.items()):
        with column.container(border=True):
            st.markdown(f"##### {MODELS[model]}")
            if result["n"] == 0:
                st.caption("Being calculated, look again in a few seconds.")
                continue
            left, right = st.columns(2)
            left.metric("Accuracy", f"{result['accuracy']:.0%}", help="Share of texts where people and the model agree")
            right.metric("Macro F1", f"{result['macro_f1']:.2f}", help="Average F1 of the three classes, 1 is perfect")
            st.caption(
                f"{result['correct']:,} of {result['n']:,} right. With this many labels the true accuracy "
                f"is most likely between {result['low']:.0%} and {result['high']:.0%}."
            )


def details(results, key):
    """Confusion matrix of the first model and the scores per class of all models."""
    first = next(iter(results))
    left, right = st.columns(2)
    with left:
        st.markdown(f"##### Where {MODELS[first].split(' (')[0]} is right and wrong")
        st.caption("The diagonal from top left to bottom right shows the correct answers.")
        show(confusion_chart(results[first]["confusion"]), f"confusion-{key}")
    with right:
        st.markdown("##### Scores per class")
        number = st.column_config.NumberColumn(format="%.2f")
        st.dataframe(
            pd.DataFrame([
                {"Model": MODELS[model].split(" (")[0], "Class": name.capitalize(), "Precision": row["precision"],
                 "Recall": row["recall"], "F1": row["f1"], "Labelled": row["comments"]}
                for model, result in results.items() if result["n"] for name, row in result["per_class"].items()
            ]),
            width="stretch", hide_index=True, column_config={"Precision": number, "Recall": number, "F1": number},
        )


# ------------------------------------------------------------------ the parts of the page

@st.fragment(run_every=3)
def benchmark_part():
    task = db.tasks.find_one({"_id": "benchmark"}) or {}
    state = task.get("state")
    st.write(
        "The test uses TweetEval, a public collection of tweets labelled by people. Spark first trains our own model "
        "on 45,615 of them. Then three models label 1,000 other tweets, and the app compares the answers with the "
        "labels people gave. You do not have to label anything."
    )
    st.button(
        "Run the comparison again" if task.get("answers") else "Run the comparison", type="primary",
        disabled=state in ("requested", "running"), on_click=request_benchmark,
        help="Takes roughly 5 minutes. New comments wait until it is done.",
    )
    if state == "requested":
        st.info("Spark finishes its current batch first, then the test starts.", icon=":material/hourglass_empty:")
        return
    if state == "running":
        st.progress(task["done"] / max(task["total"], 1), text=task.get("step") or "Working")
        return
    if state == "error":
        st.error(task.get("error") or "The test did not work.", icon=":material/error:")
    if not task.get("answers"):
        return
    results = {
        model: evaluate(list(zip(task["people"], task["answers"][model]))) for model in MODELS if model in task["answers"]
    }
    model_cards(results)
    details(results, "public")
    st.caption(
        f"Our own model: word counts (TF-IDF) and logistic regression in Spark MLlib, trained on {task['train_size']:,} "
        f"tweets in {task['train_seconds']:.0f} seconds. The 1,000 test tweets were not used for training. "
        "Keep in mind: these are tweets, not YouTube comments, and RoBERTa was tuned on tweets from the same collection."
    )


def labelling_part(done, total):
    st.progress(done / total, text=f"{done} of {total} comments labelled")
    name = st.text_input("Your name", key="labeller", placeholder="Type your name to start", max_chars=40).strip()
    if not name:
        return
    comment = next_comment(name)
    if comment is None:
        st.success("Nothing left to label. Thank you!", icon=":material/check_circle:")
    else:
        with st.container(border=True):
            st.caption(f"Comment on: {plain(comment['video_title'])}")
            # the whole comment, in smaller letters when it is long
            size = "####" if len(comment["text"]) < 250 else "#####"
            st.markdown(f"{size} {plain(comment['text'])}")
            original = db.comments.find_one({"_id": comment["_id"]}, {"video_id": 1})
            if original:
                link = f"https://www.youtube.com/watch?v={original['video_id']}&lc={comment['_id']}"
                st.caption(f"[See it on YouTube]({link})")
        st.markdown("**What is the overall tone of the comment above?**")
        choices = (
            ("Negative", "negative", "1"), ("Neutral", "neutral", "2"), ("Positive", "positive", "3"),
            ("Can't tell", "unclear", "4"),
        )
        for column, (text, label, key) in zip(st.columns(4), choices):
            column.button(
                text, key=f"label-{label}", shortcut=key, width="stretch",
                on_click=save_label, args=(comment["_id"], label, name),
            )
    if "last_labelled" in st.session_state:
        st.button("Undo my last answer", type="tertiary", icon=":material/undo:", on_click=undo)
    st.markdown(
        "- **Positive:** happy, thankful, impressed, praising\n"
        "- **Negative:** angry, sad, disappointed, criticising\n"
        "- **Neutral:** a question, a fact, a joke without a clear side, or good and bad in balance\n"
        "- **Can't tell:** a language you do not read, or it makes no sense alone (not counted)"
    )
    st.caption(
        "Judge only the words of the comment, not whether you agree with it. It does not have to be about the video. "
        "Go with your first impression. Keys 1 to 4 work too."
    )
    people = pd.DataFrame(labels.aggregate([
        {"$match": {"label": {"$ne": None}}}, {"$group": {"_id": "$labelled_by", "n": {"$sum": 1}}}, {"$sort": {"n": -1}},
    ]))
    if not people.empty:
        with st.expander("Who labelled how many"):
            st.dataframe(people.rename(columns={"_id": "Name", "n": "Comments"}), hide_index=True)


def results_part():
    main, vader = compare_models(db)
    if main["n"] == 0:
        st.info("Results appear as soon as the first comment is labelled.", icon=":material/hourglass_empty:")
        return
    if main["n"] < FEW:
        st.warning(
            f"Early result from only {main['n']} labelled comment(s). It can still change a lot with every new label.",
            icon=":material/info:",
        )
    results = {"roberta": main, "vader": vader}
    model_cards(results)
    details(results, "own")
    wrong = list(labels.find({"label": {"$in": CLASSES}}))
    wrong = [doc for doc in wrong if doc["label"] != doc["model"]]
    st.markdown("##### Comments RoBERTa got wrong")
    if not wrong:
        st.caption("None so far.")
        return
    wrong.sort(key=lambda doc: -doc["confidence"])
    st.caption("Sorted by how sure the model was. Good material for explaining its weak spots.")
    st.dataframe(
        pd.DataFrame([
            {"People": doc["label"], "RoBERTa": doc["model"], "Confidence": doc["confidence"], "Comment": doc["text"]}
            for doc in wrong
        ]),
        width="stretch", hide_index=True, row_height=ROW_HEIGHT,
        column_config={
            "Confidence": st.column_config.NumberColumn(format="%.2f"), "Comment": st.column_config.TextColumn(width="large"),
        },
    )


def own_comments_part():
    total = labels.count_documents({})
    if total == 0:
        available = db.comments.count_documents({"source": "youtube"})
        if available == 0:
            st.info("Analyse a video on the Dashboard page first.", icon=":material/hourglass_empty:")
        else:
            st.write(
                f"The app picks {min(GOAL, available)} random comments for you to label. Results show from the first "
                "label on, so you can stop whenever you like."
            )
            st.button("Pick the comments", type="primary", on_click=pick_comments)
        return
    done = labels.count_documents({"label": {"$ne": None}})
    tab_label, tab_results = st.tabs(["Label comments", "Results"])
    with tab_label:
        labelling_part(done, total)
    with tab_results:
        results_part()
    with st.popover("Start over"):
        st.write(f"Delete all {done} labels and pick new comments?")
        st.button("Yes, delete the labels", on_click=start_over)


# ------------------------------------------------------------------ page

st.title("Accuracy check")
st.write("How often is the model right? Both tests compare its answers with labels given by people.")
tab_public, tab_own = st.tabs(["Public test data (automatic)", "Our own comments (by hand)"])
with tab_public:
    benchmark_part()
with tab_own:
    own_comments_part()
