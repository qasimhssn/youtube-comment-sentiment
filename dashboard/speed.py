"""Page "Speed test": starts the measurement in the Spark job (spark/speed_test.py) and shows the results."""
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import COLORS, DISPLAY_TZ, INK, get_database, show, styled

db = get_database()
GROUPS = {
    "workers": ("Spark workers side by side", "Comments per second. Each worker is a Spark task with its own copy of the model and one thread."),
    "batch_size": ("Comments the model reads at once", "Comments per second. One worker, only the batch size changes."),
}


def request_test():
    db.tasks.update_one(
        {"_id": "speed_test"},
        {"$set": {
            "state": "requested", "error": None, "step": "Waiting for Spark", "done": 0, "total": 0,
            "updated_at": datetime.now(timezone.utc),
        }},
        upsert=True,
    )


def speed_chart(rows):
    names, values = [row["name"] for row in rows], [row["per_second"] for row in rows]
    fig = go.Figure(go.Bar(
        x=names, y=values, marker=dict(color=COLORS["positive"]), width=0.45,
        text=[f"{value:.1f}" for value in values], textposition="outside", textfont=dict(color=INK), cliponaxis=False,
        hovertemplate="<b>%{y:.1f}</b> comments per second<extra></extra>",
    ))
    styled(fig, 280)
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(range=[0, max(values) * 1.15])
    return fig


def show_results(task):
    results = task.get("results") or []
    if not results:
        return
    by_group = {group: [row for row in results if row["group"] == group] for group in GROUPS}
    for column, (group, (title, note)) in zip(st.columns(2), GROUPS.items()):
        if by_group[group]:
            with column:
                st.markdown(f"##### {title}")
                st.caption(note)
                show(speed_chart(by_group[group]), f"speed-{group}")

    workers = by_group["workers"]
    if len(workers) > 1:
        best = max(workers, key=lambda row: row["per_second"])
        gain = best["per_second"] / workers[0]["per_second"]
        st.write(
            f"The fastest setting was {best['name']} worker(s): {gain:.1f} times the speed of one worker. "
            "Perfect scaling would make 2 workers 2.0 times and 4 workers 4.0 times as fast."
        )
    elif workers:
        st.caption("More workers were not tested: this computer has too little free memory or too few processor cores.")
    vader = next((row for row in results if row["group"] == "model"), None)
    if vader and workers:
        st.write(
            f"VADER handles {vader['per_second']:,.0f} comments per second with one worker, RoBERTa "
            f"{workers[0]['per_second']:.1f}. The Accuracy check page shows what that speed costs in quality."
        )
    with st.expander("Show as table"):
        st.dataframe(
            pd.DataFrame([{
                "Test": row["group"].replace("_", " "), "Model": "VADER" if row["engine"] == "vader" else "RoBERTa",
                "Workers": row["workers"], "Batch size": row["batch_size"], "Seconds": row["seconds"],
                "Comments per second": row["per_second"],
            } for row in results]),
            width="stretch", hide_index=True,
        )
    when = pd.Timestamp(task["started_at"]).tz_localize("UTC").tz_convert(DISPLAY_TZ)
    st.caption(
        f"{task['comments']} real comments per measurement, {task['cores']} processor cores and {task['memory_gb']} GB "
        f"free memory available to Docker, {when:%d %b %Y, %H:%M}. Loading the model is not included."
    )


@st.fragment(run_every=3)
def test_area():
    task = db.tasks.find_one({"_id": "speed_test"}) or {}
    state = task.get("state")
    busy = state in ("requested", "running")
    st.button(
        "Run the test again" if task.get("results") else "Run the speed test", type="primary", disabled=busy,
        on_click=request_test,
    )
    if state == "requested":
        st.info("Spark finishes its current batch first, then the test starts.", icon=":material/hourglass_empty:")
        return
    if state == "running":
        st.progress(task["done"] / max(task["total"], 1), text=f"{task.get('step', '')} ({task['done']} of {task['total']} done)")
    if state == "error":
        st.error(task.get("error") or "The test did not work.", icon=":material/error:")
    show_results(task)


st.title("Speed test")
st.write(
    "How many comments per second can Spark and the model handle on this computer? The same comments are analysed "
    "several times while one setting changes. It takes roughly 5 to 10 minutes. New comments wait until it is done, "
    "so plug in the laptop and leave it alone meanwhile."
)
test_area()
