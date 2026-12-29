"""Things all pages of the app share: the database connection, the colours and the chart style."""
import os
import re

import streamlit as st
from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "yt_sentiment")
DISPLAY_TZ = os.getenv("DISPLAY_TZ", "Asia/Karachi")

SENTIMENTS = ["negative", "neutral", "positive"]
# Medium-tone colour scheme: a soft grey-blue page with muted (not neon) chart colours.
# positive and negative are opposite poles (blue / red); neutral is the grey midpoint.
# SURFACE must match backgroundColor in .streamlit/config.toml.
COLORS = {"negative": "#c2514e", "neutral": "#98a2ad", "positive": "#3672b0"}
SURFACE, INK, INK_SOFT, GRID, AXIS = "#e3e7ec", "#1f2a37", "#4b5866", "#cdd4dc", "#98a2ad"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


@st.cache_resource
def get_database():
    return MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)[MONGO_DB]


def plain(text):
    """Text from YouTube, made safe to put inside markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|$~:<>-])", r"\\\1", text)


def shorten(text, limit=36):
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def styled(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=8, t=34, b=0),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK),
        legend=dict(orientation="h", x=0, y=1, yanchor="bottom", traceorder="normal", font=dict(color=INK_SOFT)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, align="left", font=dict(family=FONT, color=INK)),
        barcornerradius=4,
        uniformtext=dict(minsize=11, mode="hide"),  # a label that does not fit inside its bar is hidden
    )
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK_SOFT), automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})
