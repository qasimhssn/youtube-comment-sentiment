"""The app: three pages, chosen in the menu at the top.

live.py       find videos, follow the analysis, see the results
accuracy.py   label comments by hand and measure how often the models are right
speed.py      measure how fast Spark and the model work on this computer
"""
import streamlit as st

st.set_page_config(page_title="YouTube comment sentiment", layout="wide")
st.navigation(
    [
        st.Page("live.py", title="Dashboard", icon=":material/monitoring:", default=True),
        st.Page("accuracy.py", title="Accuracy check", icon=":material/fact_check:"),
        st.Page("speed.py", title="Speed test", icon=":material/speed:"),
    ],
    position="top",
).run()
