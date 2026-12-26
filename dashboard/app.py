from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Earthquake Risk Forecasting", layout="wide")

@st.cache_data
def load():
    quakes = pd.read_csv(ROOT / "data/processed/earthquakes_clean.csv")
    preds = pd.read_csv(ROOT / "data/processed/test_predictions.csv")
    metrics = pd.read_csv(ROOT / "reports/metrics.csv")
    return quakes, preds, metrics

quakes, preds, metrics = load()

st.title("🌍 Global Earthquake Risk Forecasting System")
st.write(
    "Historical data se estimate ki har 2°×2° cell mein agle saal M5.5+ "
    "earthquake ka relative risk kitna hai."
)
st.warning("Ye exact earthquake prediction nahi hai, sirf relative risk forecast hai.")

c1, c2, c3 = st.columns(3)
c1.metric("Earthquakes (1990-2025)", f"{len(quakes):,}")
c2.metric("Largest magnitude", quakes["mag"].max())
c3.metric("Test years", "2018-2025")

st.header("3D Risk Globe")
st.iframe(ROOT / "dashboard/globe.html", height=700)

st.header("Year-wise Analysis")
year = st.selectbox("Year", list(range(2025, 2017, -1)))

st.subheader("Actual earthquakes")
fig = px.scatter_geo(
    quakes[quakes["year"] == year],
    lat="latitude", lon="longitude", color="mag", hover_name="place",
)
st.plotly_chart(fig)

st.subheader("Top 5% riskiest cells (810)")
top = preds[preds["year"] == year].nlargest(810, "risk").copy()
top["latitude"] = (top["cell_id"] // 180) * 2 - 89
top["longitude"] = (top["cell_id"] % 180) * 2 - 179
st.dataframe(top[["latitude", "longitude", "risk", "target"]], hide_index=True)
st.caption("target = 1 matlab us saal us cell mein sach mein earthquake aaya.")

st.header("Model Performance: ML vs Baseline")
st.dataframe(metrics, hide_index=True)
st.write(
    "ML model ka ROC-AUC behtar hai, lekin top 5% recall mein baseline "
    "lagbhag barabar (thoda aage) hai."
)