from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rul_pipeline import add_rul, predict, prepare, train

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a85"
LOCAL_CSV = Path(__file__).parent / "Battery Data.csv"

st.set_page_config(page_title="Battery RUL Dashboard", page_icon="🔋", layout="wide")
st.title("🔋 Li-ion Battery Remaining Useful Life")


@st.cache_data(show_spinner="Preparing data...")
def load(content):
    return prepare(pd.read_csv(BytesIO(content)))


@st.cache_resource(show_spinner="Training and comparing models (about a minute the first time)...")
def fit(data):
    return train(data)


def style(fig, x, y):
    fig.update_layout(xaxis_title=x, yaxis_title=y, height=400, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12))
    return fig


with st.sidebar:
    st.header("Settings")
    upload = st.file_uploader("Battery data (CSV)", type="csv")
    eol = st.slider("End of life (fraction of starting capacity)", 0.60, 0.85, 0.70, 0.01,
                    help="Changing this relabels RUL and retrains the models.")

if upload is not None:
    content = upload.getvalue()
elif LOCAL_CSV.exists():
    content = LOCAL_CSV.read_bytes()
else:
    st.info("Upload **Battery Data.csv** in the sidebar, or put it next to app.py.")
    st.stop()

try:
    data = add_rul(load(content), eol)
    res = fit(data)
except ValueError as err:
    st.error(str(err))
    st.stop()

n_total = data["battery_id"].nunique()
n_used = len(res["train_ids"]) + len(res["test_ids"])
dummy_mae = res["results"].loc["Dummy", "CV_MAE"]
chosen_mae = res["results"].loc[res["name"], "CV_MAE"]

if res["r2"] < 0 or chosen_mae >= dummy_mae:
    st.warning(f"**Treat predictions as experimental.** Test R² is {res['r2']:.2f} and the typical error is "
               f"{res['mae']:.0f} cycles. Only {n_used} of {n_total} batteries reach end of life, "
               "so the model has very little to learn from.")

battery_tab, perf_tab, why_tab = st.tabs(["Battery", "Model performance", "What the model uses"])

with battery_tab:
    ids = sorted(data["battery_id"].unique())
    battery = st.selectbox("Battery", ids, index=ids.index(res["test_ids"][0]))
    one = data[data["battery_id"] == battery].copy()

    if battery in res["test_ids"]:
        st.caption("Test battery: the model never saw it during training.")
    elif battery in res["train_ids"]:
        st.caption("Training battery: predictions here look better than they would on a new battery.")
    else:
        st.caption("This battery never reaches end of life in the data, so predictions cannot be checked.")

    first, last = int(one["cycle"].min()), int(one["cycle"].max())
    cycle = st.slider("Predict as of cycle", first, last, first if first == last else (first + last) // 2,
                      key=f"cycle_{battery}") if last > first else first
    now = one[one["cycle"] <= cycle].tail(1)
    row = now.iloc[0]
    reached = pd.notna(row["eol_cycle"]) and row["cycle"] >= row["eol_cycle"]

    a, b, c, d = st.columns(4)
    a.metric("Predicted RUL", "End of life" if reached else f"{predict(res['model'], now)[0]:.0f} cycles")
    b.metric("Actual RUL", f"{max(row['RUL'], 0):.0f} cycles" if pd.notna(row["RUL"]) else "Unknown")
    c.metric("State of health", f"{row['soh']:.1%}")
    d.metric("Capacity", f"{row['Capacity']:.3f} Ah")

    ranges = res["ranges"]
    outside = [f for f in ranges.columns
               if pd.notna(row[f]) and not ranges.loc["min", f] <= row[f] <= ranges.loc["max", f]]
    if outside and not reached:
        st.info("Outside the range seen in training, so less reliable: " + ", ".join(outside))

    fig = go.Figure()
    fig.add_scatter(x=one["cycle"], y=one["soh"], name="State of health", line=dict(color=BLUE, width=2))
    fig.add_hline(y=eol, line=dict(color=GREY, dash="dash"), annotation_text="End of life")
    fig.add_vline(x=row["cycle"], line=dict(color=GREY, width=1))
    st.plotly_chart(style(fig, "Discharge cycle", "State of health"), width="stretch")

    before = one if pd.isna(one["eol_cycle"].iloc[0]) else one[one["cycle"] <= one["eol_cycle"]]
    before = before.assign(predicted=predict(res["model"], before)) if len(before) else before
    if len(before):
        st.subheader("RUL over the battery's life")
        fig = go.Figure()
        fig.add_scatter(x=before["cycle"], y=before["predicted"], name="Predicted",
                        line=dict(color=BLUE, width=2))
        if before["RUL"].notna().any():
            fig.add_scatter(x=before["cycle"], y=before["RUL"], name="Actual",
                            line=dict(color=ORANGE, width=2))
        st.plotly_chart(style(fig, "Discharge cycle", "RUL (cycles)"), width="stretch")
        cols = ["battery_id", "cycle", "Capacity", "soh", "RUL", "predicted"]
        st.download_button("Download these predictions", before[cols].to_csv(index=False),
                           f"rul_battery_{battery}.csv", "text/csv")

with perf_tab:
    a, b, c, d = st.columns([1.6, 1, 1, 1])
    a.metric("Chosen model", res["name"])
    b.metric("Test MAE", f"{res['mae']:.1f} cycles")
    c.metric("Test RMSE", f"{res['rmse']:.1f} cycles")
    d.metric("Test R²", f"{res['r2']:.2f}")
    st.caption(f"Test batteries: {', '.join(map(str, res['test_ids']))}. "
               f"Training batteries: {', '.join(map(str, res['train_ids']))}.")

    left, right = st.columns(2)
    with left:
        st.subheader("Cross-validation error")
        table = res["results"].sort_values("CV_MAE", ascending=False)
        fig = go.Figure(go.Bar(x=table["CV_MAE"], y=table.index, orientation="h", marker_color=BLUE,
                               error_x=dict(type="data", array=table["std_error"], color=GREY)))
        st.plotly_chart(style(fig, "MAE in cycles (lower is better)", None), width="stretch")
    with right:
        st.subheader("Actual vs predicted (test)")
        test = res["test"]
        top = float(max(test["RUL"].max(), test["predicted"].max()))
        fig = go.Figure()
        for bid, color in zip(res["test_ids"], [BLUE, ORANGE, "#1baf7a"]):
            t = test[test["battery_id"] == bid]
            fig.add_scatter(x=t["RUL"], y=t["predicted"], mode="markers", name=f"Battery {bid}",
                            marker=dict(color=color, size=8))
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect",
                        line=dict(color=GREY, dash="dash"))
        st.plotly_chart(style(fig, "Actual RUL", "Predicted RUL"), width="stretch")
    st.dataframe(res["results"].round(2), width="stretch")

with why_tab:
    imp = res["importance"]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BLUE))
    st.plotly_chart(style(fig, "Increase in error when shuffled (cycles)", None), width="stretch")
    st.caption("Measured on the test batteries. With so few of them, the ranking is only a rough guide.")
    buf = BytesIO()
    joblib.dump(res["model"], buf)
    st.download_button("Download trained model", buf.getvalue(), "rul_model.joblib")