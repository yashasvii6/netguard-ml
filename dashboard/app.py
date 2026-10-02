"""NetGuard-ML Dashboard — calls the live FastAPI backend for every prediction."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
DATA_DIR = Path("data/processed")

st.set_page_config(page_title="NetGuard-ML", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
.stApp { background-color: #0b0f14; color: #e6edf3; }
[data-testid="stSidebar"] { background-color: #0f1720; }
.kpi-card { background: linear-gradient(145deg, #121a24, #0d131b); border: 1px solid #1f2c38;
    border-radius: 10px; padding: 18px 20px; text-align: center; }
.kpi-value { font-size: 26px; font-weight: 700; color: #4fd1c5; }
.kpi-label { font-size: 12px; color: #8b98a5; text-transform: uppercase; letter-spacing: 0.5px; }
.risk-CRITICAL { color: #ff4040; font-weight: 800; }
.risk-HIGH { color: #ff9a3c; font-weight: 700; }
.risk-MEDIUM { color: #f5d547; font-weight: 700; }
.risk-LOW { color: #4fd1c5; font-weight: 700; }
h1, h2, h3 { color: #e6edf3 !important; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_test_data():
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_test = pd.read_parquet(DATA_DIR / "ybin_test.parquet")["binary_label"]
    return X_test, y_test


def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.ok, r.json()
    except requests.exceptions.RequestException as e:
        return False, str(e)


def predict_one(row: pd.Series) -> dict:
    features = {k: float(v) for k, v in row.items()}
    r = requests.post(f"{API_URL}/predict", json={"features": features}, timeout=30)
    r.raise_for_status()
    return r.json()


X_test, y_test = load_test_data()
api_ok, api_info = check_api()

st.sidebar.title("🛡️ NetGuard-ML")
if api_ok:
    st.sidebar.success(
        f"API connected — {api_info.get('feature_count', '?')} features loaded"
    )
else:
    st.sidebar.error(
        "API not reachable. Start it with:\n`python -m uvicorn api.main:app --reload`"
    )
page = st.sidebar.radio(
    "Navigate", ["Dashboard", "Traffic Analyzer", "Attack Analytics", "Model Info"]
)

# ---------- DASHBOARD ----------
if page == "Dashboard":
    st.title("Network Threat Overview")
    st.caption(
        "Metrics below are computed directly from the held-out test set (not live traffic)."
    )

    total = len(y_test)
    normal = int((y_test == 0).sum())
    attacks = int((y_test == 1).sum())

    cols = st.columns(4)
    for c, (label, value) in zip(
        cols,
        [
            ("Flows in Test Set", f"{total:,}"),
            ("Normal Traffic", f"{normal:,}"),
            ("Attacks", f"{attacks:,}"),
            ("Attack %", f"{attacks / total:.1%}"),
        ],
    ):
        c.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    fig = px.pie(
        names=["Normal", "Attack"],
        values=[normal, attacks],
        color_discrete_sequence=["#4fd1c5", "#ff5c5c"],
        hole=0.55,
        title="Traffic Composition (test set)",
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e6edf3")
    st.plotly_chart(fig, use_container_width=True)

# ---------- TRAFFIC ANALYZER ----------
elif page == "Traffic Analyzer":
    st.title("Traffic Analyzer")
    if not api_ok:
        st.error("Start the FastAPI server first — see sidebar.")
        st.stop()

    tab1, tab2 = st.tabs(["Live Sample Prediction", "CSV Upload (Batch)"])

    with tab1:
        st.write("Sends one real flow to the live `/predict` endpoint.")
        if st.button("🎲 Sample a random flow and classify it"):
            row = X_test.sample(1).iloc[0]
            with st.spinner("Calling API..."):
                result = predict_one(row)

            risk = result["risk_level"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediction", result["prediction"])
            c2.metric("Attack Type", result["attack_type"])
            c3.metric("Confidence", f"{result['class_confidence']:.1%}")
            c4.markdown(
                f'<div class="kpi-label">Risk Level</div>'
                f'<div class="risk-{risk}" style="font-size:22px">{risk} ({result["risk_score"]})</div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### Why? (SHAP top contributing features)")
            feat_df = pd.DataFrame(result["top_features"])
            fig = px.bar(
                feat_df,
                x="contribution",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={"ATTACK": "#ff5c5c", "NORMAL": "#4fd1c5"},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e6edf3",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.write(
            "Upload a CSV with the 63 model feature columns. Each row is sent to `/predict` individually."
        )
        file = st.file_uploader("Choose CSV", type="csv")
        max_rows = st.slider("Max rows to process (keeps the demo fast)", 10, 500, 50)
        if file and st.button("Run batch prediction"):
            batch = pd.read_csv(file).head(max_rows)
            missing = set(X_test.columns) - set(batch.columns)
            if missing:
                st.error(
                    f"Missing {len(missing)} required columns, e.g.: {list(missing)[:5]}"
                )
            else:
                batch = batch[X_test.columns]
                progress = st.progress(0)
                rows = []
                for i, (_, r) in enumerate(batch.iterrows()):
                    try:
                        res = predict_one(r)
                        rows.append(
                            {
                                "prediction": res["prediction"],
                                "attack_type": res["attack_type"],
                                "risk_level": res["risk_level"],
                                "risk_score": res["risk_score"],
                            }
                        )
                    except requests.exceptions.RequestException as e:
                        rows.append(
                            {
                                "prediction": "ERROR",
                                "attack_type": str(e),
                                "risk_level": "-",
                                "risk_score": 0,
                            }
                        )
                    progress.progress((i + 1) / len(batch))
                out = pd.DataFrame(rows)
                st.success(
                    f"Processed {len(out)} flows — {(out['prediction'] == 'ATTACK').sum()} flagged ATTACK"
                )
                st.dataframe(out, height=350)

# ---------- ATTACK ANALYTICS ----------
elif page == "Attack Analytics":
    st.title("Attack Analytics")
    st.caption(
        "Pre-computed evaluation results from reports/ (Day 2 multiclass model)."
    )

    try:
        cm = pd.read_csv("reports/multiclass_confusion_matrix.csv", index_col=0)
        fig = go.Figure(
            data=go.Heatmap(
                z=cm.values,
                x=cm.columns,
                y=cm.index,
                colorscale=[[0, "#0d131b"], [1, "#4fd1c5"]],
            )
        )
        fig.update_layout(
            title="Multiclass Confusion Matrix (test set)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            height=600,
        )
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.warning("reports/multiclass_confusion_matrix.csv not found.")

    try:
        fp_fn = pd.read_csv("reports/multiclass_fp_fn.csv")
        st.markdown("#### False Positive / False Negative breakdown")
        st.dataframe(fp_fn, height=300)
    except FileNotFoundError:
        pass

# ---------- MODEL INFO ----------
elif page == "Model Info":
    st.title("Model Information")
    st.json(api_info if api_ok else {"status": "API not reachable"})
    st.warning(
        "**Limitations:** trained on CIC-IDS2017 (2017-era traffic patterns); risk score is a "
        "labeled prototype, not an industry-standard severity system; rare attack classes "
        "(Heartbleed, Infiltration, Sql Injection) have too few test samples for reliable metrics."
    )
