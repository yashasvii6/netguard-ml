"""NetGuard-ML — SOC-style threat console. Calls the live FastAPI backend."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")

st.set_page_config(page_title="NetGuard-ML", page_icon="◈", layout="wide")

# ============================================================
# DESIGN SYSTEM
# ============================================================
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0a0d12; --panel:#12161d; --edge:#232a35; --edge-soft:#1a2029;
  --text:#e7ebf0; --dim:#7c8796; --amber:#ffb454; --teal:#46c2b0; --crimson:#ff4d4d;
}
#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none; }
.stApp { background:var(--bg); color:var(--text); font-family:'IBM Plex Sans',sans-serif; }
[data-testid="stSidebar"] { background:#0d1117; border-right:1px solid var(--edge); }
.block-container { padding-top:2rem; max-width:1400px; }
h1,h2,h3 { font-family:'IBM Plex Sans',sans-serif !important; color:var(--text) !important; font-weight:600 !important; }
.mono { font-family:'IBM Plex Mono',monospace; }

.console-panel{
  background:var(--panel); border:1px solid var(--edge); border-radius:6px;
  padding:20px 22px; border-left:1px solid var(--edge); transition:border-left-color .15s;
}
.console-panel:hover{ border-left:2px solid var(--amber); padding-left:21px; }

.stat-label{ font-family:'IBM Plex Mono',monospace; font-size:11px; color:var(--dim); letter-spacing:.3px; }
.stat-value{ font-family:'IBM Plex Mono',monospace; font-size:30px; font-weight:600; color:var(--text); margin-top:2px; }
.stat-value.amber{ color:var(--amber); } .stat-value.teal{ color:var(--teal); } .stat-value.crimson{ color:var(--crimson); }

.pill{ display:inline-block; padding:3px 10px; border-radius:4px; font-family:'IBM Plex Mono',monospace;
       font-size:12px; border:1px solid var(--edge); }
.pill.ok{ color:var(--teal); border-color:var(--teal); }
.pill.bad{ color:var(--crimson); border-color:var(--crimson); }

.risk-tag{ font-family:'IBM Plex Mono',monospace; font-weight:600; padding:4px 10px; border-radius:4px; display:inline-block; }
.risk-CRITICAL{ color:#fff; background:var(--crimson); }
.risk-HIGH{ color:#1a1208; background:var(--amber); }
.risk-MEDIUM{ color:var(--text); border:1px solid var(--amber); }
.risk-LOW{ color:var(--text); border:1px solid var(--teal); }

[data-testid="stMetricValue"] { font-family:'IBM Plex Mono',monospace !important; }
</style>
""",
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono", color="#e7ebf0", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
)


def radial_gauge(value_pct: float, label: str, sublabel: str) -> go.Figure:
    """Instrument-style radial dial, not a generic donut."""
    color = "#ff4d4d" if value_pct > 50 else "#ffb454" if value_pct > 20 else "#46c2b0"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value_pct,
            number={
                "suffix": "%",
                "font": {"family": "IBM Plex Mono", "size": 44, "color": color},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#7c8796",
                    "tickfont": {"size": 10},
                },
                "bar": {"color": color, "thickness": 0.25},
                "bgcolor": "#12161d",
                "borderwidth": 1,
                "bordercolor": "#232a35",
                "steps": [{"range": [0, 100], "color": "#161b23"}],
            },
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=260,
        annotations=[
            dict(
                text=sublabel,
                x=0.5,
                y=-0.15,
                showarrow=False,
                font=dict(size=11, color="#7c8796"),
            )
        ],
    )
    return fig


@st.cache_data
def load_test_data():
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")
    y_test = pd.read_parquet(DATA_DIR / "ybin_test.parquet")["binary_label"]
    return X_test, y_test


@st.cache_data
def load_reports():
    out = {}
    for name, fn in [
        (
            "cm",
            lambda: pd.read_csv(
                REPORTS_DIR / "multiclass_confusion_matrix.csv", index_col=0
            ),
        ),
        ("fp_fn", lambda: pd.read_csv(REPORTS_DIR / "multiclass_fp_fn.csv")),
        ("risk_scores", lambda: pd.read_csv(REPORTS_DIR / "risk_scores.csv")),
        (
            "multiclass_report",
            lambda: json.loads((REPORTS_DIR / "multiclass_report.json").read_text()),
        ),
    ]:
        try:
            out[name] = fn()
        except FileNotFoundError:
            out[name] = None
    return out


def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.ok, r.json()
    except requests.exceptions.RequestException as e:
        return False, str(e)


def predict_one(row: pd.Series) -> dict:
    r = requests.post(
        f"{API_URL}/predict",
        json={"features": {k: float(v) for k, v in row.items()}},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


X_test, y_test = load_test_data()
reports = load_reports()
api_ok, api_info = check_api()

with st.sidebar:
    st.markdown("### ◈ NetGuard-ML")
    st.markdown(
        '<span class="pill ok">● API online</span>'
        if api_ok
        else '<span class="pill bad">● API offline</span>',
        unsafe_allow_html=True,
    )
    if api_ok:
        st.markdown(
            f'<span class="mono" style="color:#7c8796;font-size:12px">'
            f"{api_info.get('feature_count', '?')} features · binary + multiclass + SHAP</span>",
            unsafe_allow_html=True,
        )
    st.markdown("---")
    page = st.radio(
        "Console",
        ["Overview", "Traffic Analyzer", "Attack Analytics", "Model Spec"],
        label_visibility="collapsed",
    )

# ============================================================
# OVERVIEW — hero gauge + console panels
# ============================================================
if page == "Overview":
    st.markdown("## Network Threat Console")
    st.markdown(
        '<span class="mono" style="color:#7c8796">Held-out test set · 2,495,065 cleaned flows '
        "from CIC-IDS2017</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    total, attacks = len(y_test), int((y_test == 1).sum())
    attack_pct = attacks / total * 100

    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.plotly_chart(
            radial_gauge(
                attack_pct, "Attack Share", "share of test-set flows flagged ATTACK"
            ),
            use_container_width=True,
        )
    with c2:
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                f'<div class="console-panel"><div class="stat-label">flows analyzed</div>'
                f'<div class="stat-value">{total:,}</div></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                f'<div class="console-panel"><div class="stat-label">attacks detected</div>'
                f'<div class="stat-value crimson">{attacks:,}</div></div>',
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                f'<div class="console-panel"><div class="stat-label">normal traffic</div>'
                f'<div class="stat-value teal">{total - attacks:,}</div></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            if reports["multiclass_report"]:
                mf1 = reports["multiclass_report"]["macro_f1"]
                st.markdown(
                    f'<div class="console-panel"><div class="stat-label">macro F1 (multiclass)</div>'
                    f'<div class="stat-value amber">{mf1:.3f}</div></div>',
                    unsafe_allow_html=True,
                )

    st.write("")
    if reports["risk_scores"] is not None:
        st.markdown("#### Risk score distribution")
        rs = reports["risk_scores"]
        score_col = next(
            (
                c
                for c in rs.columns
                if "risk_score" in c.lower() or c.lower() == "score"
            ),
            rs.columns[0],
        )
        fig = go.Figure(
            go.Histogram(x=rs[score_col], nbinsx=40, marker_color="#ffb454")
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            height=240,
            bargap=0.05,
            xaxis_title="risk score",
            yaxis_title="flows",
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TRAFFIC ANALYZER
# ============================================================
elif page == "Traffic Analyzer":
    st.markdown("## Traffic Analyzer")
    if not api_ok:
        st.error("API offline — start it: `python -m uvicorn api.main:app --reload`")
        st.stop()

    tab1, tab2 = st.tabs(["Live sample", "Batch (CSV)"])

    with tab1:
        st.markdown(
            '<span class="mono" style="color:#7c8796">sends one real flow to /predict</span>',
            unsafe_allow_html=True,
        )
        if st.button("Sample + classify"):
            row = X_test.sample(1).iloc[0]
            with st.spinner("querying model..."):
                result = predict_one(row)

            risk = result["risk_level"]
            r1, r2, r3, r4 = st.columns(4)
            r1.markdown(
                f'<div class="stat-label">prediction</div><div class="stat-value">{result["prediction"]}</div>',
                unsafe_allow_html=True,
            )
            r2.markdown(
                f'<div class="stat-label">attack type</div><div class="stat-value amber">{result["attack_type"]}</div>',
                unsafe_allow_html=True,
            )
            r3.markdown(
                f'<div class="stat-label">confidence</div><div class="stat-value">{result["class_confidence"]:.1%}</div>',
                unsafe_allow_html=True,
            )
            r4.markdown(
                f'<div class="stat-label">risk</div><div class="risk-tag risk-{risk}">{risk} · {result["risk_score"]}</div>',
                unsafe_allow_html=True,
            )

            st.write("")
            st.markdown("##### SHAP — why this prediction")
            feat_df = pd.DataFrame(result["top_features"])
            fig = go.Figure(
                go.Bar(
                    x=feat_df["contribution"],
                    y=feat_df["feature"],
                    orientation="h",
                    marker_color=[
                        "#ff4d4d" if d == "ATTACK" else "#46c2b0"
                        for d in feat_df["direction"]
                    ],
                )
            )
            fig.update_layout(**PLOTLY_LAYOUT, height=260)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown(
            '<span class="mono" style="color:#7c8796">upload CSV with the 63 feature columns</span>',
            unsafe_allow_html=True,
        )
        file = st.file_uploader("CSV", type="csv", label_visibility="collapsed")
        max_rows = st.slider("Max rows", 10, 500, 50)
        if file and st.button("Run batch"):
            batch = pd.read_csv(file).head(max_rows)
            missing = set(X_test.columns) - set(batch.columns)
            if missing:
                st.error(f"Missing {len(missing)} columns, e.g. {list(missing)[:5]}")
            else:
                batch = batch[X_test.columns]
                bar = st.progress(0)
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
                    bar.progress((i + 1) / len(batch))
                out = pd.DataFrame(rows)
                st.success(
                    f"{len(out)} flows processed · {(out['prediction'] == 'ATTACK').sum()} flagged ATTACK"
                )
                st.dataframe(out, height=350)

# ============================================================
# ATTACK ANALYTICS
# ============================================================
elif page == "Attack Analytics":
    st.markdown("## Attack Analytics")
    st.markdown(
        '<span class="mono" style="color:#7c8796">pre-computed from reports/ (Day 2 multiclass model)</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    if reports["cm"] is not None:
        cm = reports["cm"]
        fig = go.Figure(
            go.Heatmap(
                z=cm.values,
                x=cm.columns,
                y=cm.index,
                colorscale=[[0, "#12161d"], [1, "#ffb454"]],
                showscale=False,
            )
        )
        fig.update_layout(**PLOTLY_LAYOUT, height=560)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("reports/multiclass_confusion_matrix.csv not found")

    if reports["fp_fn"] is not None:
        st.markdown("##### False positive / false negative by class")
        st.dataframe(reports["fp_fn"], height=280)

# ============================================================
# MODEL SPEC
# ============================================================
elif page == "Model Spec":
    st.markdown("## Model Spec")
    if api_ok:
        for k, v in api_info.items():
            c1, c2 = st.columns([1, 2])
            c1.markdown(
                f'<span class="mono" style="color:#7c8796">{k}</span>',
                unsafe_allow_html=True,
            )
            c2.markdown(f'<span class="mono">{v}</span>', unsafe_allow_html=True)
    st.write("")
    st.markdown(
        """
    <div class="console-panel">
    <b>Limitations</b><br><span style="color:#9aa5b1">
    Trained on CIC-IDS2017 (2017-era traffic). Risk score is a labeled prototype, not an
    industry-standard severity system. Heartbleed / Infiltration / Sql Injection classes
    have too few test samples (&lt;10) for statistically reliable per-class metrics.
    </span></div>
    """,
        unsafe_allow_html=True,
    )
