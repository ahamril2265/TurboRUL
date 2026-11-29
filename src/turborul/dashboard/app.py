"""TurboRUL fleet health dashboard (Streamlit). All predictions come from the API.

Run:  streamlit run src/turborul/dashboard/app.py      (API must be running: make serve)
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from turborul.config import PROJECT_ROOT, load_config
from turborul.dashboard.helpers import (
    STATUS_COLORS,
    STATUS_ORDER,
    ApiClient,
    ApiError,
    fleet_overview,
    parse_uploaded_csv,
    rul_trajectory,
    style_status,
    true_rul_curve,
)
from turborul.data.load import load_interim

st.set_page_config(page_title="TurboRUL fleet health", page_icon="✈️", layout="wide")
cfg = load_config()
SAMPLE_CSV = PROJECT_ROOT / "examples" / "sample_engine.csv"


# ------------------------------------------------------------------ cached loaders
@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


@st.cache_data(show_spinner=False)
def load_fleet_data() -> tuple[pd.DataFrame, pd.Series]:
    """Raw (unscaled) test trajectories and the true RUL at each engine's cut-off (reference)."""
    test = load_interim("test", cfg)
    rul = load_interim("rul", cfg).set_index("unit_id")["true_rul"]
    return test, rul


@st.cache_data(show_spinner="Asking the API about every engine...")
def cached_fleet(min_cycles: int, model_version: str) -> pd.DataFrame:
    test, rul = load_fleet_data()
    return fleet_overview(get_client(), test, rul, min_cycles)


@st.cache_data(show_spinner="Predicting RUL at every cycle via the API...")
def cached_trajectory(engine: int, min_cycles: int, model_version: str) -> pd.DataFrame:
    test, _ = load_fleet_data()
    return rul_trajectory(get_client(), test[test.unit_id == engine], min_cycles)


def colour_badge(status: str) -> str:
    style = (
        f"background:{STATUS_COLORS[status]};color:white;padding:2px 10px;"
        "border-radius:10px;font-weight:600"
    )
    return f"<span style='{style}'>{status.upper()}</span>"


# ------------------------------------------------------------------ pages
def page_fleet(info: dict) -> None:
    st.header("Fleet overview")
    st.caption(
        "Predicted remaining useful life (cycles) for every test engine at its last observed "
        "cycle, most urgent first. 'true_rul (reference)' comes from NASA's answer file and is "
        "shown only so you can judge the predictions; the model never sees it."
    )
    df = cached_fleet(info["min_cycles_required"], info["model_version"])
    counts = df["status"].value_counts()
    cols = st.columns(len(STATUS_ORDER) + 1)
    cols[0].metric("Engines", len(df))
    for col, s in zip(cols[1:], STATUS_ORDER, strict=True):
        col.metric(s.capitalize(), int(counts.get(s, 0)))
    chosen = st.multiselect("Show status", STATUS_ORDER, default=STATUS_ORDER)
    view = df[df["status"].isin(chosen)]
    st.dataframe(style_status(view), use_container_width=True, hide_index=True, height=520)
    th = info["thresholds"]
    st.caption(
        f"Status rules: healthy if RUL > {th['healthy_above']:.0f}, critical if RUL < "
        f"{th['critical_below']:.0f}, otherwise warning."
    )


def page_drilldown(info: dict) -> None:
    st.header("Engine drill-down")
    test, true_rul = load_fleet_data()
    fleet = cached_fleet(info["min_cycles_required"], info["model_version"])
    engine = st.selectbox(
        "Engine (most urgent first)", fleet["engine"].tolist(), format_func=lambda e: f"Engine {e}"
    )
    eng = test[test.unit_id == engine].sort_values("cycle")
    row = fleet[fleet.engine == engine].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted RUL now", f"{row.predicted_rul:.1f} cycles")
    c2.metric("True RUL (reference)", f"{true_rul[engine]:.0f} cycles")
    c3.markdown("Status<br>" + colour_badge(row.status), unsafe_allow_html=True)

    st.subheader("Predicted RUL over time")
    traj = cached_trajectory(int(engine), info["min_cycles_required"], info["model_version"])
    truth = true_rul_curve(eng, float(true_rul[engine]), info["rul_cap"])
    th = info["thresholds"]
    fig = go.Figure()
    fig.add_scatter(x=truth.cycle, y=truth.true_rul, name="true RUL", line=dict(color="black"))
    fig.add_scatter(x=truth.cycle, y=truth.true_rul_capped, name="true RUL (capped at "
                    f"{info['rul_cap']})", line=dict(color="gray", dash="dot"))  # fmt: skip
    fig.add_scatter(x=traj.cycle, y=traj.predicted_rul, name="predicted RUL (API)",
                    line=dict(color="#1f77b4", width=3))  # fmt: skip
    fig.add_hline(y=th["healthy_above"], line_dash="dash", line_color=STATUS_COLORS["healthy"])
    fig.add_hline(y=th["critical_below"], line_dash="dash", line_color=STATUS_COLORS["critical"])
    fig.update_layout(xaxis_title="cycle", yaxis_title="RUL (cycles)", height=420,
                      yaxis_range=[0, max(truth.true_rul_capped.max() + 15, 140)])  # fmt: skip
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Predictions start at cycle {info['min_cycles_required']} (the model needs that much "
        "history). Each point uses only data up to that cycle. Dashed lines = status thresholds."
    )

    st.subheader("Sensor trends")
    sensors = info["sensors"]
    picked = st.multiselect("Sensors", sensors, default=["s11", "s4", "s15"])
    if picked:
        sub = make_subplots(rows=len(picked), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            subplot_titles=picked)  # fmt: skip
        for i, s in enumerate(picked, start=1):
            sub.add_scatter(x=eng.cycle, y=eng[s], mode="lines", showlegend=False, row=i, col=1)
        sub.update_layout(height=190 * len(picked) + 60, margin=dict(t=40))
        sub.update_xaxes(title_text="cycle", row=len(picked), col=1)
        st.plotly_chart(sub, use_container_width=True)


def page_model(info: dict) -> None:
    st.header("Model info")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", info["model_name"])
    c2.metric("Version", info["model_version"])
    c3.metric("Input features", info["n_features"])
    c4.metric("Min. cycles needed", info["min_cycles_required"])
    m = info["metrics"]
    st.subheader("Test-set performance (official FD001 test set, 100 engines)")
    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE (cycles)", f"{m.get('test_rmse', float('nan')):.2f}")
    c2.metric("MAE (cycles)", f"{m.get('test_mae', float('nan')):.2f}")
    c3.metric("NASA score (lower is better)", f"{m.get('test_nasa_score', float('nan')):.0f}")

    results = PROJECT_ROOT / cfg.paths.reports_dir / "results.json"
    if results.exists():
        st.subheader("All models compared")
        table = pd.DataFrame(json.loads(results.read_text())).T
        keep = ["val_rmse", "test_rmse", "test_mae", "test_nasa_score"]
        st.dataframe(table[keep].rename_axis("model").round(2), use_container_width=True)
    shap_img = PROJECT_ROOT / cfg.paths.reports_dir / "figures" / "shap_global_bar.png"
    if shap_img.exists():
        st.subheader("What drives the predictions (SHAP, global importance)")
        st.image(str(shap_img), width=620)
        st.caption(
            "Computed on the tuned XGBoost model; the deployed model uses the same features and "
            "the same kind of model, but SHAP values for it were not generated separately."
        )


def page_upload(info: dict) -> None:
    st.header("Predict for your own engine")
    need = info["min_cycles_required"]
    st.write(
        f"Upload a CSV with a header row and columns `cycle` plus the sensors "
        f"`{', '.join(info['sensors'])}` (raw, unscaled values, at least {need} consecutive "
        "cycles). Add a `unit_id` column to include several engines in one file."
    )
    if SAMPLE_CSV.exists():
        st.download_button("Download a sample file (test engine 91)", SAMPLE_CSV.read_bytes(),
                           file_name="sample_engine.csv", mime="text/csv")  # fmt: skip
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        return
    try:
        engines = parse_uploaded_csv(up)
        results = get_client().predict_batch(engines)
    except (ValueError, ApiError) as exc:
        st.error(str(exc))
        return
    out = pd.DataFrame(results).rename(columns={"unit_id": "engine"})
    out = out[["engine", "predicted_rul", "status", "n_cycles_received"]]
    st.dataframe(style_status(out), use_container_width=True, hide_index=True)
    if len(out) == 1:
        r = out.iloc[0]
        text = f"**Predicted remaining life: {r.predicted_rul:.1f} cycles** "
        st.markdown(text + colour_badge(r.status), unsafe_allow_html=True)


# ------------------------------------------------------------------ main
st.sidebar.title("✈️ TurboRUL")
client = get_client()
try:
    health = client.health()
    info = client.model_info()
except ApiError as exc:
    st.error(str(exc))
    st.stop()
st.sidebar.success(f"API connected\n\n{health['model_version']}")
PAGES = {
    "Fleet overview": page_fleet,
    "Engine drill-down": page_drilldown,
    "Model info": page_model,
    "Upload & predict": page_upload,
}
choice = st.sidebar.radio("View", list(PAGES))
try:
    PAGES[choice](info)
except ApiError as exc:
    st.error(str(exc))
