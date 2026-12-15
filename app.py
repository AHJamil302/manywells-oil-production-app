from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


APP_DIR = Path(__file__).parent
ASSETS_DIR = APP_DIR / "assets"
FEATURES = ["CHK", "PBH", "PWH", "PDC", "TBH", "TWH", "WGL", "FGAS", "FOIL", "FWAT"]
FEATURE_DETAILS = {
    "CHK": ("Choke position", "0–1", "Indicates how open or restricted the production choke is, which affects the flow rate."),
    "PBH": ("Bottomhole pressure", "bar", "Pressure at the bottom of the well; it influences fluid movement toward the surface."),
    "PWH": ("Wellhead pressure", "bar", "Pressure at the top of the well, indicating production operating conditions."),
    "PDC": ("Downstream choke pressure", "bar", "Pressure after the choke; together with upstream pressure it describes the pressure drop."),
    "TBH": ("Bottomhole temperature", "K", "Fluid temperature at the bottom of the well; temperature affects fluid properties and flow."),
    "TWH": ("Wellhead temperature", "K", "Fluid temperature at the wellhead during production."),
    "WGL": ("Lift gas mass flow rate", "kg/s", "Amount of gas injected to assist fluid lifting and production."),
    "FGAS": ("Inflow gas mass fraction", "fraction (0–1)", "Proportion of gas in the incoming fluid mixture."),
    "FOIL": ("Inflow oil mass fraction", "fraction (0–1)", "Proportion of oil in the incoming fluid mixture."),
    "FWAT": ("Inflow water mass fraction", "fraction (0–1)", "Proportion of water in the incoming fluid mixture."),
}
DATASET_URL = "https://huggingface.co/datasets/solution-seeker-as/manywells"
DEFAULT_MODEL_PATH = APP_DIR / "baseline_random_forest.joblib"

st.set_page_config(page_title="Predict Oil Production", page_icon="🛢️", layout="wide")


def model_file() -> Path:
    configured = os.getenv("MODEL_PATH")
    if not configured:
        configured = st.secrets.get("MODEL_PATH", "")
    if configured and Path(configured).is_file():
        return Path(configured)
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH
    repo_id = os.getenv("MODEL_REPO_ID", "").strip()
    if not repo_id:
        repo_id = str(st.secrets.get("MODEL_REPO_ID", "")).strip()
    filename = os.getenv("MODEL_FILENAME", "baseline_random_forest.joblib")
    if filename == "baseline_random_forest.joblib":
        filename = str(st.secrets.get("MODEL_FILENAME", filename))
    if repo_id:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model"))
    raise FileNotFoundError(
        "Baseline model file is missing. Set MODEL_PATH, or set MODEL_REPO_ID "
        "to a Hugging Face model repository containing baseline_random_forest.joblib."
    )


@st.cache_resource(show_spinner="Loading the baseline Random Forest model…")
def load_assets():
    scaler = json.loads((ASSETS_DIR / "scaler_stats.json").read_text())
    model = joblib.load(model_file())
    if getattr(model, "n_features_in_", None) != len(FEATURES):
        raise ValueError("The loaded model does not accept the ten expected input features.")
    return model, scaler


def explain_metric(label: str, value: str) -> None:
    st.markdown(f"**{label}**  \n{value}")


def page_home(model, scaler):
    st.title("Predict oil production for an entirely unseen well")
    st.write(
        "Enter the ten well measurements below. The baseline Random Forest estimates "
        "the oil mass flow rate (WOIL) in kg/s. Values are scaled using the same "
        "training-set StandardScaler used by the project model."
    )
    st.info("This is an educational estimate from simulated ManyWells data, not an operational well-control recommendation.")

    with st.form("well_inputs"):
        st.subheader("Well input features")
        values: dict[str, float] = {}
        for row in range(5):
            cols = st.columns(2)
            for col, idx in zip(cols, (row, row + 5)):
                feature = FEATURES[idx]
                full_name, unit, description = FEATURE_DETAILS[feature]
                lo, hi, default = LIMITS[feature]
                with col:
                    label_col, info_col = st.columns([0.91, 0.09], vertical_alignment="center")
                    label_col.markdown(f"**{feature}** · {full_name} ({unit})")
                    with info_col.popover("ⓘ", help=f"About {feature}"):
                        st.markdown(f"**{full_name}**  \nUnit: {unit}  \n\n{description}")
                        st.caption(f"Dataset range: {lo:g} to {hi:g}")
                    values[feature] = st.number_input(
                        f"{feature} value", min_value=float(lo), max_value=float(hi),
                        value=float(default), step=float((hi - lo) / 100 or 0.01),
                        key=f"input_{feature}", label_visibility="collapsed",
                    )
        submitted = st.form_submit_button("Predict oil production", type="primary", width="stretch")

    if submitted:
        fractions = values["FGAS"] + values["FOIL"] + values["FWAT"]
        if not 0.95 <= fractions <= 1.05:
            st.warning(f"The three inflow mass fractions currently sum to {fractions:.3f}. The dataset expects them to be approximately 1. Adjust the fractions before relying on this estimate.")
        row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
        raw_inputs = row[FEATURES].to_numpy(dtype=float)
        scaled = (raw_inputs - np.asarray(scaler["mean"])) / np.asarray(scaler["scale"])
        prediction = float(model.predict(scaled)[0])
        st.success("Prediction complete")
        st.metric("Estimated WOIL · oil mass flow rate", f"{prediction:,.3f} kg/s")
        st.caption("A model estimate for the entered operating conditions. It is not a measured value or a guarantee of future production.")

    st.divider()
    st.subheader("How the model performed")
    metrics = pd.read_csv(ASSETS_DIR / "performance.csv")
    metric_cols = st.columns(3)
    for col, metric in zip(metric_cols, ["R²", "RMSE", "MAE"]):
        with col:
            test = metrics.loc[metrics["Dataset"] == "Testing", metric].iloc[0]
            col.metric(f"Test {metric}", f"{test:.4f}" + ("" if metric == "R²" else " kg/s"))
    st.caption("Testing-set results are the most relevant project estimate of performance on unseen examples.")

    metric_charts = st.columns(3)
    for col, metric in zip(metric_charts, ["R²", "RMSE", "MAE"]):
        chart = px.bar(
            metrics, x="Dataset", y=metric, color="Dataset",
            title=metric, color_discrete_map={"Training": "#59B7A8", "Testing": "#326C79"},
        )
        chart.update_layout(showlegend=False, margin=dict(t=45, b=5), yaxis_title=metric)
        col.plotly_chart(chart, width="stretch")

    st.markdown("#### What do these scores mean?")
    st.markdown(
        "- **R² (coefficient of determination):** the share of variation in WOIL that the model explains. 1 is a perfect fit; a value closer to 1 is better.\n"
        "- **RMSE (root mean squared error):** a typical prediction-error size in kg/s, with larger errors penalized more. Lower is better.\n"
        "- **MAE (mean absolute error):** the average absolute difference between predicted and measured WOIL, in kg/s. Lower is better."
    )

    importance = pd.read_csv(ASSETS_DIR / "feature_importance.csv").sort_values("Importance")
    fig = px.bar(importance, x="Importance", y="Feature", orientation="h", title="Random Forest feature importance")
    fig.update_layout(xaxis_title="Relative importance", yaxis_title="Input feature", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Feature importance shows how much the fitted forest used each input to reduce prediction error. It does not show causation.")

    sample = pd.read_csv(ASSETS_DIR / "test_prediction_sample.csv")
    scatter = px.scatter(
        sample, x="Actual WOIL (kg/s)", y="Predicted WOIL (kg/s)",
        title="Actual vs predicted WOIL · 500 held-out examples",
        opacity=0.55,
    )
    upper = float(max(sample.max().max(), 1))
    scatter.add_shape(type="line", x0=0, y0=0, x1=upper, y1=upper, line=dict(color="#B54B43", dash="dash"))
    scatter.update_layout(margin=dict(t=55, b=10))
    st.plotly_chart(scatter, width="stretch")
    st.caption("Points close to the diagonal line have predictions close to the held-out actual values.")


def page_guide():
    st.title("User Guide")
    st.write("This guide explains the prediction form, inputs, data preparation, model, and evaluation results.")
    st.subheader("Using the prediction form")
    st.markdown("1. Enter values for all ten measurements, using the units shown beside each input.\n2. Use the ⓘ icon for a short variable description and the dataset range.\n3. Check that FGAS, FOIL, and FWAT sum to approximately 1.\n4. Select **Predict oil production** to see the estimated WOIL in kg/s.")
    st.subheader("Input variable reference")
    rows = [{"Symbol": f, "Full name": FEATURE_DETAILS[f][0], "Unit": FEATURE_DETAILS[f][1], "Description": FEATURE_DETAILS[f][2]} for f in FEATURES]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("**Mass fractions:** FGAS, FOIL, and FWAT represent portions of the incoming fluid mixture, not percentages; their values should approximately sum to 1 (or 100%).")
    st.subheader("How the data was prepared")
    st.markdown("The project used the simulated ManyWells NSCL-1 dataset. Its 1,000,000 rows had no duplicate or missing values according to the project review. The project selected ten inputs, excluded the target and related flow-total columns (and ID), split the data 80/20 with random state 42, fitted a StandardScaler on training inputs only, and trained a baseline Random Forest with 100 trees, maximum depth 20, minimum leaf size 2, and max_samples 0.7. All ten features were retained by the feature-selection step.")
    st.subheader("Understanding the performance metrics")
    metrics = pd.read_csv(ASSETS_DIR / "performance.csv").set_index("Dataset")
    st.dataframe(metrics.style.format({"R²": "{:.6f}", "RMSE": "{:.6f}", "MAE": "{:.6f}"}), width="stretch")
    st.markdown("**R²:** measures how much of the target variation is explained by the model; values closer to 1 indicate a better fit. **RMSE:** measures error in kg/s and gives extra weight to larger misses. **MAE:** the average absolute prediction error in kg/s. For both error metrics, lower is better. Testing scores are reported on data held out from training and are the better guide to unseen cases. The difference between training and testing scores can also reveal overfitting; here the testing scores are slightly weaker, as expected.")
    st.subheader("Dataset and acknowledgements")
    st.markdown(f"Dataset: [ManyWells on Hugging Face]({DATASET_URL}). The dataset is licensed CC BY-NC 4.0; this student project is educational and non-commercial. Please retain attribution when sharing.\n\nWith thanks to **Mr. A. H. Jamil** and **Mr. M. Zubair**.")
    st.caption("The model was trained on simulated data. Predictions should be interpreted within the dataset’s feature ranges and the assumptions of the project.")


# Published feature ranges from the referenced ManyWells NSCL-1 dataset, with representative defaults.
LIMITS = {
    "CHK": (0.01, 1.0, 0.66), "PBH": (43.5, 435.0, 220.0),
    "PWH": (9.41, 277.0, 47.0), "PDC": (9.01, 125.0, 28.0),
    "TBH": (333.0, 423.0, 382.0), "TWH": (283.0, 408.0, 352.0),
    "WGL": (0.0, 5.0, 0.2), "FGAS": (0.0, 0.99, 0.26),
    "FOIL": (0.0, 0.99, 0.36), "FWAT": (0.0, 1.0, 0.38),
}


def main():
    with st.sidebar:
        st.title("🛢️ ManyWells")
        page = st.radio("Navigate", ["Home", "User Guide"], label_visibility="collapsed")
    try:
        model, scaler = load_assets()
    except Exception as exc:
        st.error("The app could not load its baseline model or preprocessing asset.")
        st.code(str(exc))
        st.markdown("See the project README for the setup and deployment instructions.")
        st.stop()
    if page == "Home":
        page_home(model, scaler)
    else:
        page_guide()


if __name__ == "__main__":
    main()
