from __future__ import annotations

import json
import html as html_lib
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

st.set_page_config(page_title="Predict Oil Production", page_icon="⛽", layout="wide")


def add_site_chrome() -> None:
    """Add shared responsive styling and the site's top navigation."""
    st.markdown(
        """
        <style>
        .block-container {max-width: 1200px; padding-top: 1.25rem; padding-bottom: 1.5rem;}
        [data-testid="stAppViewBlockContainer"] {padding-top: 2rem !important;}
        [data-testid="stHorizontalBlock"] {gap: 1rem;}
        [data-testid="stColumn"] {min-width: 0 !important;}
        .st-key-site_header {background:#173B35; color:#FFF8E8; padding:.65rem .9rem; border-radius:.8rem;
            margin:2rem 0 1.25rem !important; box-shadow:0 4px 16px rgba(24,45,38,.12); overflow:visible !important;}
        .st-key-site_header [data-testid="stButton"] button {border:0; background:transparent; color:#FFF8E8;}
        .st-key-site_header [data-testid="stButton"] button:hover {background:#C9783D; color:white;}
        .st-key-site_header [data-testid="stImage"] {display:flex; align-items:center;}
        [data-testid="stForm"] {border:1px solid #D8CBB5; border-radius:1rem; padding:1.2rem; background:#FBF8F1;}
        [data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-primary"] {background:#C9783D; border-color:#C9783D; color:white;}
        [data-testid="stMetric"] {background:#F3E9D6; border:1px solid #E5D4B5; padding:1rem; border-radius:.8rem;}
        .feature-label {display:flex; align-items:center; flex-wrap:wrap; gap:.4rem; margin-bottom:0;}
        .feature-info {position:relative; display:inline-flex; align-items:center; justify-content:center; width:1.15rem; height:1.15rem;
            border:1px solid #438b89; border-radius:50%; color:#286866; font-size:.78rem; font-weight:700;
            line-height:1; cursor:help; flex:none; outline:none;}
        .feature-info:focus {outline:2px solid #438b89; outline-offset:2px;}
        .feature-info .feature-tooltip {display:none; position:absolute; left:50%; top:calc(100% + .55rem); transform:translateX(-50%);
            width:min(290px, 76vw); padding:.7rem .8rem; border-radius:.55rem; background:#18343a; color:white;
            box-shadow:0 6px 22px rgba(0,0,0,.2); font-size:.9rem; font-weight:400; line-height:1.4;
            white-space:normal; text-align:left; z-index:2000;}
        .feature-info:hover .feature-tooltip,.feature-info:focus .feature-tooltip {display:block;}
        .site-footer {display:flex; align-items:center; justify-content:space-between; gap:1rem;
            border-top:1px solid #D8CBB5; margin-top:2rem; padding:1rem 0; color:#52655B; font-size:.9rem;}
        .footer-right {display:flex; align-items:flex-end; flex-direction:column; gap:.45rem;}
        .site-footer nav {display:flex; gap:1rem; flex-wrap:wrap;}
        .site-footer a {color:inherit; text-decoration:none;}
        .footer-thanks {font-size:.82rem; text-align:right;}
        @media (max-width: 768px) {
          .block-container {padding: 1rem 1rem 1rem;}
          [data-testid="stAppViewBlockContainer"] {padding-top:1.25rem !important;}
          .st-key-site_header {margin-top:1.75rem !important;}
          [data-testid="stHorizontalBlock"] {flex-direction:column !important; gap:.25rem !important;}
          [data-testid="stColumn"] {width:100% !important; flex:1 1 100% !important;}
          .site-footer {align-items:flex-start; flex-direction:column;}
          .footer-right {align-items:flex-start;}
          .footer-thanks {text-align:left;}
          h1 {font-size:1.75rem !important; line-height:1.2 !important;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> str:
    """Render in-app navigation without changing the browser page or URL."""
    if "page_nav" not in st.session_state:
        st.session_state.page_nav = "Home"
    with st.container(key="site_header"):
        logo_col, brand_col, home_col, guide_col = st.columns([0.45, 4.5, 1, 1])
        with logo_col:
            st.image("https://cdn.jsdelivr.net/gh/lucide-icons/lucide@main/icons/fuel.svg", width=36)
        with brand_col:
            st.button("ManyWells", key="brand_home", on_click=lambda: st.session_state.update(page_nav="Home"))
        with home_col:
            st.button("Home", key="nav_home", on_click=lambda: st.session_state.update(page_nav="Home"), width="stretch")
        with guide_col:
            st.button("User Guide", key="nav_guide", on_click=lambda: st.session_state.update(page_nav="User Guide"), width="stretch")
    return "home" if st.session_state.page_nav == "Home" else "guide"


def render_footer(show_thanks: bool = False) -> None:
    with st.container(key="site_footer"):
        st.divider()
        left_col, right_col = st.columns([3, 1])
        with left_col:
            st.caption("ManyWells · WOIL prediction project")
        with right_col:
            st.button("Home", key="footer_home", on_click=lambda: st.session_state.update(page_nav="Home"), width="stretch")
            st.button("User Guide", key="footer_guide", on_click=lambda: st.session_state.update(page_nav="User Guide"), width="stretch")
            if show_thanks:
                st.caption("Thank you to champs Mr. M. Zubair and Mr. AH Jamil.")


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
    st.info(
        "ManyWells is a carefully designed simulation intended to reflect real-world well-production behavior. "
        "This model estimates WOIL from patterns learned in that dataset; it is not a live measurement from a well. "
        "Use for a specific field application requires validation against the relevant field data."
    )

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
                    tooltip = html_lib.escape(f"{full_name} · {description}", quote=True)
                    st.markdown(
                        f'<div class="feature-label"><strong>{feature}</strong> · {full_name} ({unit}) '
                        f'<span class="feature-info" tabindex="0" role="button" aria-label="About {feature}">i'
                        f'<span class="feature-tooltip" role="tooltip">{tooltip}</span></span></div>',
                        unsafe_allow_html=True,
                    )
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
            col.metric(f"Test {metric}", f"{test:.4f}")
    st.caption("Testing-set results are the most relevant project estimate of performance on unseen examples.")

    st.markdown("#### What do these scores mean?")
    st.markdown(
        "- **R² (coefficient of determination):** `1 − (sum of squared prediction errors ÷ sum of squared deviations from the actual mean)`. "
        "It compares the model with predicting the test-set mean for every well: 1 is perfect, 0 matches that baseline, and a negative value is worse.\n"
        "- **RMSE (root mean squared error):** `√[mean((actual − predicted)²)]`. It summarizes the typical size of prediction errors; "
        "squaring makes larger misses count more. For this target, the result is interpreted in the target's kg/s scale. Lower is better.\n"
        "- **MAE (mean absolute error):** `mean(|actual − predicted|)`. It is the average magnitude of the prediction errors, "
        "without regard to whether predictions are too high or too low. For this target, the result is interpreted in the target's kg/s scale. Lower is better."
    )

    importance = pd.read_csv(ASSETS_DIR / "feature_importance.csv").sort_values("Importance")
    fig = px.bar(importance, x="Importance", y="Feature", orientation="h", title="Random Forest feature importance")
    fig.update_layout(xaxis_title="Relative importance", yaxis_title="Input feature", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Each bar is that input's relative contribution to the Random Forest's split-based importance score; "
        "longer bars mean the fitted trees relied on that feature more when reducing prediction error. "
        "This score gives neither the direction of the relationship nor proof that a feature causes WOIL to change."
    )

    st.markdown("#### Actual values compared with model predictions")
    st.write(
        "Each dot represents one of 500 wells held out from training. Its horizontal position is the measured WOIL "
        "and its vertical position is the model's prediction. The dashed diagonal marks perfect agreement; dots "
        "closer to it have smaller prediction errors."
    )
    sample = pd.read_csv(ASSETS_DIR / "test_prediction_sample.csv")
    scatter = px.scatter(
        sample, x="Actual WOIL (kg/s)", y="Predicted WOIL (kg/s)",
        title="Held-out test wells: actual vs predicted WOIL",
        opacity=0.55,
    )
    upper = float(max(sample.max().max(), 1))
    scatter.add_shape(type="line", x0=0, y0=0, x1=upper, y1=upper, line=dict(color="#B54B43", dash="dash"))
    scatter.update_layout(margin=dict(t=55, b=10))
    st.plotly_chart(scatter, width="stretch")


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
    st.markdown("**R²:** `1 − (sum of squared prediction errors ÷ sum of squared deviations from the actual mean)`; 1 is perfect, 0 matches a mean-only baseline, and a negative value is worse. **RMSE:** `√[mean((actual − predicted)²)]`; squaring makes larger misses count more before taking the square root. **MAE:** `mean(|actual − predicted|)`; this averages the absolute prediction errors. RMSE and MAE are calculations whose result is interpreted on the target's scale. Lower error scores indicate smaller errors. Testing scores are calculated on rows held out from training and are the more relevant project estimate for unseen rows; a gap between training and testing results can indicate overfitting.")
    st.subheader("Reading the evaluation charts")
    st.markdown("**Feature importance:** bar length represents each input's relative split-based importance in this fitted forest. It does not provide a positive or negative effect and does not establish causation.\n\n**Actual vs predicted:** each dot is one held-out test example. The horizontal axis is actual WOIL, the vertical axis is predicted WOIL, and the dashed diagonal is where a perfect prediction would fall. Dots closer to the line have smaller errors.")
    st.subheader("Dataset and acknowledgements")
    st.markdown(f"Dataset: [ManyWells on Hugging Face]({DATASET_URL}). The dataset is licensed CC BY-NC 4.0; this student project is non-commercial. Please retain attribution when sharing.\n\nThanks to our champions, **Mr. A. H. Jamil** and **Mr. M. Zubair**.")
    st.caption("ManyWells is a carefully designed simulation intended to reflect real-world well-production behavior. This app estimates from that dataset; it does not display a live measurement. Field-specific use requires validation against the relevant field data.")


# Published feature ranges from the referenced ManyWells NSCL-1 dataset, with representative defaults.
LIMITS = {
    "CHK": (0.01, 1.0, 0.66), "PBH": (43.5, 435.0, 220.0),
    "PWH": (9.41, 277.0, 47.0), "PDC": (9.01, 125.0, 28.0),
    "TBH": (333.0, 423.0, 382.0), "TWH": (283.0, 408.0, 352.0),
    "WGL": (0.0, 5.0, 0.2), "FGAS": (0.0, 0.99, 0.26),
    "FOIL": (0.0, 0.99, 0.36), "FWAT": (0.0, 1.0, 0.38),
}


def main():
    add_site_chrome()
    page = render_header()
    try:
        model, scaler = load_assets()
    except Exception as exc:
        st.error("The app could not load its baseline model or preprocessing asset.")
        st.code(str(exc))
        st.markdown("See the project README for the setup and deployment instructions.")
        render_footer(show_thanks=(page == "home"))
        st.stop()
    if page == "home":
        page_home(model, scaler)
    else:
        page_guide()
    render_footer(show_thanks=(page == "home"))


if __name__ == "__main__":
    main()
