from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).parent
ASSETS = APP_DIR / "assets"
DATASET_URL = "https://huggingface.co/datasets/solution-seeker-as/manywells"
NAVY, AMBER, TEAL, RED = "#0E2A3B", "#E8A317", "#1B8A8F", "#B9483B"

FEATURES = ["CHK", "PBH", "PWH", "PDC", "TBH", "TWH", "WGL", "FGAS", "FOIL", "FWAT"]
FRACTIONS = ["FGAS", "FOIL", "FWAT"]
# symbol: (name, unit, explanation, min, max, default, step)
INFO = {
    "CHK": ("Choke position", "0–1", "How far the production choke valve is open. It throttles the flow leaving the well.", 0.01, 1.0, 0.66, 0.01),
    "PBH": ("Bottomhole pressure", "bar", "Pressure at the bottom of the well. It pushes fluid up toward the surface.", 43.5, 435.0, 220.0, 1.0),
    "PWH": ("Wellhead pressure", "bar", "Pressure at the top of the well, upstream of the choke.", 9.41, 277.0, 47.0, 1.0),
    "PDC": ("Downstream choke pressure", "bar", "Pressure after the choke. PWH minus PDC is the pressure drop across the valve.", 9.01, 125.0, 28.0, 1.0),
    "TBH": ("Bottomhole temperature", "K", "Fluid temperature at the bottom of the well. It affects viscosity and gas density.", 333.0, 423.0, 382.0, 1.0),
    "TWH": ("Wellhead temperature", "K", "Fluid temperature at the top of the well, after cooling on the way up.", 283.0, 408.0, 352.0, 1.0),
    "WGL": ("Lift gas mass flow rate", "kg/s", "Gas injected to lighten the fluid column and help lift it.", 0.0, 5.0, 0.2, 0.05),
    "FGAS": ("Inflow gas mass fraction", "fraction", "Share of gas, by mass, in the fluid entering the well.", 0.0, 0.99, 0.26, 0.01),
    "FOIL": ("Inflow oil mass fraction", "fraction", "Share of oil, by mass, in the fluid entering the well.", 0.0, 0.99, 0.36, 0.01),
    "FWAT": ("Inflow water mass fraction", "fraction", "Share of water, by mass, in the fluid entering the well.", 0.0, 1.0, 0.38, 0.01),
}

st.set_page_config(page_title="Predict oil production", page_icon="🛢️", layout="wide")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@600;700&display=swap');
.stApp {{background:#EEF3F5; color:{NAVY};}}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp button {{font-family:'Barlow',sans-serif;}}
.stApp h1, .stApp h2, .stApp h3 {{font-family:'Barlow Condensed',sans-serif; color:{NAVY}; letter-spacing:0;}}
.block-container {{max-width:1180px; padding:4.5rem 1.25rem 2rem;}}
.hero {{background:{NAVY}; color:#fff; border-radius:18px; padding:2rem 2.2rem; border-bottom:8px solid {AMBER}; margin-bottom:1rem;}}
.hero h1 {{color:#fff; font-size:clamp(2rem,5vw,3.6rem); line-height:1.05; padding:0 0 .6rem; max-width:18ch;}}
.hero p {{max-width:68ch; margin:0; color:#D5E4EA; font-size:1.05rem;}}
[class*="st-key-card"] {{background:#fff; border-radius:14px; padding:1rem 1.1rem; border:1px solid #D5E0E5;}}
.lbl {{position:relative; display:flex; align-items:center; gap:.45rem; font-size:.95rem; min-height:1.5rem;}}
.lbl b {{font-size:1.05rem;}} .lbl small {{color:#5A707D;}}
.i {{display:inline-grid; place-items:center; width:20px; height:20px; border-radius:50%; border:1.5px solid {TEAL}; color:{TEAL}; font-weight:600; font-size:.78rem; cursor:help; margin-left:auto; flex:none;}}
.tip {{display:none; position:absolute; left:0; right:0; top:calc(100% + 6px); z-index:50; background:{NAVY}; color:#fff; padding:.7rem .85rem; border-radius:10px; line-height:1.4; font-size:.9rem;}}
.i:hover + .tip, .i:focus + .tip {{display:block;}}
.i:focus-visible {{outline:3px solid {AMBER};}}
.result {{background:{NAVY}; color:#fff; border-radius:14px; padding:1.2rem 1.4rem; text-align:center;}}
.result strong {{display:block; font:700 4rem/1 'Barlow Condensed',sans-serif; color:{AMBER};}}
.mix {{display:flex; height:14px; border-radius:7px; overflow:hidden; background:#D5E0E5; margin:.3rem 0;}}
.well {{width:100%; max-width:390px; display:block; margin:.8rem auto 0;}}
.dock {{display:none;}}
.foot {{border-top:1px solid #C7D5DC; margin-top:2rem; padding-top:1rem; text-align:center; color:#4C6370;}}
@media (min-width:900px) {{ .st-key-live {{position:sticky; top:4.5rem;}} }}
@media (max-width:640px) {{
  .block-container {{padding:4rem .8rem 6rem;}}
  .hero {{padding:1.3rem 1.1rem;}}
  .dock {{display:flex; justify-content:space-between; align-items:center; position:fixed; left:0; right:0; bottom:0; z-index:999; background:{NAVY}; color:#fff; padding:.7rem 1.1rem; border-top:4px solid {AMBER};}}
  .dock b {{font-size:1.5rem; color:{AMBER};}}
}}
</style>
"""


def secret(name: str, default: str = "") -> str:
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # no secrets file when running locally
        return default


def model_file() -> Path:
    for candidate in (secret("MODEL_PATH"), APP_DIR / "baseline_random_forest.joblib"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    repo = secret("MODEL_REPO_ID").strip()
    if not repo:
        raise FileNotFoundError("Set MODEL_PATH, or set MODEL_REPO_ID to the Hugging Face model repository.")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=secret("MODEL_FILENAME", "baseline_random_forest.joblib")))


@st.cache_resource(show_spinner="Loading the Random Forest model. The first load can take a few minutes.")
def load_model():
    scaler = json.loads((ASSETS / "scaler_stats.json").read_text())
    model = joblib.load(model_file())
    if getattr(model, "n_features_in_", None) != len(FEATURES):
        raise ValueError("The model does not accept the ten expected features.")
    return model, np.array(scaler["mean"]), np.array(scaler["scale"])


def predict(frame: pd.DataFrame) -> np.ndarray:
    try:
        model, mean, scale = load_model()
    except Exception as exc:
        st.error(f"The model could not be loaded: {exc}")
        st.stop()
    return model.predict((frame[FEATURES].to_numpy(float) - mean) / scale)


def label(f: str) -> None:
    name, unit, text = INFO[f][:3]
    st.markdown(
        f'<div class="lbl"><b>{f}</b><small>({unit})</small>'
        f'<span class="i" tabindex="0" aria-label="About {f}">i</span>'
        f'<span class="tip" role="tooltip"><b>{name}</b><br>{html.escape(text)}</span></div>',
        unsafe_allow_html=True,
    )


def well_svg(v: dict, woil: float) -> str:
    def t(x, y, text, color=NAVY, size=14, anchor="start"):
        return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="600">{text}</text>'

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 390" font-family="Arial">',
        '<rect y="120" width="390" height="270" fill="#E4D9C3"/><rect y="320" width="390" height="70" fill="#C9B48C"/>',
        f'<rect x="125" y="80" width="34" height="290" fill="{NAVY}"/><rect x="135" y="85" width="14" height="285" fill="{AMBER}"/>',
        f'<path d="M142 85H330" stroke="{NAVY}" stroke-width="18" fill="none"/><path d="M142 85H330" stroke="{AMBER}" stroke-width="7"/>',
        f'<path d="M220 68L250 102V68L220 102Z" fill="{TEAL}"/>',
        f'<path d="M20 150H125" stroke="{TEAL}" stroke-width="7" stroke-dasharray="9 5"/>',
        t(235, 55, f"CHK {v['CHK']:.2f}", TEAL, anchor="middle"),
        t(20, 45, f"PWH {v['PWH']:.0f} bar"), t(20, 66, f"TWH {v['TWH']:.0f} K"),
        t(370, 125, f"PDC {v['PDC']:.0f} bar", anchor="end"),
        t(20, 175, f"WGL {v['WGL']:.2f} kg/s", TEAL),
        t(180, 345, f"PBH {v['PBH']:.0f} bar"), t(180, 368, f"TBH {v['TBH']:.0f} K"),
        t(370, 165, "Predicted oil", anchor="end"), t(370, 192, f"{woil:.2f} kg/s", size=25, anchor="end"),
        "</svg>",
    ]
    data = base64.b64encode("".join(parts).encode()).decode()
    return f'<img class="well" alt="Well schematic with current inputs" src="data:image/svg+xml;base64,{data}">'


def normalise() -> None:
    total = sum(st.session_state[f] for f in FRACTIONS)
    if total > 0:
        for f in FRACTIONS:
            st.session_state[f] = min(st.session_state[f] / total, INFO[f][4])


def style_chart(fig, height=430):
    fig.update_layout(template="plotly_white", height=height, font=dict(family="Barlow", color=NAVY),
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def home() -> None:
    st.markdown(
        '<div class="hero"><h1>Predict oil production for an entirely unseen well</h1>'
        "<p>Enter ten well measurements and a Random Forest model estimates the oil mass flow rate (WOIL) in kg/s. "
        "The system runs from the bottom of the well, through the wellhead, to just after the production choke.</p></div>",
        unsafe_allow_html=True,
    )
    st.caption("Trained on simulated ManyWells data. Use it for learning, not for operating a real well. "
               "Scores come from a random split of data rows, so they do not yet prove accuracy on a new well.")

    left, right = st.columns([3, 2], gap="medium")
    values = {}
    with left:
        groups = [("Pressures", ["PBH", "PWH", "PDC"]), ("Temperatures", ["TBH", "TWH"]),
                  ("Choke and gas lift", ["CHK", "WGL"]), ("Inflow mixture", FRACTIONS)]
        for i, (title, names) in enumerate(groups):
            with st.container(key=f"card{i}"):
                st.subheader(title)
                for col, f in zip(st.columns(len(names)), names):
                    with col:
                        label(f)
                        lo, hi, step = INFO[f][3], INFO[f][4], INFO[f][6]
                        values[f] = st.number_input(f, min_value=lo, max_value=hi, step=step, key=f,
                                                    label_visibility="collapsed")
                if names == FRACTIONS:
                    total = sum(values[f] for f in FRACTIONS)
                    bars = "".join(f'<span style="width:{values[f] / max(total, 1) * 100}%;background:{c}"></span>'
                                   for f, c in zip(FRACTIONS, ["#8EC3C8", AMBER, TEAL]))
                    st.markdown(f'<div class="mix">{bars}</div>Gas, oil and water total <b>{total:.2f}</b>',
                                unsafe_allow_html=True)
                    if abs(total - 1) > 0.02:
                        st.warning("The three fractions should add up to 1.")
                        st.button("Scale fractions to 1", on_click=normalise)

    woil = float(predict(pd.DataFrame([values]))[0])
    with right, st.container(key="live"):
        st.markdown(f'<div class="result">Estimated oil mass flow rate<strong>{woil:.2f}</strong>kg/s of oil (WOIL)</div>'
                    f"{well_svg(values, woil)}", unsafe_allow_html=True)
        if not values["PBH"] > values["PWH"] > values["PDC"]:
            st.warning("For upward flow, expect PBH > PWH > PDC. Check the pressures before using this estimate.")
    st.markdown(f'<div class="dock"><span>Predicted WOIL</span><span><b>{woil:.2f}</b> kg/s</span></div>',
                unsafe_allow_html=True)

    analysis(values)


def analysis(values: dict) -> None:
    st.header("Engineering analysis")
    perf = pd.read_csv(ASSETS / "performance.csv").set_index("Dataset")
    for col, m in zip(st.columns(3), ["R²", "RMSE", "MAE"]):
        col.metric(f"Test {m}", f"{perf.loc['Testing', m]:.3f}")

    sample = pd.read_csv(ASSETS / "test_prediction_sample.csv")
    actual, pred = "Actual WOIL (kg/s)", "Predicted WOIL (kg/s)"
    sample["Residual (kg/s)"] = sample[actual] - sample[pred]
    t1, t2, t3, t4 = st.tabs(["Sensitivity", "Parity", "Residuals", "Importance"])

    with t1:
        f = st.selectbox("Input to vary", FEATURES, format_func=lambda x: f"{x}: {INFO[x][0]}")
        grid = pd.DataFrame([values] * 60)
        grid[f] = np.linspace(INFO[f][3], INFO[f][4], 60)
        if f in FRACTIONS:  # keep the mixture summing to 1
            others = [x for x in FRACTIONS if x != f]
            base = sum(values[x] for x in others)
            for x in others:
                grid[x] = (1 - grid[f]) * (values[x] / base if base else 0.5)
        grid[pred] = predict(grid)
        fig = px.line(grid, x=f, y=pred, color_discrete_sequence=[TEAL])
        fig.add_vline(x=values[f], line_dash="dash", line_color=AMBER)
        style_chart(fig)
        st.markdown("The dashed line is your current value. Other inputs stay fixed (for a mass fraction, the other two "
                    "are rescaled). Steps in the curve come from the decision trees. Real well variables change together, "
                    "so read extreme ends with caution.\n\n"
                    "**Engineering view:** a wider choke or a larger pressure drop across it normally passes more fluid. "
                    "Oil rate also depends on the oil share of that fluid. Lift gas lightens the column, "
                    "but too much adds friction. Check whether the curve agrees with these expectations.")
    with t2:
        fig = px.scatter(sample, x=actual, y=pred, opacity=0.55, color_discrete_sequence=[TEAL])
        top = float(sample[[actual, pred]].max().max())
        fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(color=RED, dash="dash"))
        style_chart(fig)
        st.markdown(f"Each dot is one of {len(sample)} held-out data points. Dots on the dashed line are perfect predictions; "
                    "vertical distance from it is the error in oil rate.")
    with t3:
        fig = px.scatter(sample, x=pred, y="Residual (kg/s)", opacity=0.55, color_discrete_sequence=[TEAL])
        fig.add_hline(y=0, line_dash="dash", line_color=RED)
        style_chart(fig)
        style_chart(px.histogram(sample, x="Residual (kg/s)", nbins=50, color_discrete_sequence=[NAVY]), 300)
        r = sample["Residual (kg/s)"]
        st.markdown(f"Residual = actual − predicted. In this sample the mean is **{r.mean():.3f} kg/s** and "
                    f"**{(r.abs() <= 1).mean():.0%}** of points are within 1 kg/s. A mean near zero indicates little overall bias. "
                    "A widening spread at high rates would mean less reliable estimates for high-producing conditions.")
    with t4:
        imp = pd.read_csv(ASSETS / "feature_importance.csv").sort_values("Importance")
        style_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[NAVY]))
        first, second = imp["Feature"].iloc[-1], imp["Feature"].iloc[-2]
        st.markdown(f"The model relies most on **{first}** ({INFO[first][0].lower()}) and **{second}** "
                    f"({INFO[second][0].lower()}). Importance shows how useful an input was for splitting the data. "
                    "It does not show direction or cause, and related inputs can share credit.")

    with st.expander("What do R², RMSE and MAE mean?"):
        st.markdown(
            "**R² (Coefficient of Determination):** A scale-free goodness-of-fit score where higher is better "
            "(1 = exact fit, 0 = no better than predicting the mean, negative = worse than the mean). "
            "It never drops when you add more features—even useless ones—so check **Adjusted R²** when comparing "
            "models with different feature counts.\n\n"
            "**MAE (Mean Absolute Error):** The average absolute difference (|actual − predicted|). Lower is better. "
            "It treats errors linearly and stays in the target's units.\n\n"
            "**RMSE (Root Mean Squared Error):** The square root of MSE "
            "(sqrt(mean((actual − predicted)²))). Lower is better. Because errors are squared before averaging, "
            "large errors or outliers raise RMSE more than MAE; RMSE is always greater than or equal to MAE."
        )


def guide() -> None:
    st.title("User guide")
    st.markdown("1. Enter the ten measurements on the Home page, in the units shown.\n"
                "2. Hover over (or tap) the **i** icon for a feature's full name and meaning.\n"
                "3. Keep FGAS + FOIL + FWAT equal to 1. They are mass fractions, not percentages.\n"
                "4. The oil rate updates as soon as you change a value.\n"
                "5. Use the analysis tabs to see how the model behaves and how accurate it is.")
    st.header("Input features")
    for f in FEATURES:
        name, unit, text, lo, hi = INFO[f][:5]
        with st.expander(f"{f}: {name} ({unit})"):
            st.write(f"{text} Allowed range: {lo} to {hi}.")
    st.header("Data and model")
    st.markdown(
        "- **Data:** simulated ManyWells NSCL-1, 1,000,000 rows. The project found no missing values, duplicates or outlier rows.\n"
        "- **Columns:** ten inputs and one target (WOIL). ID was dropped to avoid overfitting, and flow columns tied directly "
        "to the target were dropped to avoid leakage.\n"
        "- **Split and scaling:** 80% training, 20% testing; StandardScaler fitted on training data only.\n"
        "- **Models compared:** multiple linear, polynomial, support vector and Random Forest regression. Random Forest was chosen.\n"
        "- **Settings:** 100 trees, maximum depth 20, minimum leaf size 2, max_samples 0.7, random state 42.")
    st.dataframe(pd.read_csv(ASSETS / "performance.csv"), hide_index=True, width="stretch")
    st.header("Algorithm comparison")
    comparison = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Polynomial Regression",
            "Multiple Linear Regression",
            "Support Vector Regression",
        ],
        "R² Score": [0.985768, 0.724954, 0.634731, -0.748682],
        "RMSE (kg/s)": [0.724797, 3.186346, 3.671950, 8.034255],
        "MAE (kg/s)": [0.376605, 2.112027, 2.568500, 5.917914],
    })
    st.dataframe(
        comparison.style.format({
            "R² Score": "{:.6f}",
            "RMSE (kg/s)": "{:.6f}",
            "MAE (kg/s)": "{:.6f}",
        }),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Scores are from the held-out test set. Higher R² and lower RMSE/MAE indicate better "
        "performance. Random Forest performed best among the compared algorithms."
    )
    st.header("Dataset citation")
    st.markdown(f"We gratefully acknowledge Solution Seeker AS for the [ManyWells dataset]({DATASET_URL}), "
                "licensed CC BY-NC 4.0. This is a non-commercial student project.")


def main() -> None:
    for f in FEATURES:  # keeps entered values when switching pages
        st.session_state[f] = st.session_state.get(f, INFO[f][5])
    pages = st.navigation([st.Page(home, title="Home", default=True),
                           st.Page(guide, title="User guide", url_path="guide")], position="top")
    st.markdown(CSS, unsafe_allow_html=True)
    pages.run()
    st.markdown(f'<div class="foot">Data: <a href="{DATASET_URL}">ManyWells</a> (CC BY-NC 4.0)<br>'
                "Thanks to champs Mr. AH Jamil and Mr. M. Zubair</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
