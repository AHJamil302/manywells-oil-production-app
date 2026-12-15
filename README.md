---
title: Predict Oil Production for an Entirely Unseen Well
emoji: 🛢️
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-4.0
---

# Predict Oil Production for an Entirely Unseen Well

Stage 3 Streamlit app for the ManyWells NSCL-1 student project. The app predicts WOIL (oil mass flow rate, kg/s) from the ten input features named in the project guidelines. It includes a home page, feature help icons, performance charts and metric explanations, a user guide, dataset attribution, and acknowledgements.

## Run locally

Install the packages listed in `requirements.txt`, then run:

```bash
streamlit run app.py
```

The app looks for `baseline_random_forest.joblib` beside `app.py`. To use another location, set `MODEL_PATH` to the model file. The ten-feature scaler statistics are in `assets/scaler_stats.json` and were reconstructed from the original raw data using the notebook's 80/20 split and `random_state=42`; the reconstructed transformed rows match the project's saved training data to floating-point precision.

## Public deployment

The model file is approximately 1.4 GB, so it is intentionally not committed to this code repository. A normal GitHub file cannot exceed 100 MB. The forest contains about 19.7 million tree nodes and uses about 1.4 GB for its tree arrays when loaded. Streamlit Community Cloud's documented memory allocation varies by app (approximately 690 MB to 2.7 GB), so request an educational resource increase if the app exceeds its assigned memory.

For a public deployment, place `baseline_random_forest.joblib` in a public Hugging Face model repository. In Streamlit Community Cloud, connect the GitHub app repository and set `MODEL_REPO_ID` to the model repository ID in the app's Secrets/environment settings. The model download is cached by Streamlit for subsequent sessions. Keep the code repository separate from the model file so visitors do not have to clone a multi-gigabyte Git repository.

Deployment sequence:

1. Create a public Hugging Face **model** repository. Install/log in to the Hub CLI, then upload the existing artifact and model card (replace `YOUR_NAME/your-model-repo` with the repository ID):

   ```bash
   python3 -m pip install --upgrade huggingface_hub
   hf auth login
   hf upload YOUR_NAME/your-model-repo "$MODEL_FILE_PATH" baseline_random_forest.joblib
   hf upload YOUR_NAME/your-model-repo stage3_well_production_app/MODEL_CARD_FOR_HF.md README.md
   ```

   The Hub CLI supports streamed and resumable large-file uploads. Do not send your access token in chat.
2. Create a public GitHub repository for this app and push the contents of this folder (leave the 1.4 GB model out of GitHub).
3. In Streamlit Community Cloud, create an app from the GitHub repository and set the app file path to `app.py`.
4. In the app's Secrets, add `MODEL_REPO_ID = "your-hugging-face-name/your-model-repository"`.
5. If the app is stopped for memory usage, apply for Streamlit's educational resource increase or use a host with sufficient RAM.

Create a `.streamlit/secrets.toml` only for secrets that are actually needed; do not commit tokens. For a public model repository, the model download does not need a token.

## Model, data, and license

- Target: `WOIL`, oil mass flow rate, kg/s.
- Inputs, in training order: `CHK`, `PBH`, `PWH`, `PDC`, `TBH`, `TWH`, `WGL`, `FGAS`, `FOIL`, `FWAT`.
- Preprocessing: StandardScaler statistics fitted to training data only, stored in `assets/scaler_stats.json`. All ten features are retained.
- Baseline model: RandomForestRegressor with 100 trees, depth 20, minimum leaf size 2, `max_samples=0.7`, and `random_state=42`.
- Dataset: [ManyWells](https://huggingface.co/datasets/solution-seeker-as/manywells), licensed CC BY-NC 4.0. This educational demonstration is non-commercial; preserve the dataset attribution and license notice.

The app is an educational demonstration using simulated data; predictions are not operational well-control advice.
