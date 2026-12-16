Claude app test copy. Original app.py, requirements.txt, and config.toml were left unchanged.

From this folder, install the separate test requirements, then run: streamlit run app_claude_test.py
The app downloads the public baseline model from Hugging Face on first launch. It uses assets/scaler_stats.json from the original training split and test_predictions.csv for held-out diagnostic charts.
