# Dental Demand Platform

Streamlit dashboard for exploring county-level dental health demand and access patterns using CDC PLACES data (`TEETHLOST` crude prevalence), optional US Census/ACS demographic features, unsupervised clustering, and anomaly detection.

Live app: [dentaldemandplatformteam19.streamlit.app](https://dentaldemandplatformteam19.streamlit.app)

## Features and Models

- **CDC-Only Mode (bundled or uploaded)**: Uses the bundled 2025 CDC PLACES benchmark (`data/cdc_places_county_benchmark.csv`, 3,221 rows covering 50 US states, DC, and Puerto Rico) or a user-uploaded CSV. Ranks areas with a normalized tooth-loss prevalence demand index.
- **Enriched Mode**: When uploaded CSVs include demographic columns (`MedianIncome`, `Pop65Plus`, `UrbanDensity`), unlocks demographic weighting sliders for multi-variable scoring.
- **Segmentation and Anomaly Detection** (`model.py`): Runs `StandardScaler` + `KMeans` (`n_clusters=4`, `random_state=42`) and `IsolationForest` (`contamination=0.05`, `random_state=42`) on available numeric features.
- **Optional Claude Sidebar Analyst**: Accepts a user-supplied Anthropic API key at runtime (`claude-sonnet-4-6`) for interactive commentary. Core charts, clustering, and anomaly detection work without an API key.

## Local Setup

```bash
git clone https://github.com/Amirtheshwaran/Dental_Demand_Platform.git
cd Dental_Demand_Platform
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Notes and Limitations

- `requirements.txt` lists unpinned packages (`streamlit`, `pandas`, `numpy`, `plotly`, `matplotlib`, `scikit-learn`, `anthropic`), so versions may drift over time.
- The clustering and anomaly labels are heuristic interpretations of unsupervised outputs, not validated clinical or commercial ground truth.
- `assets/presentation/build_pdf.py` is a Playwright helper script for regenerating `assets/presentation/presentation.pdf` from the HTML mockups in `assets/mockups/` and `assets/presentation/`.
