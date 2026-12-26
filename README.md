# Global Earthquake Risk Forecasting System

Estimates which 2° x 2° cells of the world have a higher relative risk of an
M5.5+ earthquake in the following year. It does NOT predict the exact date,
time or location of an earthquake.

**Live Demo:** https://earthquake-risk-prediction-h2qjgohvtnlwzdu9abhhyx.streamlit.app/

## Data
USGS Earthquake Catalog, M5.5+, worldwide. Events from 1990 to 2025 are used.

## Method
- Grid: 16,200 cells (2° x 2°)
- Features (past data only): long-term average, previous year, previous 5 years,
  ~250 km and ~700 km smoothed averages
- Model: HistGradientBoostingClassifier (max_iter=90)
- Train: 2000-2014, Test: 2018-2025 (chronological split)

## Results (test years)
| Model | ROC-AUC | Top 5% Recall | Top 5% Precision |
|---|---|---|---|
| Baseline (historical frequency) | 0.946 | 80.0% | 26.1% |
| ML model | 0.971 | 79.3% | 25.9% |

The ML model ranks cells better overall (ROC-AUC), but does not beat the
simple baseline on top 5% recall.

![World map](reports/world_locations.png)

## Run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/clean_data.py
python src/eda.py
python src/make_grid.py
python src/features.py
python src/train.py
python src/evaluate.py
python src/make_globe.py
streamlit run dashboard/app.py
```

## Tech
Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Plotly, Streamlit, Globe.gl