# Behavioral Anomaly Detection System

This project scans local `Documents` and `Downloads` folders, builds behavioral features from file metadata, and compares two unsupervised anomaly detection models:

- Isolation Forest
- Local Outlier Factor (LOF)

## Project Structure

- `app.py` - Streamlit app entry point
- `core/` - file scanning and metadata extraction
- `ml/` - feature engineering and anomaly models
- `ui/` - dashboard rendering code
- `analysis/model_analysis.ipynb` - offline analysis and comparison plots
- `results.py` - terminal/script-based metrics output
- `requirements.txt` - Python dependencies

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "numpy<2" -r requirements.txt
python -m streamlit run app.py
```

