# CAPT

Computational Acoustic Phantom Tomography (CAPT) is a Streamlit research prototype for exploring simulated acoustic change detection with an artificial phantom. The current demo generates all measurements synthetically; uploaded CSV files are previewed only.

> **Research prototype only:** CAPT is not a medical diagnostic or head-injury assessment device. Detection thresholds are unvalidated, and spatial reconstruction is not implemented.

## Run locally

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in a browser. Use the sidebar to explore the overview, simulated change-detection demo, experimental-data preview, and documentation.
