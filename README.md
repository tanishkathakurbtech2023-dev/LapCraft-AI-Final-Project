# LapCraft AI - Final Prototype

LapCraft AI is an offline-capable multi-agent telemetry analysis and explainable driver-coaching prototype. It compares a reference lap with a driver lap, estimates segment-level time loss and combines specialist-agent evidence into an actionable coaching report.

## Final features

- Built-in six-lap demonstration session and CSV upload
- Data validation and cleaning agent
- Distance-aligned lap comparison with 5-15 configurable segments
- Time-loss integration, braking-point analysis and throttle/corner-speed analysis
- Multi-lap consistency score
- Unsupervised Isolation Forest anomaly detection
- Interactive speed, throttle and brake traces
- Explainable agent findings with confidence indicators
- CSV, TXT and JSON downloads
- Fully offline demo; no API key required

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV schema

The CSV must contain:

`distance_m`, `speed_kmh`, `throttle_pct`, `brake`, `lap`

`brake` may be 0/1 or any numeric signal where values greater than zero mean active braking. At least two laps and 30 samples per lap are recommended.

## Responsible-use note

LapCraft is a decision-support academic prototype. Its recommendations and anomaly flags must be validated by a driver or race engineer before track use.
