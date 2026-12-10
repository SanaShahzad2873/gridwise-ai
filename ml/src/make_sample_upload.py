"""Create a clearly labelled SYNTHETIC sample file for testing the CSV upload.

This is NOT real household data. It follows a made-up hourly pattern with an
evening peak, and contains known gaps and three injected spikes for testing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
idx = pd.date_range("2026-05-01 00:00", periods=60 * 24, freq="h")

profile = np.array([
    0.9, 0.8, 0.8, 0.7, 0.5, 0.4, 0.4, 0.6, 0.6, 0.5, 0.6, 0.8,
    1.0, 1.2, 1.4, 1.5, 1.5, 1.4, 1.4, 1.5, 1.7, 1.8, 1.5, 1.1,
])
trend = 1 + 0.004 * (np.arange(len(idx)) / 24)
noise = rng.lognormal(mean=0.0, sigma=0.15, size=len(idx))
kwh = profile[idx.hour] * trend * noise

# Known injected spikes (for testing anomaly detection later)
for t in ["2026-05-20 03:00", "2026-06-05 11:00", "2026-06-18 04:00"]:
    kwh[idx.get_loc(pd.Timestamp(t))] *= 4

df = pd.DataFrame({"timestamp": idx, "kwh": kwh.round(3)})

# Known missing readings: a 2-hour gap and a 10-hour gap
df = df.drop(df.index[[200, 201] + list(range(900, 910))])

out = Path("docs/sample_data")
out.mkdir(parents=True, exist_ok=True)
path = out / "SYNTHETIC_household_sample.csv"
df.to_csv(path, index=False)
print("Saved:", path, "| rows:", len(df))