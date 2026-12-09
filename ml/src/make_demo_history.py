"""Create a small demo history file for the backend (demo mode)."""
from pathlib import Path

import pandas as pd

SRC = Path("ml/data/processed/hourly_power.csv")
OUT = Path("backend/app/data/demo_history.csv")

s = pd.read_csv(SRC, index_col="datetime", parse_dates=True)["kwh_clean"]
demo = s.loc["2010-09-01":].rename("kwh")

OUT.parent.mkdir(parents=True, exist_ok=True)
demo.to_csv(OUT)

complete = demo.notna().rolling(168).sum().eq(168)
print("Rows:", len(demo))
print("Range:", demo.index.min(), "->", demo.index.max())
print("Missing hours:", int(demo.isna().sum()))
print("Last point with 168 complete hours before it:", complete[complete].index.max())