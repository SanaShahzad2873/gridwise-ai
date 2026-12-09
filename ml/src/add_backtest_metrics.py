"""Record the recursive backtest results (measured in notebook 03) in the metrics file."""
import json
from pathlib import Path

BACKTEST = {
    "24h": {"mae_kwh_per_hour": 0.455, "baseline_mae_kwh_per_hour": 0.576, "n_windows": 274},
    "7d": {"mae_kwh_per_hour": 0.483, "baseline_mae_kwh_per_hour": 0.583, "n_windows": 37},
}

for path in [
    Path("ml/artifacts/forecast_metrics.json"),
    Path("backend/app/ml_artifacts/forecast_metrics.json"),
]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["recursive_backtest_2010"] = BACKTEST
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Updated:", path)