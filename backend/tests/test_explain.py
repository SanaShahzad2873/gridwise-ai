from app.services.explain import explain_forecast

VALUES = {
    "hour": 20, "dayofweek": 2, "month": 2, "is_weekend": 0,
    "lag_1": 1.69, "lag_24": 2.78, "lag_168": 2.72,
    "roll_mean_24": 1.53, "roll_std_24": 0.81, "roll_mean_168": 1.59,
}
SHAP = {
    "lag_1": 0.54, "hour": 0.30, "lag_168": 0.24, "roll_mean_168": 0.09,
    "lag_24": 0.08, "month": 0.06, "roll_std_24": 0.02,
    "dayofweek": -0.01, "roll_mean_24": 0.01, "is_weekend": 0.0,
}


def test_top_drivers_sorted_and_limited():
    res = explain_forecast(VALUES, SHAP, base_value=1.10)
    assert [d["feature"] for d in res["drivers"]] == ["lag_1", "hour", "lag_168"]


def test_prediction_equals_base_plus_contributions():
    res = explain_forecast(VALUES, SHAP, base_value=1.10)
    assert abs(res["prediction_kwh"] - (1.10 + sum(SHAP.values()))) < 0.001


def test_other_factors_account_for_the_rest():
    res = explain_forecast(VALUES, SHAP, base_value=1.10)
    assert abs(res["other_kwh"] - 0.25) < 0.001


def test_negative_effect_is_described_as_lowered():
    res = explain_forecast({**VALUES}, {**SHAP, "lag_1": -0.5}, base_value=1.10)
    assert res["drivers"][0]["direction"] == "lowered"