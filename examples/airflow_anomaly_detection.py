"""
Debugging Airflow DAGs with mathematical methods.

Simulates collecting metrics from DAG runs (duration, failure rate),
models a baseline, and detects anomalies using z-score and IQR.

Matches the presentation slide "Debugging Airflow with the help of Math":
(Collect Metrics → Model Baseline → Detect Anomalies → Localize → Predict → Fix).

Math concepts:
- Descriptive statistics (mean, std, percentiles)
- Z-score (standard score)
- Interquartile Range (IQR) for outlier detection
- Simple linear regression for trend / prediction
"""

import numpy as np
import pandas as pd
from scipy import stats


def generate_dag_run_metrics(n_runs: int = 100, seed: int = 42) -> pd.DataFrame:
    """Simulate Airflow DAG run durations with a few anomalous runs."""
    rng = np.random.default_rng(seed)
    # Normal baseline around 120 seconds, some variance
    durations = rng.normal(loc=120, scale=15, size=n_runs)
    # Inject a few anomalies
    anomaly_indices = [15, 47, 78, 92]
    durations[anomaly_indices] = [320, 85, 410, 45]  # too slow or suspiciously fast

    df = pd.DataFrame({
        "run_id": range(1, n_runs + 1),
        "duration_sec": durations,
        "is_injected_anomaly": False,
    })
    df.loc[anomaly_indices, "is_injected_anomaly"] = True
    return df


def detect_anomalies_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Flag points where |z-score| > threshold."""
    z = np.abs(stats.zscore(series, nan_policy="omit"))
    return pd.Series(z > threshold, index=series.index)


def detect_anomalies_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Classic IQR outlier detection."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper)


def fit_duration_trend(df: pd.DataFrame) -> dict:
    """Simple linear regression: duration ~ run_id (to detect drift)."""
    x = df["run_id"].values
    y = df["duration_sec"].values
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_value ** 2,
        "p_value": p_value,
        "std_err": std_err,
    }


def main():
    print("Airflow DAG Anomaly Detection Demo")
    print("=" * 50)

    df = generate_dag_run_metrics()
    print(f"Generated {len(df)} DAG runs. Mean duration: {df['duration_sec'].mean():.1f}s, "
          f"std: {df['duration_sec'].std():.1f}s")

    # Baseline statistics
    print("\n--- Baseline Model ---")
    print(f"Median: {df['duration_sec'].median():.1f}s")
    print(f"Q1 / Q3: {df['duration_sec'].quantile(0.25):.1f} / {df['duration_sec'].quantile(0.75):.1f}")

    # Anomaly detection
    df["anomaly_zscore"] = detect_anomalies_zscore(df["duration_sec"], threshold=2.5)
    df["anomaly_iqr"] = detect_anomalies_iqr(df["duration_sec"])

    print("\n--- Detected Anomalies (Z-score |z| > 2.5) ---")
    anomalies = df[df["anomaly_zscore"]]
    print(anomalies[["run_id", "duration_sec", "is_injected_anomaly"]].to_string(index=False))

    print("\n--- Detected Anomalies (IQR method) ---")
    print(df[df["anomaly_iqr"]][["run_id", "duration_sec"]].to_string(index=False))

    # Trend analysis (useful for predicting future failures / degradation)
    trend = fit_duration_trend(df)
    print("\n--- Trend Analysis (Linear Regression) ---")
    print(f"Slope: {trend['slope']:.4f} sec/run")
    print(f"R²: {trend['r_squared']:.4f}")
    print(f"p-value: {trend['p_value']:.4f}")
    if abs(trend["slope"]) > 0.1 and trend["p_value"] < 0.05:
        direction = "increasing" if trend["slope"] > 0 else "decreasing"
        print(f"→ Statistically significant {direction} trend detected.")

    print("\nNext steps in real Airflow:")
    print("1. Pull metrics from task_instance / dag_run tables or Prometheus.")
    print("2. Localize by grouping anomalies by task_id or operator.")
    print("3. Use the same math for SLA prediction or resource forecasting.")


if __name__ == "__main__":
    main()
