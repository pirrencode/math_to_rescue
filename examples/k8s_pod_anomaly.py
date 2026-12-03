"""
Mathematical anomaly detection for Kubernetes pod logs / metrics.

Demonstrates practical methods from the presentation slide
"Math and Kubernetes clusters":
- Z-score (standard deviation)
- Moving baseline (rolling statistics)
- Rate of change (first difference)
- Simple seasonality awareness (optional)

Useful for error rates, latency, CPU/memory, restart counts, etc.
"""

import numpy as np
import pandas as pd
from scipy import stats


def generate_pod_error_rates(n_minutes: int = 180, seed: int = 42) -> pd.DataFrame:
    """Simulate error rate (errors per minute) for a pod, with one spike."""
    rng = np.random.default_rng(seed)
    # Baseline with mild daily-like pattern + noise
    t = np.arange(n_minutes)
    baseline = 5 + 2 * np.sin(2 * np.pi * t / 60)  # ~hourly wave
    noise = rng.normal(0, 0.8, size=n_minutes)
    error_rate = np.clip(baseline + noise, 0, None)

    # Inject a clear anomaly (spike)
    anomaly_at = 95
    error_rate[anomaly_at] = 28.0

    return pd.DataFrame({
        "minute": t,
        "error_rate": error_rate,
        "is_injected_anomaly": t == anomaly_at,
    })


def zscore_anomaly(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Flag when |z| > threshold (global baseline)."""
    z = np.abs(stats.zscore(series))
    return z > threshold


def rolling_baseline_anomaly(series: pd.Series, window: int = 30, threshold: float = 3.0) -> pd.Series:
    """
    Adaptive baseline using rolling mean and std.
    Flag when current value is more than `threshold` rolling stds away from rolling mean.
    """
    rolling_mean = series.rolling(window=window, min_periods=window // 2).mean()
    rolling_std = series.rolling(window=window, min_periods=window // 2).std()
    # Avoid division by zero
    rolling_std = rolling_std.replace(0, np.nan)
    z_rolling = (series - rolling_mean) / rolling_std
    return z_rolling.abs() > threshold


def rate_of_change(series: pd.Series) -> pd.Series:
    """First difference: Δx_t = x_t - x_{t-1}"""
    return series.diff()


def main():
    print("Kubernetes Pod Anomaly Detection Demo")
    print("=" * 50)

    df = generate_pod_error_rates(n_minutes=180)
    print(f"Simulated {len(df)} minutes of error rates.")
    print(f"Overall mean: {df['error_rate'].mean():.2f}, std: {df['error_rate'].std():.2f}")

    # 1. Global Z-score
    df["anomaly_zscore"] = zscore_anomaly(df["error_rate"], threshold=3.0)

    # 2. Rolling baseline (more robust to slow drift / seasonality)
    df["anomaly_rolling"] = rolling_baseline_anomaly(df["error_rate"], window=20, threshold=3.0)

    # 3. Rate of change (sudden jumps)
    df["delta"] = rate_of_change(df["error_rate"])
    delta_std = df["delta"].std()
    df["anomaly_delta"] = df["delta"].abs() > 3 * delta_std

    print("\n--- Anomalies detected by Global Z-score (|z| > 3) ---")
    print(df[df["anomaly_zscore"]][["minute", "error_rate"]].to_string(index=False))

    print("\n--- Anomalies detected by Rolling Baseline ---")
    print(df[df["anomaly_rolling"]][["minute", "error_rate"]].to_string(index=False))

    print("\n--- Sudden rate-of-change anomalies ---")
    print(df[df["anomaly_delta"]][["minute", "error_rate", "delta"]].to_string(index=False))

    # Summary of the known injected anomaly
    true_anom = df[df["is_injected_anomaly"]].iloc[0]
    print(f"\nInjected anomaly at minute {true_anom['minute']}: error_rate = {true_anom['error_rate']:.1f}")
    print(f"  Detected by z-score: {true_anom['anomaly_zscore']}")
    print(f"  Detected by rolling: {true_anom['anomaly_rolling']}")
    print(f"  Detected by delta:   {true_anom['anomaly_delta']}")

    print("\n=== Practical tips for real Kubernetes clusters ===")
    print("• Collect metrics via Prometheus / kube-state-metrics / Fluent Bit → Loki / Elasticsearch.")
    print("• Apply the same functions to latency, CPU, memory, restart count, or log error rate.")
    print("• Combine methods (z-score + rolling + delta) to reduce false positives.")
    print("• Alert only when multiple signals agree, or when the anomaly persists.")


if __name__ == "__main__":
    main()
