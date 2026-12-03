"""
Statistical Process Control (SPC) for application metrics.

Apply control charts (Shewhart) to latency, error rates, or throughput
to detect process shifts early – useful for debugging and optimization.

Math concepts:
- Mean and standard deviation
- Control limits: μ ± 3σ
- Western Electric rules (simplified)
"""

import numpy as np
import pandas as pd


def generate_latency_series(n: int = 50, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    base = rng.normal(120, 8, n)
    # Inject a shift after point 30
    base[30:] += 40
    return pd.Series(base, name="latency_ms")


def shewhart_control_chart(series: pd.Series, k: float = 3.0):
    """Compute center line and control limits, flag out-of-control points."""
    mu = series.mean()
    sigma = series.std(ddof=1)
    ucl = mu + k * sigma
    lcl = mu - k * sigma
    out_of_control = (series > ucl) | (series < lcl)
    return {
        "mean": mu,
        "sigma": sigma,
        "ucl": ucl,
        "lcl": lcl,
        "out_of_control": out_of_control,
        "num_violations": out_of_control.sum(),
    }


def main():
    print("Statistical Process Control – Control Chart Demo")
    print("=" * 50)
    latency = generate_latency_series()
    chart = shewhart_control_chart(latency)

    print(f"Center line (mean): {chart['mean']:.1f} ms")
    print(f"UCL (±3σ): {chart['ucl']:.1f} ms")
    print(f"LCL: {chart['lcl']:.1f} ms")
    print(f"Out-of-control points: {chart['num_violations']}")

    if chart["num_violations"] > 0:
        print("\nViolations (indices):")
        print(latency[chart["out_of_control"]].to_string())
        print("\n→ Investigate process shift (e.g., code change, load increase, resource contention).")


if __name__ == "__main__":
    main()
