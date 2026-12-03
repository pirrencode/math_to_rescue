"""
Interpolation-assisted anomaly localization in ordered log / ETL files.

Real-world inspired case from the presentation:
~3 000 000 ordered JSON files, one (or few) contain an incorrect transformation.
Instead of scanning everything, we model the expected linear relationship
between file identifier and a key metric, then localize the anomalous file(s)
via residual analysis and inverse prediction.

Math concepts:
- Linear regression: ŷ = a*x + b
- Residual: e = y - ŷ
- Inverse prediction: x̂ = (y - b) / a
- Dramatic search-space reduction (millions → handful of candidates)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def generate_ordered_files(n_files: int = 10_000, anomaly_id: int = 6789, seed: int = 42) -> pd.DataFrame:
    """
    Simulate ordered files with a linear relationship between file_id and a metric
    (e.g. total_amount or record_count). One file is anomalous.
    """
    rng = np.random.default_rng(seed)
    file_ids = np.arange(1, n_files + 1)

    # True linear relationship + small noise
    a_true, b_true = 12.5, 100.0
    expected = a_true * file_ids + b_true
    noise = rng.normal(0, 30, size=n_files)
    metric = expected + noise

    # Inject a clear anomaly
    metric[anomaly_id - 1] = expected[anomaly_id - 1] + 2500  # large positive deviation

    return pd.DataFrame({
        "file_id": file_ids,
        "metric": metric,
        "is_anomaly": file_ids == anomaly_id,
    })


def localize_anomaly(df: pd.DataFrame, metric_col: str = "metric", id_col: str = "file_id",
                     residual_threshold: float = 3.0) -> dict:
    """
    Fit linear model on the data and find files with large residuals.
    Also demonstrate inverse prediction.
    """
    X = df[[id_col]].values
    y = df[metric_col].values

    model = LinearRegression()
    model.fit(X, y)
    a = model.coef_[0]
    b = model.intercept_

    df = df.copy()
    df["predicted"] = model.predict(X)
    df["residual"] = df[metric_col] - df["predicted"]
    df["abs_residual"] = df["residual"].abs()

    # Standardize residuals
    residual_std = df["residual"].std()
    df["z_residual"] = df["residual"] / residual_std

    candidates = df[df["z_residual"].abs() > residual_threshold].sort_values("abs_residual", ascending=False)

    # Inverse prediction example: given an observed anomalous metric, estimate file_id
    if len(candidates) > 0:
        observed_y = candidates.iloc[0][metric_col]
        estimated_x = (observed_y - b) / a if a != 0 else None
    else:
        estimated_x = None

    return {
        "slope": a,
        "intercept": b,
        "r2": model.score(X, y),
        "candidates": candidates,
        "estimated_file_id_from_anomaly": estimated_x,
        "df_with_residuals": df,
    }


def main():
    print("Logs / ETL File Anomaly Localization Demo")
    print("=" * 55)
    print("Simulating 10 000 ordered files (scale this to millions in real life).")

    df = generate_ordered_files(n_files=10_000, anomaly_id=6789)
    true_anomaly = df[df["is_anomaly"]]["file_id"].iloc[0]
    print(f"True anomalous file_id (injected): {true_anomaly}")

    result = localize_anomaly(df, residual_threshold=4.0)

    print(f"\nFitted model: metric ≈ {result['slope']:.4f} * file_id + {result['intercept']:.2f}")
    print(f"R² = {result['r2']:.6f}")

    print("\n--- Top candidate files (by residual z-score) ---")
    cands = result["candidates"][["file_id", "metric", "predicted", "residual", "z_residual"]]
    print(cands.head(5).to_string(index=False))

    if result["estimated_file_id_from_anomaly"] is not None:
        print(f"\nInverse prediction from the strongest anomaly metric:")
        print(f"  Estimated file_id ≈ {result['estimated_file_id_from_anomaly']:.1f}")

    print("\n=== Key Outcome ===")
    print(f"Search space reduced from {len(df):,} files to {len(result['candidates'])} candidates.")
    print("In the real case (3 M files → 5 candidates) this turns days of work into minutes.")


if __name__ == "__main__":
    main()
