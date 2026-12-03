"""
Pareto Principle (80/20 rule) applied to software bug prioritization.

Demonstrates how a small number of components typically cause the majority
of bugs/errors. Matches the presentation slides on focusing high-impact fixes.

Math concepts:
- Sorting and cumulative sum
- Percentage calculation
- Identifying the vital few (Pareto front)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_sample_bug_data(n_components: int = 20, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic bug counts that roughly follow a Pareto distribution."""
    rng = np.random.default_rng(seed)
    # Zipf-like / power-law distribution of bugs
    ranks = np.arange(1, n_components + 1)
    bugs = (rng.integers(5, 50) / ranks ** 1.2).astype(int) + rng.integers(0, 10, n_components)
    components = [f"Component_{chr(65 + i)}" if i < 26 else f"Component_{i}" for i in range(n_components)]
    return pd.DataFrame({"component": components, "bug_count": bugs}).sort_values("bug_count", ascending=False)


def pareto_analysis(df: pd.DataFrame, value_col: str = "bug_count", category_col: str = "component") -> pd.DataFrame:
    """
    Apply Pareto analysis.

    Returns DataFrame with cumulative percentage and flag for top contributors
    that account for ~80% of the total.
    """
    total = df[value_col].sum()
    df = df.sort_values(value_col, ascending=False).copy()
    df["cumulative_bugs"] = df[value_col].cumsum()
    df["cumulative_pct"] = df["cumulative_bugs"] / total * 100
    df["pct_of_total"] = df[value_col] / total * 100

    # Find the cutoff where cumulative reaches ~80%
    cutoff_idx = (df["cumulative_pct"] >= 80).idxmax()
    df["is_vital_few"] = df.index <= cutoff_idx

    return df


def plot_pareto(df: pd.DataFrame, title: str = "Pareto Chart: Bugs by Component"):
    """Classic Pareto chart: bars + cumulative percentage line."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Bars
    ax1.bar(df["component"], df["bug_count"], color="#6B46C1", alpha=0.8, label="Bug count")
    ax1.set_xlabel("Component")
    ax1.set_ylabel("Number of bugs", color="#6B46C1")
    ax1.tick_params(axis="x", rotation=45)
    ax1.tick_params(axis="y", labelcolor="#6B46C1")

    # Cumulative line
    ax2 = ax1.twinx()
    ax2.plot(df["component"], df["cumulative_pct"], color="#E53E3E", marker="o", linewidth=2, label="Cumulative %")
    ax2.axhline(80, color="gray", linestyle="--", alpha=0.7, label="80% threshold")
    ax2.set_ylabel("Cumulative percentage", color="#E53E3E")
    ax2.tick_params(axis="y", labelcolor="#E53E3E")
    ax2.set_ylim(0, 105)

    plt.title(title)
    fig.tight_layout()
    plt.show()

    # Print summary
    vital = df[df["is_vital_few"]]
    print(f"\n=== Pareto Summary ===")
    print(f"Total bugs: {df['bug_count'].sum()}")
    print(f"Vital few components ({len(vital)} / {len(df)} = {len(vital)/len(df)*100:.1f}%):")
    print(vital[["component", "bug_count", "cumulative_pct"]].to_string(index=False))
    print(f"These account for {vital['cumulative_pct'].iloc[-1]:.1f}% of all bugs.")


def main():
    print("Pareto Principle Demo – Prioritizing Bug Fixes")
    print("=" * 50)

    df = generate_sample_bug_data(n_components=15)
    result = pareto_analysis(df)
    print(result[["component", "bug_count", "pct_of_total", "cumulative_pct", "is_vital_few"]].to_string(index=False))

    plot_pareto(result)


if __name__ == "__main__":
    main()
