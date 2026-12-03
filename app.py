"""
Sample application demonstrating functions that can be profiled,
analyzed for performance, and quality-checked with mathematical methods.

Contains both efficient and intentionally less-efficient implementations
so the math-based quality checks can detect differences.
"""

import time
from typing import List


def process_records_efficient(records: List[dict]) -> float:
    """O(n) aggregation – preferred."""
    total = 0.0
    count = 0
    for r in records:
        if "amount" in r:
            total += r["amount"]
            count += 1
    return total / count if count else 0.0


def process_records_inefficient(records: List[dict]) -> float:
    """O(n²) nested loop – should be flagged by performance math checks."""
    total = 0.0
    for i in range(len(records)):
        for j in range(len(records)):
            if i == j and "amount" in records[i]:
                total += records[i]["amount"]
    count = sum(1 for r in records if "amount" in r)
    return total / count if count else 0.0


def detect_anomalies_simple(values: List[float], threshold: float = 3.0) -> List[int]:
    """Z-score based anomaly indices."""
    if not values:
        return []
    arr = values
    mean = sum(arr) / len(arr)
    variance = sum((x - mean) ** 2 for x in arr) / len(arr)
    std = variance ** 0.5
    if std == 0:
        return []
    return [i for i, x in enumerate(arr) if abs(x - mean) / std > threshold]


def generate_sample_data(n: int = 1000) -> List[dict]:
    """Generate synthetic records for testing."""
    import random
    random.seed(42)
    return [{"id": i, "amount": random.uniform(10, 100)} for i in range(n)]


def main():
    print("Sample App – Math-aware Processing")
    print("=" * 40)
    data = generate_sample_data(5000)

    start = time.perf_counter()
    avg_eff = process_records_efficient(data)
    t_eff = time.perf_counter() - start

    start = time.perf_counter()
    avg_ineff = process_records_inefficient(data[:200])  # smaller to avoid long run
    t_ineff = time.perf_counter() - start

    print(f"Efficient avg: {avg_eff:.2f} (time: {t_eff:.4f}s)")
    print(f"Inefficient avg: {avg_ineff:.2f} (time: {t_ineff:.4f}s on smaller set)")

    values = [r["amount"] for r in data]
    anomalies = detect_anomalies_simple(values)
    print(f"Anomalies detected in sample: {len(anomalies)}")


if __name__ == "__main__":
    main()
