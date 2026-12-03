"""
Information-theoretic analysis of logs for anomaly / pattern detection.

Compute Shannon entropy of log message distributions or token frequencies.
Sudden drops or spikes in entropy can indicate repetitive errors or novel issues.

Math concepts:
- Shannon entropy H = -Σ p_i log2(p_i)
- Useful for detecting repetitive failure patterns or unexpected diversity
"""

import numpy as np
import pandas as pd
from collections import Counter


def shannon_entropy(counts: Counter) -> float:
    """Compute Shannon entropy (bits) from a frequency counter."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array(list(counts.values())) / total
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def analyze_log_entropy(messages: list[str]) -> dict:
    """Tokenize simply by whitespace and compute entropy of word distribution."""
    words = []
    for msg in messages:
        words.extend(msg.lower().split())
    counter = Counter(words)
    ent = shannon_entropy(counter)
    return {
        "entropy": ent,
        "unique_tokens": len(counter),
        "total_tokens": sum(counter.values()),
        "most_common": counter.most_common(5),
    }


def main():
    print("Entropy-based Log Analysis Demo")
    print("=" * 50)

    normal_logs = [
        "request processed successfully user 123",
        "request processed successfully user 456",
        "cache hit for key abc",
        "request processed successfully user 789",
        "database query completed in 45ms",
    ] * 20

    anomaly_logs = normal_logs + [
        "ERROR connection refused to database",
        "ERROR connection refused to database",
        "ERROR connection refused to database",
        "ERROR connection refused to database",
        "ERROR connection refused to database",
    ]

    normal_stats = analyze_log_entropy(normal_logs)
    anomaly_stats = analyze_log_entropy(anomaly_logs)

    print("Normal logs:")
    print(f"  Entropy: {normal_stats['entropy']:.3f} bits")
    print(f"  Unique tokens: {normal_stats['unique_tokens']}")

    print("\nLogs with repeated errors:")
    print(f"  Entropy: {anomaly_stats['entropy']:.3f} bits")
    print(f"  Unique tokens: {anomaly_stats['unique_tokens']}")
    print(f"  Most common: {anomaly_stats['most_common']}")

    print("\n→ Lower entropy often signals repetitive error storms.")
    print("   Higher sudden entropy can signal novel failure modes.")


if __name__ == "__main__":
    main()
