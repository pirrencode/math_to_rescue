"""
Math-based quality checks for the sample application and use cases.

Runs performance measurements, statistical tests, and complexity proxies
to flag potential issues. Used by GitHub Actions.
"""

import sys
import time
import importlib.util
from pathlib import Path

import numpy as np

# Ensure we can import app
sys.path.insert(0, str(Path(__file__).parent.parent))

import app


def measure_function_times(func, data, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func(data)
        times.append(time.perf_counter() - start)
    return np.array(times)


def check_performance_ratio():
    """Compare efficient vs inefficient implementations using timing statistics."""
    data = app.generate_sample_data(1000)
    times_eff = measure_function_times(app.process_records_efficient, data)
    # Use smaller data for inefficient to keep CI fast
    times_ineff = measure_function_times(app.process_records_inefficient, data[:300])

    mean_eff = times_eff.mean()
    mean_ineff = times_ineff.mean()
    # Rough scaling: inefficient is O(n²) so on 300 items should still be slower relatively
    ratio = mean_ineff / mean_eff if mean_eff > 0 else float("inf")

    print(f"Efficient mean time: {mean_eff:.6f}s")
    print(f"Inefficient mean time (on 300 items): {mean_ineff:.6f}s")
    print(f"Ratio: {ratio:.1f}x")

    # Simple quality gate: inefficient should not be dramatically better (sanity)
    # and we flag if efficient is unexpectedly slow
    if mean_eff > 0.5:  # arbitrary threshold for this sample size
        print("WARNING: Efficient path slower than expected – investigate.")
        return False
    print("Performance check passed.")
    return True


def check_anomaly_function():
    """Verify z-score anomaly detector with known data."""
    values = [10, 11, 9, 10.5, 100, 10, 9.5]  # clear outlier
    anomalies = app.detect_anomalies_simple(values, threshold=2.5)
    if 4 not in anomalies:
        print("ERROR: Failed to detect injected anomaly.")
        return False
    print(f"Anomaly detector correctly flagged indices: {anomalies}")
    return True


def check_statistical_properties():
    """Basic statistical sanity on generated data."""
    data = app.generate_sample_data(1000)
    amounts = [r["amount"] for r in data]
    arr = np.array(amounts)
    mean = arr.mean()
    std = arr.std()
    if not (40 < mean < 70):
        print(f"WARNING: Unexpected mean amount {mean:.2f}")
        return False
    if std < 10 or std > 40:
        print(f"WARNING: Unexpected std {std:.2f}")
        return False
    print(f"Data stats OK – mean={mean:.1f}, std={std:.1f}")
    return True


def run_use_case_smokes():
    """Smoke-test that use case modules can be imported and main() runs."""
    use_case_dir = Path(__file__).parent.parent / "use_cases"
    modules = [
        "pareto_bug_analysis",
        "airflow_anomaly_detection",
        "logs_anomaly_localization",
        "k8s_pod_anomaly",
        "big_o_performance_analysis",
        "statistical_quality_control",
        "entropy_log_analysis",
    ]
    all_ok = True
    for name in modules:
        path = use_case_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            if hasattr(mod, "main"):
                mod.main()
            print(f"✓ {name} OK")
        except Exception as e:
            print(f"✗ {name} FAILED: {e}")
            all_ok = False
    return all_ok


def main():
    print("=== Math-based Quality Check ===")
    results = [
        check_performance_ratio(),
        check_anomaly_function(),
        check_statistical_properties(),
        run_use_case_smokes(),
    ]
    if all(results):
        print("\nAll math quality checks passed.")
        sys.exit(0)
    else:
        print("\nSome quality checks failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
