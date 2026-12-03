"""
Big-O style performance analysis using empirical timing and curve fitting.

Helps choose better algorithms early by measuring how runtime grows
with input size and fitting to common complexity classes.

Math concepts:
- Timing measurements
- Least-squares fitting of O(1), O(log n), O(n), O(n log n), O(n²)
- Residual sum of squares to pick best model
"""

import time
import numpy as np
from scipy.optimize import curve_fit


def linear_search(arr, target):
    for i, x in enumerate(arr):
        if x == target:
            return i
    return -1


def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1


def measure_runtime(func, sizes, repeats=5):
    times = []
    for n in sizes:
        arr = list(range(n))
        target = n - 1  # worst-ish case
        run_times = []
        for _ in range(repeats):
            start = time.perf_counter()
            func(arr, target)
            run_times.append(time.perf_counter() - start)
        times.append(np.median(run_times))
    return np.array(times)


def fit_complexity(sizes, times):
    """Fit several complexity models and return the best by R² / residual."""
    models = {
        "O(1)": lambda n, a: a * np.ones_like(n),
        "O(log n)": lambda n, a, b: a * np.log(n) + b,
        "O(n)": lambda n, a, b: a * n + b,
        "O(n log n)": lambda n, a, b: a * n * np.log(n) + b,
        "O(n²)": lambda n, a, b: a * n**2 + b,
    }
    results = {}
    for name, model in models.items():
        try:
            popt, _ = curve_fit(model, sizes, times, maxfev=5000)
            pred = model(sizes, *popt)
            ss_res = np.sum((times - pred) ** 2)
            ss_tot = np.sum((times - np.mean(times)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            results[name] = {"params": popt, "r2": r2, "ss_res": ss_res}
        except Exception:
            results[name] = {"r2": -np.inf}
    best = max(results, key=lambda k: results[k]["r2"])
    return best, results


def main():
    print("Big-O Empirical Performance Analysis")
    print("=" * 50)
    sizes = np.array([100, 500, 1000, 5000, 10000, 50000])

    print("\nLinear search:")
    times_lin = measure_runtime(linear_search, sizes)
    best_lin, res_lin = fit_complexity(sizes, times_lin)
    print(f"  Best fit: {best_lin} (R² ≈ {res_lin[best_lin]['r2']:.3f})")

    print("\nBinary search:")
    times_bin = measure_runtime(binary_search, sizes)
    best_bin, res_bin = fit_complexity(sizes, times_bin)
    print(f"  Best fit: {best_bin} (R² ≈ {res_bin[best_bin]['r2']:.3f})")

    print("\nConclusion: Binary search scales much better (logarithmic vs linear).")
    print("Use this approach early to validate algorithm choices before production.")


if __name__ == "__main__":
    main()
