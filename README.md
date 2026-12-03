# Math to the Rescue

Python use cases demonstrating how mathematical thinking helps debug and optimize software and data systems.

Companion code for the presentation *Math to the Rescue – Saving Complex Data Systems*.

## Use Cases

| File | Topic | Math used |
|------|--------|-----------|
| `use_cases/pareto_bug_analysis.py` | Prioritize bug fixes (80/20 rule) | Cumulative percentage, Pareto chart |
| `use_cases/airflow_anomaly_detection.py` | Debugging Airflow DAG runs | Z-score, IQR, linear regression |
| `use_cases/logs_anomaly_localization.py` | Find anomalous file among millions | Linear regression, residuals, inverse prediction |
| `use_cases/k8s_pod_anomaly.py` | Kubernetes pod metrics / logs | Z-score, rolling baseline, rate of change |
| `use_cases/big_o_performance_analysis.py` | Empirical complexity analysis | Timing + curve fitting to O(n), O(log n), … |
| `use_cases/statistical_quality_control.py` | Process control for metrics | Shewhart control charts (μ ± 3σ) |
| `use_cases/entropy_log_analysis.py` | Log pattern / anomaly detection | Shannon entropy |

## Sample Application

`app.py` contains efficient and less-efficient implementations of data processing plus a simple z-score anomaly detector. It is used by the quality checks.

## Math-based Quality CI

The workflow `.github/workflows/math_quality_check.yml` runs automatically on commits that touch Python files and can also be triggered manually from the Actions tab.

It:
- Compiles all Python files
- Runs performance comparisons (efficient vs inefficient paths)
- Validates statistical properties and anomaly detection
- Smoke-tests all use-case scripts

## Quick start

```bash
pip install -r requirements.txt

python app.py
python use_cases/pareto_bug_analysis.py
python use_cases/airflow_anomaly_detection.py
# ... other use cases

# Run the same checks as CI
python scripts/math_quality_check.py
```

All scripts generate synthetic data so they run out of the box. Replace the data generators with real metrics from your systems (Airflow metadata DB, Prometheus, log files, etc.).

## Philosophy

> Mathematical thinking is an engineering superpower.

Use simple statistical and algorithmic ideas early to:
- Focus effort where it matters most (Pareto)
- Detect problems before they become incidents (anomaly detection, control charts, entropy)
- Dramatically reduce search spaces (interpolation / localization)
- Choose better algorithms and designs (Big-O thinking)
- Continuously check quality with math-powered CI
