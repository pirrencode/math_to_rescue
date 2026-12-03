# Math to the Rescue

Python examples demonstrating how mathematical thinking helps in software and data engineering.

Companion code for the presentation *Math to the Rescue – Saving Complex Data Systems*.

## Examples

| File | Topic | Math used |
|------|--------|-----------|
| `examples/pareto_bug_analysis.py` | Prioritize bug fixes (80/20 rule) | Cumulative percentage, Pareto chart |
| `examples/airflow_anomaly_detection.py` | Debugging Airflow DAG runs | Z-score, IQR, linear regression |
| `examples/logs_anomaly_localization.py` | Find anomalous file among millions | Linear regression, residuals, inverse prediction |
| `examples/k8s_pod_anomaly.py` | Kubernetes pod metrics / logs | Z-score, rolling baseline, rate of change |

## Quick start

```bash
pip install -r requirements.txt

python examples/pareto_bug_analysis.py
python examples/airflow_anomaly_detection.py
python examples/logs_anomaly_localization.py
python examples/k8s_pod_anomaly.py
```

All scripts generate synthetic data so they run out of the box. Replace the data generators with real metrics from your systems (Airflow metadata DB, Prometheus, log files, etc.).

## Philosophy

> Mathematical thinking is an engineering superpower.

Use simple statistical and algorithmic ideas early to:
- Focus effort where it matters most (Pareto)
- Detect problems before they become incidents (anomaly detection)
- Dramatically reduce search spaces (interpolation / localization)
- Choose better algorithms and designs (Big-O thinking)
