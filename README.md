# Gaussian Mixture Clusterer

A dependency-free Python implementation of one-dimensional Gaussian mixture clustering trained with expectation maximization (EM).

## What it does

- Fits a configurable mixture of Gaussian components to numeric observations.
- Learns component weights, means, and variances with EM.
- Uses deterministic quantile-based initialization for reproducible runs.
- Returns posterior cluster probabilities for every observation.
- Produces a JSON report with model parameters and log-likelihood progress.
- Runs entirely on the Python standard library.

This project is an inspectable baseline for soft clustering. Unlike hard clustering, each observation receives a probability for every component, which is useful when boundaries are uncertain.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m gaussian_mixture.cli \
  --data examples/measurements.csv \
  --components 2 \
  --output report.json
```

The input CSV must contain a numeric `value` column. The report includes posterior probabilities, selected cluster assignments, component means, variances, weights, and final log likelihood.

## Methodology

EM alternates between an expectation step, which computes each observation's posterior membership probabilities, and a maximization step, which updates weights, means, and variances from those probabilities. Iteration stops after the configured limit; this small implementation also stops early when log-likelihood improvement falls below its tolerance.

Initialization is deterministic: sorted observations provide evenly spaced starting means, avoiding an unrepeatable random seed while keeping the example easy to inspect.

## CLI options

| Option | Description |
|---|---|
| `--data` | Input CSV path. |
| `--value-column` | Numeric column name (default: `value`). |
| `--components` | Number of Gaussian components (default: `2`). |
| `--iterations` | Maximum EM iterations (default: `100`). |
| `--output` | Optional JSON report path; output is also printed. |

## Development

```bash
python -m unittest discover -s tests -v
python -m gaussian_mixture.cli --data examples/measurements.csv --components 2
```

## Limitations

- This version handles one numeric feature at a time.
- EM can converge to local optima and is sensitive to initialization.
- The implementation does not select the number of components automatically.
- Very small or degenerate datasets can yield unstable variance estimates.

## License

MIT. See [LICENSE](LICENSE).
