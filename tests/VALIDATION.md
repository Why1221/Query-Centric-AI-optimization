# Artifact validation

The portable artifact was checked on 2026-10-01 with Python 3.10 and the pinned CPU dependencies. Validation outputs remain local and are excluded from the release.

## Completed checks

- Offline estimator, cache, selection, tie and chunk-coverage tests.
- Synthetic Math, Code and General evaluation through the public command-line runner.
- Q13 on the existing TPC-DS CSV export, including AQP, PM, shared labels, Logistic Regression, XGBoost and BARGAIN.
- Q13 PM aggregate and oracle fraction matched the frozen research result for the tested split.
- Qwen3-8B Math, Code and General PM quality and call counts matched the original implementation on the saved response pools.
- A fresh scale-factor-one DuckDB database was generated outside the repository and processed through the public TPC-DS runner. The tested Q13 label population matched the original ordered label hash.
- MiniLM and Nomic CPU encoders produced finite outputs with the expected dimensions using existing local pinned weights. No model weights were copied into the release.
- All nine upstream BARGAIN Python files at the pinned commit matched the research snapshot byte for byte.
- Python and Bash syntax, local Markdown links, publication file sizes, stripped notebook outputs and selected private-path/credential patterns were checked.

## Not rerun for packaging

The four-generator GPU generation workload, the complete embedding evaluation, and every repeated paper experiment were not rerun. The model-download entry point was not used to redownload existing weights. The CPU checks used the installed research environment, not a fresh installation of the full GPU stack. A source release and these checks do not by themselves establish a VLDB reproducibility badge.

Run `python tools/smoke_test.py` and follow the workload READMEs to validate a new machine. Retain the generated manifests and input pools when comparing numerical results.
