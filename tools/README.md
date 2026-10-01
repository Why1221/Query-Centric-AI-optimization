# Check your environment

Run the smoke test from the repository root after installing `requirements.txt`:

```bash
python tools/smoke_test.py
```

The command checks the estimators and selection policies, then runs the LLM evaluator on synthetic Math, Code and General inputs. It needs no GPU or model downloads. Temporary inputs and outputs are removed when the check finishes.

A successful run ends with `Offline checks passed`. The smoke test checks the CPU environment and experiment logic, not benchmark quality or GPU generation. Follow the [TPC-DS guide](../TPC-DS/README.md) or [LLM guide](../LLM/README.md) to run experiments on benchmark data.
