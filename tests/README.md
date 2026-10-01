# Offline checks

From the repository root:

```bash
python -m pip install -r requirements.txt
python tests/test_kernels.py
python tools/smoke_test.py
```

The tests check undefined AVG handling, sampling multiplicity and distinct-row accounting, the online plateau rule, label-cache access, shared-execution order invariance, PM branch identity, tied RM scores and complete token coverage in chunking. The smoke test also runs the command-line LLM evaluator on synthetic Math, Code and General pools.

These checks do not generate benchmark data, download models, execute generated candidate code, or prove that a hardware-dependent GPU generation environment is configured correctly.

See [VALIDATION.md](VALIDATION.md) for the packaging-time checks on real inputs and the workloads that were not rerun.
