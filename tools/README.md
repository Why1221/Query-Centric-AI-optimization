# Artifact tools

Run commands from the repository root.

```bash
python tools/smoke_test.py
python tools/build_release.py
```

`smoke_test.py` runs offline kernel tests and a small synthetic fixed-pool evaluation. It uses a temporary directory and performs no downloads or model inference.

`build_release.py` audits the files intended for Git. It rejects files over 1 MiB, saved notebook outputs, publication symlinks, selected credential patterns and workstation-specific paths. Commit the repository directory directly after reviewing the files.

Use `--check-tree` to check that every file outside `.git` is suitable for uploading the whole directory. The stricter check also reports ignored local datasets and caches. It does not remove files. When testing a clean upload directory, set `PYTHONDONTWRITEBYTECODE=1` to avoid creating Python caches.

The check is a safeguard, not a complete privacy or license audit. Review the publication contents yourself. If `.git` is present, the tool fails when excluded files are already tracked. Deleting a large file does not remove it from existing Git history. The tool does not initialize a repository, change a remote, or push to GitHub.
