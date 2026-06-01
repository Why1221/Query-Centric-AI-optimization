"""Execute generated code against MBPP test_list, returning correctness.

Safety: runs in a subprocess with a wall-clock timeout. We do NOT isolate the
filesystem/network here — callers should ensure the sandbox is configured at
a higher level (firejail/bubblewrap/docker) when running untrusted output.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence


CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    """Extract python code from a model response.

    Strategy: prefer the largest ```python ... ``` block; otherwise return the
    full text (the model may have emitted raw code).
    """
    matches = CODE_FENCE_RE.findall(text)
    if matches:
        return max(matches, key=len).strip()
    return text.strip()


def run_tests(
    code: str,
    test_list: Sequence[str],
    timeout: float = 3.0,
    python_bin: Optional[str] = None,
) -> Dict[str, object]:
    """Run `test_list` against `code` in a subprocess.

    Returns:
        {
          "passed": bool,               # all tests passed without error
          "n_passed": int,
          "n_total": int,
          "error": str | None,          # stderr tail or exception name
          "timeout": bool,
        }
    """
    python_bin = python_bin or sys.executable
    n_total = len(test_list)

    script_parts: List[str] = [code, ""]
    for i, test in enumerate(test_list):
        script_parts.append(
            "try:\n"
            f"    {test}\n"
            f"    print('MBPP_PASS_{i}')\n"
            "except Exception as _e:\n"
            f"    print('MBPP_FAIL_{i}:' + type(_e).__name__ + ':' + str(_e)[:200])\n"
        )
    script = "\n".join(script_parts)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = f.name

    try:
        result = subprocess.run(
            [python_bin, path],
            capture_output=True,
            timeout=timeout,
            text=True,
        )
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        n_passed = sum(1 for line in stdout.splitlines() if line.startswith("MBPP_PASS_"))
        passed = n_passed == n_total and result.returncode == 0
        error = None
        if not passed:
            if stderr:
                error = stderr[-500:]
            else:
                fails = [line for line in stdout.splitlines() if line.startswith("MBPP_FAIL_")]
                if fails:
                    error = fails[0][:500]
        return {
            "passed": passed,
            "n_passed": n_passed,
            "n_total": n_total,
            "error": error,
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "n_passed": 0,
            "n_total": n_total,
            "error": "timeout",
            "timeout": True,
        }
    except Exception as e:
        return {
            "passed": False,
            "n_passed": 0,
            "n_total": n_total,
            "error": f"{type(e).__name__}: {str(e)[:200]}",
            "timeout": False,
        }
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def evaluate_response(text: str, test_list: Sequence[str], timeout: float = 3.0) -> Dict[str, object]:
    code = extract_python_code(text)
    return run_tests(code, test_list, timeout=timeout)
