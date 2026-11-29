from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def run_once(cfg: dict, env: dict | None = None, *, trace: bool = False) -> dict:
    if trace and cfg["lib"] != "torch":
        raise ValueError("Trajectory recording requires the Torch workload")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "state.npz"
        child_env = dict(os.environ)
        for name in ("MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            child_env.pop(name, None)
        child_env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONHASHSEED="0")
        child_env.update(env or {})
        if cfg.get("device") == "cuda" and cfg["deterministic"]:
            child_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        src = str(Path(__file__).resolve().parents[1])
        child_env["PYTHONPATH"] = src
        result = subprocess.run(
            [sys.executable, "-m", "rundelta.worker", json.dumps(dict(cfg, out=str(out), trace=trace))],
            capture_output=True, text=True, env=child_env, timeout=120,
        )
        if result.returncode:
            raise RuntimeError(f"Worker failed ({result.returncode}):\n{result.stderr.strip()}")
        run = json.loads(result.stdout.strip().splitlines()[-1])
        with np.load(out, allow_pickle=False) as contents:
            run["predictions"] = contents["predictions"]
            run["state"] = {name: contents[name] for name in contents.files if name != "predictions"}
        run["config"] = cfg
        return run


def summarize(runs: list[dict]) -> dict:
    """Compare like-shaped native snapshots and held-out predictions."""
    first = runs[0]
    if any(run["dataset_hash"] != first["dataset_hash"] for run in runs):
        raise ValueError("Cannot compare runs on different data")
    max_diff = 0.0
    for run in runs:
        if run["state"].keys() != first["state"].keys():
            raise ValueError("Cannot compare runs with different state keys")
        for name, ref in first["state"].items():
            value = run["state"][name]
            if value.shape != ref.shape:
                raise ValueError(f"Cannot compare different shapes for {name}")
            # Promote only for numerical error, never for identity.
            diff = float(np.max(np.abs(value.astype(np.float64) - ref.astype(np.float64))))
            if not np.isfinite(diff):
                raise ValueError(f"Nonfinite numerical difference for {name}")
            max_diff = max(max_diff, diff)
    return {
        "n": len(runs),
        "distinct_hashes": {kind: len({run["hashes"][kind] for run in runs}) for kind in first["hashes"]},
        "max_abs_diff_vs_first": max_diff,
        "max_prediction_changes_vs_first": max(
            int(np.count_nonzero(run["predictions"] != first["predictions"])) for run in runs
        ),
        "acc_min": min(run["acc"] for run in runs),
        "acc_max": max(run["acc"] for run in runs),
    }
