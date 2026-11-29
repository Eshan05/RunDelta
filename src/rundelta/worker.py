"""Run one experiment arm in a fresh process."""
from __future__ import annotations

import json
import os
import platform
import sys
from importlib.metadata import version

import numpy as np
from threadpoolctl import threadpool_info

from .digits import load_split, split_fingerprint
from .fingerprint import TensorBytes, fingerprint

THREAD_SETTINGS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS")


def environment():
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} {platform.version()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "threadpoolctl")},
        "thread_settings": {name: os.environ.get(name) for name in THREAD_SETTINGS},
        "threadpools": [
            {key: value for key, value in pool.items() if key != "filepath"}
            for pool in threadpool_info()
        ],
    }


def native_state(value):
    if isinstance(value, dict):
        return {key: native_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [native_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(native_state(item) for item in value)
    if hasattr(value, "detach"):
        tensor = value.detach().cpu()
        if str(tensor.dtype) == "torch.bfloat16":
            import torch

            # NumPy has no native BF16 dtype. Reinterpret the bits, not the values.
            data = tensor.resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            return TensorBytes(str(tensor.dtype), tuple(tensor.shape), data)
        return tensor.numpy()
    return value


def train_torch(cfg, *, inspect_model=None):
    import torch

    device = torch.device(cfg.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use the CUDA environment described in the README.")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(cfg["deterministic"])
    dt = torch.float64 if cfg["dtype"] == "float64" else torch.float32
    torch.manual_seed(cfg["seed"])
    X, y, train, held_out = load_split()
    dataset_hash = split_fingerprint(X, y, train, held_out)
    Xtr = torch.tensor(X[train] / 16.0, dtype=dt, device=device)
    ytr = torch.tensor(y[train], dtype=torch.long, device=device)
    Xte = torch.tensor(X[held_out] / 16.0, dtype=dt, device=device)
    n_tr = len(train)
    h = cfg["hidden"]
    # Initialize on CPU before casting or moving to keep the initial values paired.
    model = torch.nn.Sequential(
        torch.nn.Linear(64, h),
        torch.nn.ReLU(),
        torch.nn.Linear(h, h),
        torch.nn.ReLU(),
        torch.nn.Linear(h, 10),
    ).to(device=device, dtype=dt)
    if inspect_model is not None:
        inspect_model(model)
    bs = cfg["batch"]
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    shuffle_seed = cfg.get("shuffle_seed", cfg["seed"])
    g = torch.Generator().manual_seed(shuffle_seed)
    rng = None
    if cfg["shuffle"] != "torch":
        rng = np.random.default_rng(shuffle_seed if cfg["shuffle"] == "numpy_seeded" else None)
    trace = None
    if cfg.get("trace"):
        trace = {
            "device": {"type": device.type},
            "initial": {
                "model": fingerprint(native_state(model.state_dict())),
                "optimizer": fingerprint(native_state(opt.state_dict())),
            },
            "steps": [],
        }
        if device.type == "cuda":
            trace["device"].update(
                name=torch.cuda.get_device_name(device),
                capability=list(torch.cuda.get_device_capability(device)),
                cuda_runtime=torch.version.cuda,
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            )
    for epoch in range(1, cfg["epochs"] + 1):
        perm = torch.randperm(n_tr, generator=g) if rng is None else torch.tensor(rng.permutation(n_tr))
        for batch, i in enumerate(range(0, n_tr, bs), start=1):
            idx = perm[i:i + bs]
            device_idx = idx if device.type == "cpu" else idx.to(device)
            inputs, labels = Xtr[device_idx], ytr[device_idx]
            if trace is not None:
                step = {
                    "epoch": epoch,
                    "batch": batch,
                    "batch_data": fingerprint(native_state({
                        "ids": train[idx.numpy()], "inputs": inputs, "labels": labels,
                    })),
                }
            logits = model(inputs)
            if trace is not None:
                step["forward"] = fingerprint(native_state(logits))
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if trace is not None:
                step["loss"] = fingerprint(native_state(loss))
            opt.zero_grad()
            loss.backward()
            if trace is not None:
                step["gradients"] = fingerprint(native_state({name: p.grad for name, p in model.named_parameters()}))
            opt.step()
            if trace is not None:
                step["update"] = fingerprint(native_state({
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                }))
                trace["steps"].append(step)
    state = native_state(model.state_dict())
    rng_state = {
        "torch": native_state(torch.get_rng_state()),
        "shuffle": native_state(g.get_state()) if rng is None else rng.bit_generator.state,
    }
    if device.type == "cuda":
        rng_state["cuda"] = native_state(torch.cuda.get_rng_state(device))
    hashes = {
        "model": fingerprint(state),
        "optimizer": fingerprint(native_state(opt.state_dict())),
        "rng": fingerprint(rng_state),
    }
    with torch.no_grad():
        predictions = model(Xte).argmax(1).cpu().numpy()
    result = {
        "hashes": hashes,
        "acc": float((predictions == y[held_out]).mean()),
        "dataset_hash": dataset_hash,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    if trace is not None:
        result["trace"] = trace
    return state, predictions, result


def train_sklearn(cfg):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from .sklearn_state import fitted_fingerprint

    X, y, train, held_out = load_split()
    kind = cfg["model"]
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=50, random_state=cfg["seed"], n_jobs=cfg["n_jobs"])
    else:
        m = HistGradientBoostingClassifier(max_iter=30, random_state=cfg["seed"])
    m.fit(X[train], y[train])
    p = m.predict_proba(X[held_out])
    predictions = p.argmax(1)
    return {"probabilities": p}, predictions, {
        "hashes": {"fitted_state": fitted_fingerprint(m), "probabilities": fingerprint(p)},
        "acc": float((predictions == y[held_out]).mean()),
        "dataset_hash": split_fingerprint(X, y, train, held_out),
    }


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    state, predictions, result = (train_torch if cfg["lib"] == "torch" else train_sklearn)(cfg)
    np.savez(cfg["out"], predictions=predictions, **state)
    print(json.dumps(dict(result, environment=environment())))
