import json
import os
import time
from contextlib import contextmanager

import numpy as np


@contextmanager
def profile_time(store, key: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        store[key] = float(store.get(key, 0.0) + (time.perf_counter() - start))


def add_metric(store, key: str, value=1.0):
    store[key] = float(store.get(key, 0.0) + value)


def summarize_numeric_dicts(dicts):
    if not dicts:
        return {"count": 0, "sum": {}, "mean": {}, "max": {}, "min": {}}

    keys = sorted({key for item in dicts for key in item.keys()})
    summary = {"count": len(dicts), "sum": {}, "mean": {}, "max": {}, "min": {}}
    for key in keys:
        values = [float(item[key]) for item in dicts if key in item]
        if not values:
            continue
        summary["sum"][key] = float(sum(values))
        summary["mean"][key] = float(sum(values) / len(values))
        summary["max"][key] = float(max(values))
        summary["min"][key] = float(min(values))
    return summary


def append_jsonl(path: str, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        try:
            return obj.tolist()
        except Exception:
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
