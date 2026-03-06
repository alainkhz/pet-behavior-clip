from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SmoothedFrame:
    label: str
    confidence: float
    probs: Optional[Dict[str, float]] = None


def _window_bounds(i: int, n: int, w: int) -> Tuple[int, int]:
    if w <= 1:
        return i, i + 1
    half = w // 2
    start = max(0, i - half)
    end = min(n, i + half + 1)
    return start, end


def smooth_majority(
    labels: Sequence[str],
    *,
    window_size: int,
) -> List[SmoothedFrame]:
    n = len(labels)
    if n == 0:
        return []
    w = max(1, int(window_size))

    out: List[SmoothedFrame] = []
    for i in range(n):
        a, b = _window_bounds(i, n, w)
        window = labels[a:b]
        c = Counter(window)
        winner, count = max(c.items(), key=lambda kv: kv[1])
        conf = float(count / len(window)) if window else 0.0
        out.append(SmoothedFrame(label=winner, confidence=conf))
    return out


def smooth_softmax(
    probs: Sequence[Dict[str, float]],
    group_order: Sequence[str],
    *,
    window_size: int,
) -> List[SmoothedFrame]:
    n = len(probs)
    if n == 0:
        return []
    w = max(1, int(window_size))

    out: List[SmoothedFrame] = []
    for i in range(n):
        a, b = _window_bounds(i, n, w)
        m = np.zeros((b - a, len(group_order)), dtype=np.float32)
        for j, d in enumerate(probs[a:b]):
            m[j, :] = np.array([float(d.get(g, 0.0)) for g in group_order], dtype=np.float32)
        avg = m.mean(axis=0) if m.size else np.zeros((len(group_order),), dtype=np.float32)
        idx = int(avg.argmax()) if avg.size else 0
        label = group_order[idx] if group_order else "unknown"
        conf = float(avg[idx]) if avg.size else 0.0
        out_probs = {g: float(avg[k]) for k, g in enumerate(group_order)}
        out.append(SmoothedFrame(label=label, confidence=conf, probs=out_probs))
    return out


def smooth(
    *,
    method: str,
    raw_labels: Sequence[str],
    raw_probs_by_group: Sequence[Dict[str, float]],
    group_order: Sequence[str],
    window_size: int,
) -> List[SmoothedFrame]:
    m = (method or "none").lower().strip()
    if m == "none":
        out: List[SmoothedFrame] = []
        for lab, pb in zip(raw_labels, raw_probs_by_group):
            conf = float(pb.get(lab, pb.get("No Dog Detected", 0.0))) if pb else 0.0
            out.append(SmoothedFrame(label=lab, confidence=conf, probs=pb))
        return out
    if m == "majority":
        return smooth_majority(raw_labels, window_size=window_size)
    if m == "softmax":
        return smooth_softmax(raw_probs_by_group, group_order, window_size=window_size)
    raise ValueError(f"Unknown smooth method: {method}")

