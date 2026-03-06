from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class VideoStats:
    seconds_per_sample: float
    time_seconds_by_label: Dict[str, float]
    ratio_by_label: Dict[str, float]
    transition_counts: Dict[str, Dict[str, int]]
    transition_matrix: List[List[int]]
    transition_labels: List[str]
    transitions_total: int


def compute_time_stats(
    labels: Sequence[str],
    *,
    seconds_per_sample: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    time_seconds_by_label: Dict[str, float] = {}
    for lab in labels:
        time_seconds_by_label[lab] = time_seconds_by_label.get(lab, 0.0) + float(seconds_per_sample)

    total = sum(time_seconds_by_label.values()) or 1.0
    ratio_by_label = {k: float(v / total) for k, v in time_seconds_by_label.items()}
    return time_seconds_by_label, ratio_by_label


def compute_transition_matrix(
    labels: Sequence[str],
    *,
    label_order: Sequence[str] | None = None,
) -> Tuple[Dict[str, Dict[str, int]], List[List[int]], List[str], int]:
    if not labels:
        return {}, [], [], 0

    uniq = list(dict.fromkeys(labels))  # preserve order of first appearance
    order = list(label_order) if label_order else uniq
    idx = {lab: i for i, lab in enumerate(order)}
    mat = np.zeros((len(order), len(order)), dtype=np.int64)
    counts: Dict[str, Dict[str, int]] = {a: {b: 0 for b in order} for a in order}

    total_transitions = 0
    for a, b in zip(labels, labels[1:]):
        if a == b:
            continue
        if a not in idx or b not in idx:
            continue
        mat[idx[a], idx[b]] += 1
        counts[a][b] += 1
        total_transitions += 1

    return counts, mat.tolist(), order, total_transitions


def compute_video_stats(
    labels: Sequence[str],
    *,
    fps: float,
    frame_interval: int,
    label_order: Sequence[str] | None = None,
) -> VideoStats:
    seconds_per_sample = float(frame_interval / fps) if fps > 0 else 0.0
    time_seconds_by_label, ratio_by_label = compute_time_stats(
        labels, seconds_per_sample=seconds_per_sample
    )
    counts, mat, order, total = compute_transition_matrix(labels, label_order=label_order)
    return VideoStats(
        seconds_per_sample=seconds_per_sample,
        time_seconds_by_label=time_seconds_by_label,
        ratio_by_label=ratio_by_label,
        transition_counts=counts,
        transition_matrix=mat,
        transition_labels=order,
        transitions_total=total,
    )

