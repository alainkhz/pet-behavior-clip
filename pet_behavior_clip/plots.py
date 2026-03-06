from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_behavior_distribution(
    ratio_by_label: Dict[str, float],
    *,
    outpath: str,
    title: str = "Behavior distribution",
) -> None:
    labels = list(ratio_by_label.keys())
    values = [ratio_by_label[k] * 100.0 for k in labels]

    plt.figure(figsize=(8, 4))
    sns.barplot(x=labels, y=values)
    plt.ylabel("Percent (%)")
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_timeline(
    timestamps: Sequence[float],
    labels: Sequence[str],
    *,
    outpath: str,
    title: str = "Behavior over time",
) -> None:
    if not timestamps or not labels:
        return
    uniq = list(dict.fromkeys(labels))
    y = [uniq.index(l) for l in labels]

    plt.figure(figsize=(12, 3.2))
    plt.scatter(timestamps, y, s=10, alpha=0.9)
    plt.yticks(range(len(uniq)), uniq)
    plt.xlabel("Time (s)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_transition_heatmap(
    matrix: List[List[int]],
    labels: Sequence[str],
    *,
    outpath: str,
    title: str = "Transition matrix",
) -> None:
    if not matrix or not labels:
        return
    arr = np.array(matrix, dtype=np.float32)

    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(arr, annot=True, fmt=".0f", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("To")
    plt.ylabel("From")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()

