from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List

import pandas as pd


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_json(path: str, data: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_per_frame_csv(
    path: str,
    rows: List[Dict[str, Any]],
) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")

