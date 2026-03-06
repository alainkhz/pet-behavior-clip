from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence


@dataclass(frozen=True)
class AnomalyResult:
    flags: Dict[str, bool]
    messages: Dict[str, str]
    metrics: Dict[str, float]


def _ratio(time_seconds_by_label: Dict[str, float], keys: Sequence[str]) -> float:
    total = sum(time_seconds_by_label.values()) or 1.0
    v = sum(time_seconds_by_label.get(k, 0.0) for k in keys)
    return float(v / total)


def evaluate_anomaly_rules(
    time_seconds_by_label: Dict[str, float],
    rules: Dict[str, Any],
) -> AnomalyResult:
    active_ratio = _ratio(time_seconds_by_label, ["Active"])
    resting_ratio = _ratio(time_seconds_by_label, ["Resting"])
    eatdrink_ratio = _ratio(time_seconds_by_label, ["Eating/Drinking"])

    active_high = float(rules.get("active_high_ratio", 1.0))
    resting_high = float(rules.get("resting_high_ratio", 1.0))
    eatdrink_low = float(rules.get("eatdrink_low_ratio", 0.0))

    flags = {
        "active_too_high": active_ratio >= active_high,
        "resting_too_high": resting_ratio >= resting_high,
        "eatdrink_too_low": eatdrink_ratio <= eatdrink_low,
    }

    messages = {
        "active_too_high": "Active 比例偏高，可能有焦躁/環境壓力，建議檢查環境刺激、運動量與作息。",
        "resting_too_high": "Resting 比例偏高，可能不適或精神較差，建議留意食慾、精神、體溫與是否需要就醫評估。",
        "eatdrink_too_low": "Eating/Drinking 比例偏低（或未被拍到），建議確認是否有進食飲水，以及鏡頭是否涵蓋食盆/水盆。",
    }

    metrics = {
        "active_ratio": active_ratio,
        "resting_ratio": resting_ratio,
        "eatdrink_ratio": eatdrink_ratio,
        "threshold_active_high_ratio": active_high,
        "threshold_resting_high_ratio": resting_high,
        "threshold_eatdrink_low_ratio": eatdrink_low,
    }

    return AnomalyResult(flags=flags, messages=messages, metrics=metrics)

