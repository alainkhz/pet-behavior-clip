from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class LLMConfig:
    enabled: bool = False
    provider: str = "openai"  # "openai", "gemini" or "openrouter"
    model: str = "gpt-4.1-mini"
    temperature: float = 0.4
    max_tokens: int = 700
    system_prompt: str = (
        "你是一位動物行為分析助理。請根據提供的行為統計資料，"
        "以繁體中文輸出清晰、具體、可行的行為摘要、趨勢與照護建議。"
        "若資料不足請明確指出不確定性。"
    )


@dataclass
class AnalyzerConfig:
    video_path: str
    outdir: str

    frame_interval: int = 5
    confidence_threshold: float = 0.35
    include_no_dog: bool = False

    smooth_method: str = "softmax"  # none | majority | softmax
    smooth_window_seconds: float = 5.0

    device: Optional[str] = None  # None -> auto
    clip_model_name: str = "openai/clip-vit-base-patch32"

    anomaly_rules: Dict[str, Any] = field(
        default_factory=lambda: {
            "active_high_ratio": 0.65,  # Active 過高 -> 焦躁（比例）
            "resting_high_ratio": 0.85,  # Resting 過久 -> 可能不適（比例）
            "eatdrink_low_ratio": 0.03,  # Eating/Drinking 過少（比例）
        }
    )

    llm: LLMConfig = field(default_factory=LLMConfig)
    ask: Optional[str] = None

