from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from .anomaly import evaluate_anomaly_rules
from .clip_zeroshot import CLIPZeroShotClassifier
from .config import AnalyzerConfig, LLMConfig
from .io_utils import ensure_dir, write_json, write_per_frame_csv
from .labels import make_label_space
from .plots import plot_behavior_distribution
from .smoothing import smooth
from .stats import compute_video_stats
from .video import open_video, iter_sampled_frames_rgb


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pet behavior analysis with zero-shot CLIP")

    p.add_argument("--video", required=True, help="Path to local video (mp4 etc.)")
    p.add_argument("--outdir", required=True, help="Output directory")

    p.add_argument("--frame-interval", type=int, default=5, help="Extract 1 frame every N frames")
    p.add_argument("--confidence-threshold", type=float, default=0.35, help="Below -> uncertain")
    p.add_argument(
        "--smooth-method",
        default="softmax",
        choices=["none", "majority", "softmax"],
        help="Smoothing method",
    )
    p.add_argument(
        "--smooth-window-seconds",
        type=float,
        default=5.0,
        help="Smoothing window size (seconds)",
    )
    p.add_argument(
        "--include-no-dog",
        action="store_true",
        help="Add 'No Dog Detected' negative class",
    )
    p.add_argument("--device", default=None, help="cpu/cuda/mps (default: auto)")
    p.add_argument(
        "--clip-model",
        default="openai/clip-vit-base-patch32",
        help="HuggingFace CLIP model name",
    )

    p.add_argument("--llm", action="store_true", help="Generate LLM report")
    p.add_argument(
        "--llm-provider",
        default="openai",
        choices=["openai", "gemini", "openrouter"],
        help="LLM provider",
    )
    p.add_argument("--llm-model", default="gpt-4.1-mini", help="LLM model name")
    p.add_argument("--llm-temperature", type=float, default=0.4, help="LLM temperature")
    p.add_argument("--llm-max-tokens", type=int, default=700, help="LLM max output tokens")
    p.add_argument(
        "--llm-system-prompt",
        default=None,
        help="Override system prompt text (optional)",
    )
    p.add_argument(
        "--llm-system-prompt-file",
        default=None,
        help="Load system prompt from a UTF-8 text file (optional)",
    )
    p.add_argument("--ask", default=None, help="Ask a question to the LLM using stats context")

    return p.parse_args(argv)


def _make_config(ns: argparse.Namespace) -> AnalyzerConfig:
    system_prompt = None
    if ns.llm_system_prompt_file:
        with open(str(ns.llm_system_prompt_file), "r", encoding="utf-8") as f:
            system_prompt = f.read().strip()
    elif ns.llm_system_prompt:
        system_prompt = str(ns.llm_system_prompt).strip()

    llm = LLMConfig(
        enabled=bool(ns.llm),
        provider=str(ns.llm_provider),
        model=str(ns.llm_model),
        temperature=float(ns.llm_temperature),
        max_tokens=int(ns.llm_max_tokens),
        system_prompt=(system_prompt if system_prompt else LLMConfig().system_prompt),
    )
    return AnalyzerConfig(
        video_path=str(ns.video),
        outdir=str(ns.outdir),
        frame_interval=int(ns.frame_interval),
        confidence_threshold=float(ns.confidence_threshold),
        include_no_dog=bool(ns.include_no_dog),
        smooth_method=str(ns.smooth_method),
        smooth_window_seconds=float(ns.smooth_window_seconds),
        device=(str(ns.device) if ns.device else None),
        clip_model_name=str(ns.clip_model),
        llm=llm,
        ask=(str(ns.ask) if ns.ask else None),
    )


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parse_args(argv)
    cfg = _make_config(ns)

    ensure_dir(cfg.outdir)
    plots_dir = os.path.join(cfg.outdir, "plots")
    ensure_dir(plots_dir)

    _, meta = open_video(cfg.video_path)
    seconds_per_sample = (cfg.frame_interval / meta.fps) if meta.fps > 0 else 0.0
    window_size = max(1, int(round(cfg.smooth_window_seconds / seconds_per_sample))) if seconds_per_sample > 0 else 1

    label_space = make_label_space(include_no_dog=cfg.include_no_dog)
    group_order = list(label_space.group_names)

    clf = CLIPZeroShotClassifier(
        cfg.clip_model_name,
        label_space,
        device=cfg.device,
    )

    frame_indices: List[int] = []
    timestamps: List[float] = []
    raw_labels: List[str] = []
    raw_confs: List[float] = []
    raw_probs: List[Dict[str, float]] = []

    gen = iter_sampled_frames_rgb(cfg.video_path, cfg.frame_interval)
    for frame_idx, ts, img in tqdm(gen, desc="Extract+classify", unit="frame"):
        pred = clf.predict_image(img, confidence_threshold=cfg.confidence_threshold)
        frame_indices.append(frame_idx)
        timestamps.append(float(ts))
        raw_labels.append(pred.raw_label)
        raw_confs.append(float(pred.raw_confidence))
        raw_probs.append(dict(pred.probs_by_group))

    smoothed = smooth(
        method=cfg.smooth_method,
        raw_labels=raw_labels,
        raw_probs_by_group=raw_probs,
        group_order=group_order,
        window_size=window_size,
    )

    smoothed_labels: List[str] = []
    smoothed_confs: List[float] = []
    for s in smoothed:
        smoothed_labels.append(s.label)
        smoothed_confs.append(float(s.confidence))

    per_frame_rows: List[Dict[str, Any]] = []
    for i in range(len(frame_indices)):
        per_frame_rows.append(
            {
                "frame": frame_indices[i],
                "timestamp": timestamps[i],
                "raw_behavior": raw_labels[i],
                "raw_confidence": raw_confs[i],
                "smoothed_behavior": smoothed_labels[i],
                "smoothed_confidence": smoothed_confs[i],
            }
        )

    per_frame_path = os.path.join(cfg.outdir, "per_frame.csv")
    write_per_frame_csv(per_frame_path, per_frame_rows)

    # Stats + anomaly (use smoothed labels)
    label_order = list(
        dict.fromkeys(
            group_order
            + (
                ["No Dog Detected"]
                if (cfg.include_no_dog and "No Dog Detected" not in group_order)
                else []
            )
        )
    )
    stats = compute_video_stats(
        smoothed_labels,
        fps=meta.fps,
        frame_interval=cfg.frame_interval,
        label_order=label_order,
    )
    anomaly = evaluate_anomaly_rules(stats.time_seconds_by_label, cfg.anomaly_rules)

    summary: Dict[str, Any] = {
        "config": {
            "video_path": cfg.video_path,
            "frame_interval": cfg.frame_interval,
            "confidence_threshold": cfg.confidence_threshold,
            "smooth_method": cfg.smooth_method,
            "smooth_window_seconds": cfg.smooth_window_seconds,
            "include_no_dog": cfg.include_no_dog,
            "clip_model_name": cfg.clip_model_name,
            "device": cfg.device,
        },
        "video_meta": asdict(meta),
        "stats": {
            "seconds_per_sample": stats.seconds_per_sample,
            "time_seconds_by_label": stats.time_seconds_by_label,
            "ratio_by_label": stats.ratio_by_label,
            "transitions_total": stats.transitions_total,
            "transition_labels": stats.transition_labels,
            "transition_matrix": stats.transition_matrix,
        },
        "anomaly": {
            "flags": anomaly.flags,
            "messages": {k: v for k, v in anomaly.messages.items() if anomaly.flags.get(k)},
            "metrics": anomaly.metrics,
        },
    }

    # Plots
    plot_behavior_distribution(
        stats.ratio_by_label,
        outpath=os.path.join(plots_dir, "behavior_distribution.png"),
        title="Behavior distribution (smoothed)",
    )

    # Optional LLM report
    if cfg.llm.enabled:
        try:
            from .report_llm import generate_report

            report = generate_report(
                summary=summary,
                model=cfg.llm.model,
                provider=cfg.llm.provider,
                system_prompt=cfg.llm.system_prompt,
                temperature=cfg.llm.temperature,
                max_tokens=cfg.llm.max_tokens,
                user_question=cfg.ask,
            )
            summary["llm_report"] = {
                "model": cfg.llm.model,
                "question": cfg.ask,
                "text": report,
            }
            with open(os.path.join(cfg.outdir, "llm_report.txt"), "w", encoding="utf-8") as f:
                f.write(report + "\n")
        except Exception as e:  # noqa: BLE001
            summary["llm_report_error"] = str(e)

    summary_path = os.path.join(cfg.outdir, "summary.json")
    write_json(summary_path, summary)

    return 0

