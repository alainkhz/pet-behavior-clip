from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel

# SigLIP uses sigmoid contrastive loss during training (not softmax), so it has no logit_scale.
# Zero-shot inference still works via cosine similarity followed by softmax over candidate classes.
# When calling vision_model / text_model directly, only pass the keys each sub-model accepts.

from .labels import LabelSpace


@dataclass(frozen=True)
class FramePrediction:
    raw_label: str
    raw_confidence: float
    probs_by_group: Dict[str, float]
    is_uncertain: bool


def _auto_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _extract_text_features(model: AutoModel, text_inputs: dict) -> torch.Tensor:
    """Extract and L2-normalise text feature vectors from a SigLIP / CLIP model."""
    if hasattr(model, "get_text_features"):
        feats = model.get_text_features(**text_inputs)
    else:
        sub_inputs = {k: v for k, v in text_inputs.items()
                      if k in ("input_ids", "attention_mask")}
        out = model.text_model(**sub_inputs)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            feats = out.pooler_output
        else:
            feats = out.last_hidden_state.mean(dim=1)
    return feats / feats.norm(dim=-1, keepdim=True)


def _extract_image_features(model: AutoModel, pixel_values: torch.Tensor) -> torch.Tensor:
    """Extract and L2-normalise image feature vectors from a SigLIP / CLIP model."""
    if hasattr(model, "get_image_features"):
        feats = model.get_image_features(pixel_values=pixel_values)
    else:
        out = model.vision_model(pixel_values=pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            feats = out.pooler_output
        else:
            feats = out.last_hidden_state.mean(dim=1)
    return feats / feats.norm(dim=-1, keepdim=True)


class CLIPZeroShotClassifier:
    def __init__(
        self,
        label_space: LabelSpace,
        model_name: str = "google/siglip-base-patch16-224",
        *,
        device: Optional[str] = None,
    ) -> None:
        self.device = _auto_device(device)
        self.label_space = label_space

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        with torch.no_grad():
            text_inputs = self.processor(
                text=self.label_space.flat_prompts,
                images=None,
                return_tensors="pt",
                padding=True,
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            self.text_features = _extract_text_features(self.model, text_inputs)

    def _image_inputs(self, images) -> torch.Tensor:
        enc = self.processor(images=images, return_tensors="pt")
        return enc["pixel_values"].to(self.device)

    def _logits_to_group_probs(self, probs_text: np.ndarray) -> Dict[str, float]:
        probs_by_group: Dict[str, float] = {}
        for g, idxs in self.label_space.group_to_indices.items():
            probs_by_group[g] = float(probs_text[idxs].sum())
        denom = sum(probs_by_group.values())
        if denom > 0:
            probs_by_group = {k: v / denom for k, v in probs_by_group.items()}
        return probs_by_group

    @torch.no_grad()
    def predict_image(
        self,
        image_rgb: Image.Image,
        *,
        confidence_threshold: float,
    ) -> FramePrediction:
        pixel_values = self._image_inputs(image_rgb)
        image_features = _extract_image_features(self.model, pixel_values)  # [1, D]

        logits = (image_features @ self.text_features.T).squeeze(0)  # [N]
        probs_text = torch.softmax(logits, dim=-1).float().cpu().numpy()

        probs_by_group = self._logits_to_group_probs(probs_text)
        raw_label = max(probs_by_group, key=probs_by_group.__getitem__)
        raw_conf = float(probs_by_group[raw_label])
        is_uncertain = (raw_label != "No Dog Detected") and (raw_conf < confidence_threshold)

        return FramePrediction(
            raw_label="uncertain" if is_uncertain else raw_label,
            raw_confidence=raw_conf,
            probs_by_group=probs_by_group,
            is_uncertain=is_uncertain,
        )

    def predict_batch(
        self,
        images_rgb: Sequence[Image.Image],
        *,
        confidence_threshold: float,
        batch_size: int = 16,
    ) -> List[FramePrediction]:
        out: List[FramePrediction] = []
        if not images_rgb:
            return out

        for i in range(0, len(images_rgb), batch_size):
            chunk = list(images_rgb[i: i + batch_size])
            with torch.no_grad():
                pixel_values = self._image_inputs(chunk)
                image_features = _extract_image_features(self.model, pixel_values)  # [B, D]
                logits = image_features @ self.text_features.T                       # [B, N]
                probs_batch = torch.softmax(logits, dim=-1).float().cpu().numpy()

            for row in probs_batch:
                probs_by_group = self._logits_to_group_probs(row)
                raw_label = max(probs_by_group, key=probs_by_group.__getitem__)
                raw_conf = float(probs_by_group[raw_label])
                is_uncertain = (raw_label != "No Dog Detected") and (raw_conf < confidence_threshold)
                out.append(FramePrediction(
                    raw_label="uncertain" if is_uncertain else raw_label,
                    raw_confidence=raw_conf,
                    probs_by_group=probs_by_group,
                    is_uncertain=is_uncertain,
                ))

        return out


def probs_vector(
    pred: FramePrediction,
    group_order: Sequence[str],
) -> np.ndarray:
    return np.array([float(pred.probs_by_group.get(g, 0.0)) for g in group_order], dtype=np.float32)


def main(argv: Optional[List[str]] = None) -> int:
    """
    Main entry point for the CLI pipeline.

    Args:
        argv: Command-line arguments as a list of strings. If None, defaults to sys.argv.

    Returns:
        Exit code (0 for success, non-zero for failure).
    """
    import argparse

    parser = argparse.ArgumentParser(description="Pet Behavior Analysis CLI")
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument("--outdir", required=True, help="Directory to save output files.")
    parser.add_argument("--frame-interval", type=int, default=5, help="Frame sampling interval.")
    parser.add_argument("--confidence-threshold", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--smooth-method", choices=["softmax", "majority", "none"], default="softmax", help="Smoothing method.")
    parser.add_argument("--smooth-window-seconds", type=float, default=5.0, help="Smoothing window size in seconds.")
    parser.add_argument("--include-no-dog", action="store_true", help="Include 'No Dog Detected' label.")
    parser.add_argument("--llm", action="store_true", help="Enable LLM-based reporting.")
    parser.add_argument("--llm-provider", choices=["openai", "gemini", "openrouter"], help="LLM provider.")
    parser.add_argument("--llm-model", help="LLM model name.")
    parser.add_argument("--llm-temperature", type=float, default=0.4, help="LLM creativity level.")
    parser.add_argument("--llm-max-tokens", type=int, default=700, help="Maximum tokens for LLM response.")
    parser.add_argument("--llm-system-prompt", help="Custom system prompt for LLM.")
    parser.add_argument("--ask", help="User question for LLM.")

    args = parser.parse_args(argv)

    # Placeholder for actual pipeline logic
    print("Running pipeline with the following arguments:")
    print(args)

    # TODO: Implement the actual pipeline logic here

    return 0