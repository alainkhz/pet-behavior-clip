from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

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
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return "mps"
    return "cpu"


class CLIPZeroShotClassifier:
    def __init__(
        self,
        model_name: str,
        label_space: LabelSpace,
        *,
        device: Optional[str] = None,
    ) -> None:
        self.device = _auto_device(device)
        self.label_space = label_space

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        with torch.no_grad():
            text_inputs = self.processor(
                text=self.label_space.flat_prompts,
                images=None,
                return_tensors="pt",
                padding=True,
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            text_out = self.model.get_text_features(**text_inputs)

            if isinstance(text_out, torch.Tensor):
                text_feats = text_out
            elif hasattr(text_out, "text_embeds"):
                text_feats = text_out.text_embeds
            elif hasattr(text_out, "pooler_output") and text_out.pooler_output is not None:
                text_feats = text_out.pooler_output
            elif hasattr(text_out, "last_hidden_state"):
                # mean pool over sequence dimension
                text_feats = text_out.last_hidden_state.mean(dim=1)
            else:
                raise TypeError(f"Unsupported text output type from CLIPModel: {type(text_out)}")

            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            self.text_features = text_feats

    @torch.no_grad()
    def predict_image(
        self,
        image_rgb: Image.Image,
        *,
        confidence_threshold: float,
    ) -> FramePrediction:
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        img_out = self.model.get_image_features(**inputs)

        if isinstance(img_out, torch.Tensor):
            image_features = img_out
        elif hasattr(img_out, "image_embeds"):
            image_features = img_out.image_embeds
        elif hasattr(img_out, "pooler_output") and img_out.pooler_output is not None:
            image_features = img_out.pooler_output
        elif hasattr(img_out, "last_hidden_state"):
            image_features = img_out.last_hidden_state.mean(dim=1)
        else:
            raise TypeError(f"Unsupported image output type from CLIPModel: {type(img_out)}")

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # cosine similarity scaled
        logit_scale = self.model.logit_scale.exp()
        logits = (logit_scale * image_features @ self.text_features.T).squeeze(0)
        probs_text = torch.softmax(logits, dim=-1).detach().float().cpu().numpy()

        probs_by_group: Dict[str, float] = {}
        for g, idxs in self.label_space.group_to_indices.items():
            probs_by_group[g] = float(probs_text[idxs].sum())

        # normalize again in case of numeric drift (should already sum to 1)
        denom = sum(probs_by_group.values())
        if denom > 0:
            for k in list(probs_by_group.keys()):
                probs_by_group[k] = float(probs_by_group[k] / denom)

        raw_label = max(probs_by_group.items(), key=lambda kv: kv[1])[0]
        raw_conf = float(probs_by_group[raw_label])
        is_uncertain = (raw_label != "No Dog Detected") and (raw_conf < confidence_threshold)

        return FramePrediction(
            raw_label=("uncertain" if is_uncertain else raw_label),
            raw_confidence=(raw_conf if not is_uncertain else raw_conf),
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
            chunk = images_rgb[i : i + batch_size]
            inputs = self.processor(images=list(chunk), return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                img_out = self.model.get_image_features(**inputs)

                if isinstance(img_out, torch.Tensor):
                    image_features = img_out
                elif hasattr(img_out, "image_embeds"):
                    image_features = img_out.image_embeds
                elif hasattr(img_out, "pooler_output") and img_out.pooler_output is not None:
                    image_features = img_out.pooler_output
                elif hasattr(img_out, "last_hidden_state"):
                    image_features = img_out.last_hidden_state.mean(dim=1)
                else:
                    raise TypeError(f"Unsupported image output type from CLIPModel: {type(img_out)}")

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logit_scale = self.model.logit_scale.exp()
                logits = logit_scale * (image_features @ self.text_features.T)
                probs_text = torch.softmax(logits, dim=-1).detach().float().cpu().numpy()

            for row in probs_text:
                probs_by_group: Dict[str, float] = {}
                for g, idxs in self.label_space.group_to_indices.items():
                    probs_by_group[g] = float(row[idxs].sum())
                denom = sum(probs_by_group.values())
                if denom > 0:
                    for k in list(probs_by_group.keys()):
                        probs_by_group[k] = float(probs_by_group[k] / denom)

                raw_label = max(probs_by_group.items(), key=lambda kv: kv[1])[0]
                raw_conf = float(probs_by_group[raw_label])
                is_uncertain = (raw_label != "No Dog Detected") and (raw_conf < confidence_threshold)

                out.append(
                    FramePrediction(
                        raw_label=("uncertain" if is_uncertain else raw_label),
                        raw_confidence=raw_conf,
                        probs_by_group=probs_by_group,
                        is_uncertain=is_uncertain,
                    )
                )

        return out


def probs_vector(
    pred: FramePrediction,
    group_order: Sequence[str],
) -> np.ndarray:
    return np.array([float(pred.probs_by_group.get(g, 0.0)) for g in group_order], dtype=np.float32)

