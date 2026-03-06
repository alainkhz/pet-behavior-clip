from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


BEHAVIOR_GROUPS: Tuple[str, ...] = ("Active", "Resting", "Eating/Drinking")

SUBLABELS: Dict[str, Tuple[str, ...]] = {
    "Active": ("Walking", "Running", "Pacing"),
    "Resting": ("Sitting", "Lying", "Idle"),
    "Eating/Drinking": ("Eating", "Drinking"),
}


def build_prompts(*, include_no_dog: bool = False) -> Dict[str, List[str]]:
    """
    Returns a mapping: group_label -> list of text prompts.
    """
    prompts: Dict[str, List[str]] = {}

    prompts["Active"] = [
        "a photo of a dog walking",
        "a photo of a dog running",
        "a photo of a dog pacing",
        "a photo of a dog moving around",
    ]

    prompts["Resting"] = [
        "a photo of a dog sitting",
        "a photo of a dog lying down",
        "a photo of a dog resting",
        "a photo of a dog being idle",
        "a photo of a dog sleeping",
    ]

    prompts["Eating/Drinking"] = [
        "a photo of a dog eating",
        "a photo of a dog drinking",
        "a photo of a dog with its mouth in a bowl",
        "a photo of a dog drinking water from a bowl",
    ]

    if include_no_dog:
        prompts["No Dog Detected"] = [
            "a photo of an empty room with no dog",
            "a photo of a room without any animals",
            "a photo of the floor with no dog present",
        ]

    return prompts


@dataclass(frozen=True)
class LabelSpace:
    group_names: List[str]
    prompts_by_group: Dict[str, List[str]]
    flat_prompts: List[str]
    flat_to_group: List[str]
    group_to_indices: Dict[str, List[int]]

    def group_index(self, group: str) -> int:
        return self.group_names.index(group)


def make_label_space(*, include_no_dog: bool = False) -> LabelSpace:
    prompts_by_group = build_prompts(include_no_dog=include_no_dog)
    group_names = list(prompts_by_group.keys())

    flat_prompts: List[str] = []
    flat_to_group: List[str] = []
    group_to_indices: Dict[str, List[int]] = {g: [] for g in group_names}

    for g in group_names:
        for p in prompts_by_group[g]:
            idx = len(flat_prompts)
            flat_prompts.append(p)
            flat_to_group.append(g)
            group_to_indices[g].append(idx)

    return LabelSpace(
        group_names=group_names,
        prompts_by_group=prompts_by_group,
        flat_prompts=flat_prompts,
        flat_to_group=flat_to_group,
        group_to_indices=group_to_indices,
    )

