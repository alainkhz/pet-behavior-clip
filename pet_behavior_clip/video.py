from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


def open_video(path: str) -> Tuple[cv2.VideoCapture, VideoMeta]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = (frame_count / fps) if frame_count > 0 else 0.0
    return cap, VideoMeta(
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_seconds=duration,
    )


def iter_sampled_frames_rgb(
    video_path: str,
    frame_interval: int,
    *,
    max_frames: Optional[int] = None,
) -> Generator[Tuple[int, float, Image.Image], None, VideoMeta]:
    """
    Yields (frame_index, timestamp_seconds, rgb_pil_image).
    Returns VideoMeta when generator ends.
    """
    if frame_interval <= 0:
        raise ValueError("frame_interval must be >= 1")

    cap, meta = open_video(video_path)
    try:
        frame_idx = 0
        yielded = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_interval == 0:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb.astype(np.uint8))
                ts = frame_idx / meta.fps
                yield frame_idx, ts, pil
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    return meta

