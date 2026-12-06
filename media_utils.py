"""Media loading and preprocessing utilities for images and videos."""

from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _preprocess_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a BGR frame and convert it to RGB."""
    resized = cv2.resize(frame, size)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def load_image(path: str | Path, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """Load an image file as a resized RGB numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Image not found or unreadable: {path}")
    return _preprocess_frame(img, size)


def extract_video_frame(
    path: str | Path,
    frame_index: int = 0,
    size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Extract a single frame from a video file as a resized RGB numpy array."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Video not found or unreadable: {path}")
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError(f"Could not read frame {frame_index} from video: {path}")
        return _preprocess_frame(frame, size)
    finally:
        cap.release()


def load_media(
    path: str | Path,
    frame_index: int = 0,
    size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Load either an image or a video frame uniformly."""
    suffix = Path(path).suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return extract_video_frame(path, frame_index=frame_index, size=size)
    if suffix in IMAGE_EXTENSIONS:
        return load_image(path, size=size)
    raise ValueError(f"Unsupported media format '{suffix}' for: {path}")
