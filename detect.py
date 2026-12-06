"""YOLOv5 model loading and vehicle counting."""

from pathlib import Path
import torch

LOCAL_YOLO_DIR = Path(__file__).resolve().parent / "yolov5"
DEFAULT_LOCAL_WEIGHTS = Path(__file__).resolve().parent / "yolov5x.pt"

# Unified mapping from COCO and IDD/IDK20K class names (lowercased) to signal categories
CLASS_CATEGORY_MAP = {
    "car": "cars",
    "bus": "bigs",
    "buses": "bigs",
    "truck": "bigs",
    "small_vehicles": "smalls",
    "motorcycle": "smalls",
    "bicycle": "smalls",
    "ambulance": "emergency",
    "fire_truck": "emergency",
    "emergency_vehicle": "emergency",
}


def load_model(
    weights_path: str | Path | None = None,
    model_name: str = "yolov5x",
    conf: float = 0.4,
    device: str = "cpu",
):
    """Load a YOLOv5 model from local weights or local repo, falling back cleanly."""
    repo_or_dir = str(LOCAL_YOLO_DIR) if (LOCAL_YOLO_DIR / "hubconf.py").exists() else "ultralytics/yolov5"
    source = "local" if repo_or_dir != "ultralytics/yolov5" else "github"

    resolved_weights = Path(weights_path) if weights_path else None
    if resolved_weights and resolved_weights.exists():
        model = torch.hub.load(repo_or_dir, "custom", path=str(resolved_weights), source=source)
    elif DEFAULT_LOCAL_WEIGHTS.exists() and model_name == "yolov5x":
        model = torch.hub.load(repo_or_dir, "custom", path=str(DEFAULT_LOCAL_WEIGHTS), source=source)
    else:
        model = torch.hub.load(repo_or_dir, model_name, pretrained=True, source=source)

    model.conf = conf
    model.to(device)
    return model


def count_vehicles(model, frame, conf_threshold: float | None = None) -> tuple[dict[str, int], object]:
    """Run inference on an RGB frame and return vehicle counts by category."""
    results = model(frame)
    detections = results.xyxy[0]

    counts = {"cars": 0, "bigs": 0, "smalls": 0, "emergency": 0}
    min_conf = conf_threshold if conf_threshold is not None else float(getattr(model, "conf", 0.0))

    for det in detections:
        if float(det[4]) < min_conf:
            continue
        class_name = str(model.names[int(det[5])]).strip().lower()
        category = CLASS_CATEGORY_MAP.get(class_name)
        if category:
            counts[category] += 1

    return counts, results
