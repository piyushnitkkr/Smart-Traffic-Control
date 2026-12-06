"""YOLOv5 fine-tuning script for Indian Driving Dataset (IDD/IDK20K)."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent
YOLO_DIR = ROOT_DIR / "yolov5"


def train_model(
    data: str = "idd_dataset/data.yaml",
    weights: str = "yolov5s.pt",
    img_size: int = 640,
    batch_size: int = 16,
    epochs: int = 50,
    device: str = "cpu",
    name: str = "yolov5_idd_finetune",
) -> None:
    """Run YOLOv5 training inside the yolov5 directory with resolved paths."""
    data_path = (ROOT_DIR / data).resolve() if not Path(data).is_absolute() else Path(data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    weights_candidate = (ROOT_DIR / weights).resolve()
    weights_arg = str(weights_candidate) if weights_candidate.exists() else weights

    command = [
        sys.executable,
        "train.py",
        "--img", str(img_size),
        "--batch", str(batch_size),
        "--epochs", str(epochs),
        "--data", str(data_path),
        "--weights", weights_arg,
        "--device", device,
        "--name", name,
    ]
    subprocess.run(command, cwd=str(YOLO_DIR), check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv5 on IDD/IDK20K")
    parser.add_argument("--data", default="idd_dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--weights", default="yolov5s.pt", help="Initial weights (.pt)")
    parser.add_argument("--img", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--device", default="cpu", help="Training device ('cpu' or '0')")
    parser.add_argument("--name", default="yolov5_idd_finetune", help="Experiment run name")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data=args.data,
        weights=args.weights,
        img_size=args.img,
        batch_size=args.batch,
        epochs=args.epochs,
        device=args.device,
        name=args.name,
    )
