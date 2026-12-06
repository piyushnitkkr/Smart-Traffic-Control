"""CLI entry point for multi-lane vehicle detection and signal timing export."""

import argparse
from pathlib import Path
import cv2
import pandas as pd

from detect import count_vehicles, load_model
from traffic_logic import calculate_duration, schedule_lanes
from media_utils import load_media

DEFAULT_SOURCES = [
    "data/images/lane1.jpg",
    "data/images/lane2.jpg",
    "data/images/lane3.jpg",
    "data/images/lane4.jpg",
]
DEFAULT_WEIGHTS = "yolov5/runs/train/yolov5x_idd_finetune/weights/best.pt"


def run_pipeline(
    sources: list[str] = DEFAULT_SOURCES,
    weights_path: str | None = DEFAULT_WEIGHTS,
    model_name: str = "yolov5x",
    conf: float = 0.4,
    device: str = "cpu",
    output_csv: str = "signal_output.csv",
    save_annotated_dir: str | None = None,
    prioritize: bool = True,
) -> pd.DataFrame:
    """Process lane media feeds, compute green durations, and export CSV."""
    model = load_model(weights_path=weights_path, model_name=model_name, conf=conf, device=device)

    out_dir = Path(save_annotated_dir) if save_annotated_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    lane_records = []
    for i, src in enumerate(sources, start=1):
        try:
            frame = load_media(src)
        except ValueError as exc:
            print(f"[Lane {i}] Skipping: {exc}")
            continue

        counts, results = count_vehicles(model, frame, conf_threshold=conf)
        duration = calculate_duration(
            cars=counts["cars"],
            bigs=counts["bigs"],
            smalls=counts["smalls"],
        )

        lane_records.append(
            {
                "Lane": i,
                "Cars": counts["cars"],
                "Bigs": counts["bigs"],
                "Smalls": counts["smalls"],
                "Emergency": counts["emergency"],
                "Duration": duration,
            }
        )

        if out_dir:
            annotated_rgb = results.render()[0]
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / f"lane{i}_annotated.jpg"), annotated_bgr)

    ordered = schedule_lanes(lane_records, prioritize=prioritize)
    df = pd.DataFrame(ordered)
    df.to_csv(output_csv, index=False)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smart Traffic Control Detection Pipeline")
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES, help="Lane image or video paths")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Custom YOLOv5 weights path")
    parser.add_argument("--model", default="yolov5x", help="Fallback YOLOv5 model name")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument("--device", default="cpu", help="Inference device ('cpu' or '0')")
    parser.add_argument("--output", default="signal_output.csv", help="Output CSV path")
    parser.add_argument("--save-annotated", default=None, help="Directory to save annotated lane images")
    parser.add_argument("--no-prioritize", action="store_true", help="Keep fixed 1..N lane order")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result_df = run_pipeline(
        sources=args.sources,
        weights_path=args.weights,
        model_name=args.model,
        conf=args.conf,
        device=args.device,
        output_csv=args.output,
        save_annotated_dir=args.save_annotated,
        prioritize=not args.no_prioritize,
    )
    print(result_df.to_string(index=False))
