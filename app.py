"""Interactive Streamlit dashboard for Smart Traffic Control System."""

import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import count_vehicles, load_model
from traffic_logic import DEFAULT_YELLOW_TIME, calculate_duration, schedule_lanes
from media_utils import load_media

st.set_page_config(page_title="Smart Traffic Control", page_icon="🚦", layout="wide")
st.title("🚦 Smart Traffic Control System")


@st.cache_resource
def get_cached_model(model_name: str, conf: float):
    """Load and cache YOLOv5 model across Streamlit reruns."""
    return load_model(model_name=model_name, conf=conf, device="cpu")


def render_lane_cards(
    placeholders: list,
    progress_bars: list,
    schedule_df: pd.DataFrame,
    active_idx: int | None,
    phase: str,
    remaining_s: int,
    total_s: int,
) -> None:
    """Update all lane status cards and progress bars uniformly."""
    for idx, row in schedule_df.iterrows():
        lane_num = int(row["Lane"])
        cars = int(row.get("Cars", 0))
        bigs = int(row.get("Bigs", 0))
        smalls = int(row.get("Smalls", 0))

        if active_idx is not None and idx == active_idx:
            badge = "🟢 GREEN" if phase == "green" else "🟡 YELLOW"
            progress = max(0.0, min(1.0, (total_s - remaining_s + 1) / max(total_s, 1)))
            placeholders[idx].markdown(
                f"### Lane {lane_num}\n**{badge}** — ⏱ {remaining_s}s\n\n"
                f"Cars: `{cars}` | Big: `{bigs}` | Small: `{smalls}`"
            )
            progress_bars[idx].progress(progress)
        else:
            placeholders[idx].markdown(
                f"### Lane {lane_num}\n**🔴 RED** — ⏱ 0s\n\n"
                f"Cars: `{cars}` | Big: `{bigs}` | Small: `{smalls}`"
            )
            progress_bars[idx].progress(0.0)


# Sidebar controls
st.sidebar.header("📥 Traffic Data Source")
source_mode = st.sidebar.radio(
    "Input Mode",
    ["Use signal_output.csv", "Run Detection on Default Lanes", "Upload Lane Media"],
)

conf_thresh = st.sidebar.slider("Detection Confidence", 0.2, 0.8, 0.4, 0.05)
prioritize = st.sidebar.checkbox("⚡ Prioritize High-Density Lanes", value=True)

st.sidebar.header("🛠️ Simulation Settings")
simulation_speed = st.sidebar.slider("Speed Multiplier (1.0 = real time)", 0.5, 5.0, 1.0, 0.5)
yellow_time = st.sidebar.slider("Yellow Transition (s)", 0, 5, DEFAULT_YELLOW_TIME, 1)
loop_simulation = st.sidebar.checkbox("🔁 Loop Simulation", value=False)

if "running" not in st.session_state:
    st.session_state.running = False

df = None
annotated_images: list[tuple[int, object]] = []

if source_mode == "Use signal_output.csv":
    csv_path = Path("signal_output.csv")
    if not csv_path.exists():
        st.sidebar.error("❌ 'signal_output.csv' not found. Run `python main.py` or switch input mode.")
        st.stop()
    df = pd.read_csv(csv_path)
    st.sidebar.success("✅ Loaded signal_output.csv")

elif source_mode == "Run Detection on Default Lanes":
    if st.sidebar.button("🔍 Detect Default Lanes"):
        with st.spinner("Running YOLOv5 detection on data/images/lane1..4.jpg..."):
            model = get_cached_model("yolov5x", conf_thresh)
            records = []
            for i in range(1, 5):
                img_path = Path(f"data/images/lane{i}.jpg")
                if not img_path.exists():
                    continue
                frame = load_media(img_path)
                counts, results = count_vehicles(model, frame, conf_threshold=conf_thresh)
                duration = calculate_duration(counts["cars"], counts["bigs"], counts["smalls"])
                records.append(
                    {
                        "Lane": i,
                        "Cars": counts["cars"],
                        "Bigs": counts["bigs"],
                        "Smalls": counts["smalls"],
                        "Emergency": counts["emergency"],
                        "Duration": duration,
                    }
                )
                annotated_images.append((i, results.render()[0]))
            df = pd.DataFrame(records)
            df.to_csv("signal_output.csv", index=False)
            st.session_state["annotated_images"] = annotated_images
    elif Path("signal_output.csv").exists():
        df = pd.read_csv("signal_output.csv")
        annotated_images = st.session_state.get("annotated_images", [])

elif source_mode == "Upload Lane Media":
    uploads = st.sidebar.file_uploader(
        "Upload 1–4 lane images or videos",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
        accept_multiple_files=True,
    )
    if uploads and st.sidebar.button("🔍 Detect Uploaded Media"):
        with st.spinner("Running YOLOv5 detection on uploaded media..."):
            model = get_cached_model("yolov5x", conf_thresh)
            records = []
            for i, uploaded in enumerate(uploads[:4], start=1):
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = Path(tmp.name)
                try:
                    frame = load_media(tmp_path)
                    counts, results = count_vehicles(model, frame, conf_threshold=conf_thresh)
                    duration = calculate_duration(counts["cars"], counts["bigs"], counts["smalls"])
                    records.append(
                        {
                            "Lane": i,
                            "Cars": counts["cars"],
                            "Bigs": counts["bigs"],
                            "Smalls": counts["smalls"],
                            "Emergency": counts["emergency"],
                            "Duration": duration,
                        }
                    )
                    annotated_images.append((i, results.render()[0]))
                finally:
                    tmp_path.unlink(missing_ok=True)
            df = pd.DataFrame(records)
            df.to_csv("signal_output.csv", index=False)
            st.session_state["annotated_images"] = annotated_images
    elif Path("signal_output.csv").exists():
        df = pd.read_csv("signal_output.csv")
        annotated_images = st.session_state.get("annotated_images", [])

if df is None or df.empty:
    st.info("Select an input source or run detection to view traffic signal timings.")
    st.stop()

# Ensure optional columns exist for backward compatibility with older CSVs
for col in ("Smalls", "Emergency"):
    if col not in df.columns:
        df[col] = 0

ordered_records = schedule_lanes(df.to_dict("records"), prioritize=prioritize)
schedule_df = pd.DataFrame(ordered_records).reset_index(drop=True)

# Summary Metrics
col_m1, col_m2, col_m3 = st.columns(3)
total_vehicles = int(schedule_df["Cars"].sum() + schedule_df["Bigs"].sum() + schedule_df["Smalls"].sum())
total_cycle = int(schedule_df["Duration"].sum() + yellow_time * len(schedule_df))
col_m1.metric("Total Detected Vehicles", total_vehicles)
col_m2.metric("Total Cycle Time", f"{total_cycle}s")
col_m3.metric("Active Lanes", len(schedule_df))

with st.expander("📊 Lane Timing Table", expanded=False):
    st.dataframe(schedule_df, use_container_width=True)

if annotated_images:
    with st.expander("🖼️ Annotated Detection Previews", expanded=False):
        img_cols = st.columns(len(annotated_images))
        for col, (lane_id, img_rgb) in zip(img_cols, annotated_images):
            col.image(img_rgb, caption=f"Lane {lane_id}", use_container_width=True)

# Simulation Controls
st.header("🔄 Signal Simulation")
ctrl_col1, ctrl_col2 = st.columns([1, 1])
if ctrl_col1.button("▶️ Start Simulation", use_container_width=True):
    st.session_state.running = True
if ctrl_col2.button("⏹️ Stop Simulation", use_container_width=True):
    st.session_state.running = False

lane_cols = st.columns(len(schedule_df))
lane_status = [c.empty() for c in lane_cols]
lane_progress = [c.empty() for c in lane_cols]

# Render initial idle state
render_lane_cards(lane_status, lane_progress, schedule_df, None, "red", 0, 1)

if st.session_state.running:
    while st.session_state.running:
        for idx, row in schedule_df.iterrows():
            green_duration = max(1, int(row["Duration"]))
            for t in range(green_duration):
                if not st.session_state.running:
                    break
                render_lane_cards(
                    lane_status,
                    lane_progress,
                    schedule_df,
                    idx,
                    "green",
                    green_duration - t,
                    green_duration,
                )
                time.sleep(1.0 / simulation_speed)

            for y in range(yellow_time):
                if not st.session_state.running:
                    break
                render_lane_cards(
                    lane_status,
                    lane_progress,
                    schedule_df,
                    idx,
                    "yellow",
                    yellow_time - y,
                    yellow_time,
                )
                time.sleep(1.0 / simulation_speed)

        if not loop_simulation:
            st.session_state.running = False
            st.success("✅ Simulation Complete")
            break
