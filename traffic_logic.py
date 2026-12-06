"""Signal timing and lane priority scheduling logic."""

DEFAULT_BASE_TIME = 10
DEFAULT_MAX_DURATION = 80
DEFAULT_YELLOW_TIME = 3

VEHICLE_WEIGHTS = {
    "small": 1.0,
    "car": 2.0,
    "big": 4.0,
}


def calculate_duration(
    cars: int,
    bigs: int,
    smalls: int = 0,
    base_time: int = DEFAULT_BASE_TIME,
    max_duration: int = DEFAULT_MAX_DURATION,
) -> int:
    """Calculate green signal duration (in seconds) from vehicle counts."""
    weighted_time = (
        cars * VEHICLE_WEIGHTS["car"]
        + bigs * VEHICLE_WEIGHTS["big"]
        + smalls * VEHICLE_WEIGHTS["small"]
    )
    duration = round(base_time + weighted_time)
    return max(base_time, min(duration, max_duration))


def compute_priority_score(record: dict) -> float:
    """Score a lane by weighted traffic density and emergency presence."""
    emergency_boost = 1000.0 if record.get("Emergency", 0) > 0 else 0.0
    return (
        emergency_boost
        + record.get("Cars", 0) * VEHICLE_WEIGHTS["car"]
        + record.get("Bigs", 0) * VEHICLE_WEIGHTS["big"]
        + record.get("Smalls", 0) * VEHICLE_WEIGHTS["small"]
    )


def schedule_lanes(lane_records: list[dict], prioritize: bool = True) -> list[dict]:
    """Order lanes for signal execution, optionally serving highest-priority first."""
    if not prioritize:
        return list(lane_records)
    return sorted(lane_records, key=compute_priority_score, reverse=True)
