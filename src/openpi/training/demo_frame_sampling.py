"""Episode-relative image indices and protocol metadata for demonstrations."""

import hashlib

import numpy as np

DEFAULT_DEMO_FRAME_COUNT = 8


def demo_frame_count(config: dict) -> int:
    count = config.get("demo_frame_count", DEFAULT_DEMO_FRAME_COUNT)
    if type(count) is not int or count not in (8, 16):
        raise ValueError("demo_frame_count must be 8 or 16")
    return count


def demo_source(config: dict) -> str:
    source = config.get("demo_source", "libero")
    if source not in ("libero", "robomemarena"):
        raise ValueError("demo_source must be libero or robomemarena")
    if source == "robomemarena" and not config.get("robomemarena_root"):
        raise ValueError("Set robomemarena_root to the local RoboMemArena dataset root")
    return source


def uniform_frame_indices(length: int, count: int, *, first_half: bool = False) -> np.ndarray:
    candidate_count = length // 2 if first_half else length
    if count < 1 or candidate_count < count:
        window = "first half" if first_half else "full episode"
        raise ValueError(f"{window} has {candidate_count} frames out of {length}; cannot select {count} unique frames")
    return np.linspace(0, candidate_count - 1, num=count, dtype=int)


def validate_locked_frames(spec: dict, count: int, view_names) -> None:
    indices = spec["frame_indices"]
    if (
        len(indices) != count
        or any(type(index) is not int for index in indices)
        or indices != sorted(set(indices))
        or indices[0] < 0
        or indices[-1] >= spec["total_frames"]
        or set(spec["views"]) != set(view_names)
        or any(view["frame_indices"] != indices for view in spec["views"].values())
    ):
        raise ValueError(f"Invalid locked image indices or views for episode {spec['episode_id']}")


def sampled_view_metadata(images: dict[str, np.ndarray], indices: list[int]) -> dict:
    views = {}
    for view, pixels in images.items():
        if pixels.dtype != np.uint8 or pixels.ndim != 4 or len(pixels) != len(indices) or pixels.shape[-1] != 3:
            raise ValueError(f"Expected {len(indices)} RGB uint8 frames for {view}, got {pixels.shape} {pixels.dtype}")
        views[view] = {
            "frame_indices": indices,
            "shape": list(pixels.shape),
            "sha256_rgb_uint8": hashlib.sha256(pixels.tobytes()).hexdigest(),
        }
    return views
