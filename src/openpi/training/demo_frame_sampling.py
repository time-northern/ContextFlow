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


def ktv_candidate_indices(length: int, count: int, max_candidates: int | None) -> np.ndarray:
    if count < 2 or length < count or (max_candidates is not None and max_candidates < count):
        raise ValueError(f"KTV needs a budget of at least two frames and at least {count} candidates")
    if max_candidates is None or length <= max_candidates:
        return np.arange(length)
    return uniform_frame_indices(length, max_candidates)


def ktv_kmeans_indices(features: np.ndarray, candidates: np.ndarray, count: int) -> tuple[list[int], list[int]]:
    """Keep the trajectory endpoints and cluster the interior candidates for the remaining slots."""
    if candidates.ndim != 1 or len(candidates) < 2 or candidates[0] != 0 or np.any(np.diff(candidates) <= 0):
        raise ValueError("KTV candidate indices must start at zero and be strictly increasing")
    interior = candidates[1:-1]
    if features.ndim != 2 or len(features) != len(interior) or not 2 <= count <= len(candidates):
        raise ValueError("KTV requires one feature per interior candidate and enough candidates for the frame budget")
    if not np.isfinite(features).all():
        raise ValueError("KTV received non-finite DINOv2 features")

    selected = [int(candidates[0]), int(candidates[-1])]
    if count == 2:
        return selected, []

    from sklearn.cluster import KMeans  # noqa: PLC0415
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    # KTV cluster_keyframe_and_order.py uses these fit settings. Interior indices are
    # ascending, so argmin resolves distance ties to the earliest frame in a cluster.
    with threadpool_limits(limits=1):
        fitted = KMeans(n_clusters=count - 2, random_state=0, init="k-means++", n_init=10).fit(features)
    for label in np.unique(fitted.labels_):
        members = np.flatnonzero(fitted.labels_ == label)
        distances = np.linalg.norm(features[members] - fitted.cluster_centers_[label], axis=1)
        selected.append(int(interior[members[distances.argmin()]]))

    supplemented = []
    while len(selected) < count:
        remaining = np.setdiff1d(interior, selected)
        nearest = np.abs(remaining[:, None] - np.asarray(selected)).min(axis=1)
        frame = int(remaining[nearest.argmax()])
        selected.append(frame)
        supplemented.append(frame)
    return sorted(selected), supplemented
