"""Episode-relative image indices for ContextFlow demonstrations."""

import numpy as np


def uniform_frame_indices(length: int, count: int, *, first_half: bool = False) -> np.ndarray:
    candidate_count = length // 2 if first_half else length
    if count < 1 or candidate_count < count:
        window = "first half" if first_half else "full episode"
        raise ValueError(f"{window} has {candidate_count} frames out of {length}; cannot select {count} unique frames")
    return np.linspace(0, candidate_count - 1, num=count, dtype=int)


def ktv_candidate_indices(length: int, count: int, max_candidates: int | None) -> np.ndarray:
    if count < 1 or length < count or (max_candidates is not None and max_candidates < count):
        raise ValueError(f"KTV needs at least {count} candidate frames")
    if max_candidates is None or length <= max_candidates:
        return np.arange(length)
    return uniform_frame_indices(length, max_candidates)


def ktv_kmeans_indices(features: np.ndarray, candidates: np.ndarray, count: int) -> tuple[list[int], list[int]]:
    """Adapt KTV's K-means to choose a real member of each occupied cluster."""
    from sklearn.cluster import KMeans  # noqa: PLC0415
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    if features.ndim != 2 or len(features) != len(candidates) or not 1 <= count <= len(candidates):
        raise ValueError("KTV requires one global feature per candidate and at least as many candidates as frames")
    if candidates.ndim != 1 or candidates[0] < 0 or np.any(np.diff(candidates) <= 0):
        raise ValueError("KTV candidate indices must be nonnegative and strictly increasing")
    if not np.isfinite(features).all():
        raise ValueError("KTV received non-finite DINOv2 features")

    # KTV cluster_keyframe_and_order.py uses these fit settings. Candidate indices are ascending,
    # so argmin resolves distance ties to the earliest original frame within the cluster.
    with threadpool_limits(limits=1):
        fitted = KMeans(n_clusters=count, random_state=0, init="k-means++", n_init=10).fit(features)
    selected = []
    for label in np.unique(fitted.labels_):
        members = np.flatnonzero(fitted.labels_ == label)
        distances = np.linalg.norm(features[members] - fitted.cluster_centers_[label], axis=1)
        selected.append(int(candidates[members[distances.argmin()]]))

    supplemented = []
    while len(selected) < count:
        remaining = np.setdiff1d(candidates, selected)
        nearest = np.abs(remaining[:, None] - np.asarray(selected)).min(axis=1)
        frame = int(remaining[nearest.argmax()])
        selected.append(frame)
        supplemented.append(frame)
    return sorted(selected), supplemented
