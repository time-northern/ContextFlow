"""Read local RoboMemArena full trajectories for ContextFlow policy prompts."""

from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from openpi.training.demo_frame_sampling import sampled_view_metadata
from openpi.training.demo_frame_sampling import uniform_frame_indices
from openpi.training.demo_frame_sampling import validate_locked_frames

logger = logging.getLogger(__name__)

CAMERA_KEYS = {"image": "agentview_rgb", "wrist_image": "eye_in_hand_rgb"}


def trajectory_path(root: Path, task_id: int, seed: int) -> Path:
    if type(task_id) is not int or not 1 <= task_id <= 26:
        raise ValueError("RoboMemArena task_id must be an integer from 1 to 26")
    if type(seed) is not int or not 0 <= seed <= np.iinfo(np.int32).max:
        raise ValueError("RoboMemArena seed must be a nonnegative 32-bit integer")
    pattern = f"{task_id}_*_dataset/full_trajectory/*_full_seed{seed}_task{task_id}.hdf5"
    matches = sorted(path for prefix in ("", "*/") for path in root.glob(prefix + pattern) if path.is_file())
    if not matches:
        raise FileNotFoundError(f"No full_trajectory for RoboMemArena task {task_id}, seed {seed} under {root}")
    if len(matches) != 1:
        raise ValueError(f"Multiple full_trajectory files for task {task_id}, seed {seed}: {matches}")
    return matches[0]


class RoboMemArenaTrajectory:
    def __init__(self, demo):
        self.actions = demo["actions"]
        self.length = len(self.actions) if self.actions.ndim == 2 else 0
        if self.length == 0:
            raise ValueError("Expected nonempty RoboMemArena actions with shape (T, 7)")
        obs = demo["obs"]
        self.ee_states = obs["ee_states"]
        self.gripper_states = obs["gripper_states"]
        for key, data, dim in (
            ("actions", self.actions, 7),
            ("obs/ee_states", self.ee_states, 6),
            ("obs/gripper_states", self.gripper_states, 2),
            ("obs/joint_states", obs["joint_states"], 7),
        ):
            if data.shape != (self.length, dim) or data.dtype.kind not in "fiu":
                raise ValueError(f"{key} must have numeric shape ({self.length}, {dim}), got {data.shape} {data.dtype}")

        self.views = {name: obs[key] for name, key in CAMERA_KEYS.items()}
        for view, data in self.views.items():
            if (
                data.ndim != 4
                or data.shape[0] != self.length
                or min(data.shape[1:3]) < 1
                or data.shape[-1] != 3
                or data.dtype != np.uint8
            ):
                key = CAMERA_KEYS[view]
                raise ValueError(f"obs/{key} must have aligned uint8 shape ({self.length}, H, W, 3), got {data.shape}")

    def read_view(self, view: str, indices) -> np.ndarray:
        return self.views[view][indices]

    def read_states_actions(self, indices) -> tuple[np.ndarray, np.ndarray]:
        states = np.concatenate((self.ee_states[indices], self.gripper_states[indices]), axis=1).astype(np.float32)
        actions = self.actions[indices].astype(np.float32)
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("RoboMemArena demonstration contains non-finite sampled states or actions")
        return states, actions

    def sample_states_actions(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        indices = uniform_frame_indices(self.length, min(self.length, count))
        states, actions = self.read_states_actions(indices)
        if self.length < count:
            padding = ((0, count - self.length), (0, 0))
            states, actions = np.pad(states, padding, mode="edge"), np.pad(actions, padding, mode="edge")
        return states, actions


@contextmanager
def open_robomemarena_trajectory(path: Path, demo_id: int):
    if type(demo_id) is not int or demo_id < 0:
        raise ValueError("RoboMemArena demo_id must be a nonnegative integer")
    try:
        import h5py  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Reading RoboMemArena demonstrations requires h5py") from exc

    with h5py.File(path, "r") as handle:
        group = f"data/demo_{demo_id}"
        try:
            trajectory = RoboMemArenaTrajectory(handle[group])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid RoboMemArena trajectory {path} / {group}: {exc}") from exc
        yield trajectory


class RoboMemArenaDemoDataset:
    """Implement the demo loading interface used by the policy and preflight."""

    random_select = False

    def __init__(self, root: Path, num_sample_frames: int, num_sample_actions: int):
        self.root = root
        self.num_sample_frames = num_sample_frames
        self.num_sample_actions = num_sample_actions
        self._specs: dict[int, dict] = {}

    def lock_policy_demonstrations(self, specs: dict[int, dict]) -> None:
        for task_id, spec in specs.items():
            validate_locked_frames(spec, self.num_sample_frames, CAMERA_KEYS)
            path = trajectory_path(self.root, task_id, spec["episode_id"])
            if path.relative_to(self.root).as_posix() != spec["source_file"]:
                raise ValueError(f"Full trajectory path differs from the lock for RoboMemArena task {task_id}")
        self._specs = specs

    def load_incontext_demonstration(self, current_ep_idx: int, task_index: int) -> dict:
        spec = self._specs.get(task_index)
        if spec is None:
            raise ValueError(f"No locked RoboMemArena demonstration for task {task_index}")
        seed, demo_id, indices = spec["episode_id"], spec["demo_id"], spec["frame_indices"]
        path = self.root / spec["source_file"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != spec["source_sha256"]:
                raise ValueError(f"Full trajectory bytes differ from the lock for RoboMemArena task {task_index}")
        with open_robomemarena_trajectory(path, demo_id) as trajectory:
            if trajectory.length != spec["total_frames"]:
                raise ValueError(f"Full trajectory length differs from the lock for RoboMemArena task {task_index}")
            images = {view: trajectory.read_view(view, indices) for view in CAMERA_KEYS}
            states, actions = trajectory.sample_states_actions(self.num_sample_actions)
        views = sampled_view_metadata(images, indices)
        if views != spec["views"]:
            raise ValueError(f"Loaded image bytes differ from the lock for RoboMemArena task {task_index}")
        audit = {
            "task_id": task_index,
            "episode_id": seed,
            "demo_id": demo_id,
            "total_frames": spec["total_frames"],
            "frame_indices": indices,
            "views": views,
            "states_shape": list(states.shape),
            "actions_shape": list(actions.shape),
            "states_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
            "actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
        }
        logger.info("LOCKED_DEMO %s", json.dumps(audit, sort_keys=True))
        return {
            "dem_prompt_images": images,
            "dem_prompt_states": states,
            "dem_prompt_actions": actions,
            "selected_episode": np.array([seed], dtype=np.int32),
        }
