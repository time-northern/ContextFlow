"""Prepare locked full-trajectory uniform demonstration protocols."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from prepare_new_demo_ablation import jsonl
from prepare_new_demo_ablation import read_json
from prepare_new_demo_ablation import write_json

from openpi.training.config_libero import LIBERO_UNSEEN_TASKS
from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source
from openpi.training.demo_frame_sampling import sampled_view_metadata
from openpi.training.demo_frame_sampling import uniform_frame_indices
from openpi.training.robomemarena_demo import CAMERA_KEYS
from openpi.training.robomemarena_demo import open_robomemarena_trajectory
from openpi.training.robomemarena_demo import trajectory_path

LIBERO_REPO = "physical-intelligence/libero"
GROUPS = ("A", "B", "C")


def load_demo_config(config: dict, *, required_groups: tuple[str, ...] = ()) -> tuple[dict, tuple[str, ...]]:
    source = demo_source(config)
    frame_count = demo_frame_count(config)
    tasks = config["tasks"]
    if not tasks:
        raise ValueError("Specify at least one task with a demonstration")
    groups = tuple(group for group in GROUPS if group in required_groups or any(group in task for task in tasks))
    if not groups:
        raise ValueError("Specify at least one demonstration group (A, B, or C)")

    common = {"demo_source": source, "demo_frame_count": frame_count}
    if source == "libero":
        home = Path(config["lerobot_home"]).expanduser().resolve()
        common["lerobot_home"] = str(home)
        meta = home / LIBERO_REPO / "meta"
        tasks_by_id = {row["task_index"]: row["task"] for row in jsonl(meta / "tasks.jsonl")}
        episodes_by_id = {row["episode_index"]: row["tasks"] for row in jsonl(meta / "episodes.jsonl")}
    else:
        root = Path(config["robomemarena_root"]).expanduser().resolve()
        common["robomemarena_root"] = str(root)

    mapped_tasks = {}
    for task in tasks:
        task_id = task["task_index"] if source == "libero" else task["task_id"]
        if type(task_id) is not int or task_id in mapped_tasks:
            raise ValueError(f"Invalid or duplicate task ID: {task_id}")
        if source == "libero":
            if task_id not in tasks_by_id:
                raise ValueError(f"Unknown LIBERO task: {task_id}")
            prompt = tasks_by_id[task_id]
            if config.get("unseen_only", False) and prompt not in LIBERO_UNSEEN_TASKS:
                raise ValueError(f"Task {task_id} is outside the unseen split")
        identities = []
        for group in groups:
            episode = task.get(group)
            if source == "libero":
                if type(episode) is not int or prompt not in episodes_by_id.get(episode, ()):
                    raise ValueError(f"Set a LeRobot episode ID for group {group} belonging to task {task_id}")
                identities.append(episode)
            else:
                if not isinstance(episode, dict) or type(episode.get("demo_id")) is not int or episode["demo_id"] < 0:
                    raise ValueError(f"Set seed and nonnegative demo_id for group {group}, task {task_id}")
                trajectory_path(root, task_id, episode.get("seed"))
                identities.append((episode["seed"], episode["demo_id"]))
        if len(set(identities)) != len(groups):
            raise ValueError(f"Set distinct demonstrations for {'/'.join(groups)} for task {task_id}")
        mapped_tasks[task_id] = {**task, "task": prompt} if source == "libero" else task
    return {**common, "tasks": list(mapped_tasks.values()), "task_evaluation_order": list(mapped_tasks)}, groups


class LiberoTrajectory:
    def __init__(self, path: Path, task_id: int, episode_id: int):
        import pyarrow.parquet as pq  # noqa: PLC0415

        self.path = path
        self.table = pq.read_table(path, columns=["frame_index", "episode_index", "task_index", *CAMERA_KEYS])
        self.length = len(self.table)
        if (
            self.table["frame_index"].to_pylist() != list(range(self.length))
            or set(self.table["episode_index"].to_pylist()) != {episode_id}
            or set(self.table["task_index"].to_pylist()) != {task_id}
        ):
            raise ValueError(f"Dataset rows in {path} do not match task {task_id}, episode {episode_id}")

    def read_view(self, view: str, indices) -> np.ndarray:
        from export_expert_demos import decode  # noqa: PLC0415

        values = self.table[view].take(indices).to_pylist()
        return np.stack([np.asarray(decode(value), dtype=np.uint8) for value in values])

    def read_states_actions(self, indices) -> tuple[np.ndarray, np.ndarray]:
        import pyarrow.parquet as pq  # noqa: PLC0415

        table = pq.read_table(self.path, columns=["state", "actions"]).take(indices)
        return tuple(np.asarray(table[key].to_pylist(), dtype=np.float32) for key in ("state", "actions"))


@contextmanager
def open_demo(common: dict, task_id: int, episode):
    if demo_source(common) == "libero":
        root = Path(common["lerobot_home"]) / LIBERO_REPO
        info = read_json(root / "meta/info.json")
        path = root / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
        yield LiberoTrajectory(path, task_id, episode), path, {"episode_id": episode}
    else:
        root = Path(common["robomemarena_root"])
        seed, demo_id = episode["seed"], episode["demo_id"]
        path = trajectory_path(root, task_id, seed)
        with open_robomemarena_trajectory(path, demo_id) as trajectory:
            yield (
                trajectory,
                path,
                {
                    "episode_id": seed,
                    "demo_id": demo_id,
                    "source_file": path.relative_to(root).as_posix(),
                },
            )


def uniform_sampling(length: int, count: int, mode: str) -> dict:
    start = perf_counter()
    first_half = mode == "half_uniform"
    indices = uniform_frame_indices(length, count, first_half=first_half).tolist()
    return {
        "frame_indices": indices,
        "sampling": {
            "method": mode,
            "candidate_count": length // 2 if first_half else length,
            "preprocessing_seconds": perf_counter() - start,
        },
    }


def describe_demo(common: dict, task_id: int, episode, select) -> dict:
    with open_demo(common, task_id, episode) as (trajectory, path, identity):
        specs = select(trajectory)
        for spec in specs.values():
            indices = spec["frame_indices"]
            images = {view: trajectory.read_view(view, indices) for view in CAMERA_KEYS}
            spec["views"] = sampled_view_metadata(images, indices)
        length = trajectory.length
    with path.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {**identity, "total_frames": length, "source_sha256": source_hash, "sampling": specs}


def condition_protocols(manifest: dict, digest: str, modes: tuple[str, ...]):
    for group, demos in manifest["groups"].items():
        for mode in modes:
            demonstrations = {}
            for task, demo in demos.items():
                spec = demo["sampling"][mode]
                demonstrations[task] = {
                    **{key: value for key, value in demo.items() if key != "sampling"},
                    **spec,
                    "sampling": {**spec["sampling"], "demonstration_group": group},
                }
            yield (
                Path(group) / mode,
                {
                    **manifest["common"],
                    "demonstration_group": group,
                    "frame_sampling_mode": mode,
                    "demonstration_manifest_sha256": digest,
                    "demonstrations": demonstrations,
                },
            )


def prepare_protocols(common: dict, groups: tuple[str, ...], run_dir: Path, select) -> None:
    if run_dir.exists():
        raise FileExistsError(f"Run directory exists: {run_dir}")
    demos = {group: {} for group in groups}
    id_key = "task_index" if demo_source(common) == "libero" else "task_id"
    for task in common["tasks"]:
        task_id = task[id_key]
        for group in groups:
            episode = task[group]
            try:
                demos[group][str(task_id)] = describe_demo(common, task_id, episode, select)
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Demonstration {group}, task {task_id}, episode {episode}: {exc}") from exc

    manifest = {"common": common, "groups": demos}
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "demonstrations.json"
    write_json(manifest_path, manifest)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for relative, protocol in condition_protocols(manifest, digest, common["frame_sampling_modes"]):
        folder = run_dir / relative
        folder.mkdir(parents=True)
        write_json(folder / "protocol.json", protocol)


def prepare(config_path: Path, run_dir: Path) -> None:
    common, groups = load_demo_config(read_json(config_path))
    common["frame_sampling_modes"] = ["full_uniform"]
    count = demo_frame_count(common)

    def select(trajectory):
        return {"full_uniform": uniform_sampling(trajectory.length, count, "full_uniform")}

    prepare_protocols(common, groups, run_dir, select)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    prepare(args.config, args.run_dir)
