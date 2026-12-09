"""Check all locked frames through the actual ContextFlow demo loader before formal trials."""

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
from prepare_new_demo_ablation import MODES
from prepare_new_demo_ablation import TASK_ORDER
from prepare_new_demo_ablation import read_json
from prepare_new_demo_ablation import write_json

from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source
from openpi.training.robomemarena_demo import RoboMemArenaDemoDataset

NUM_ACTIONS = 128


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def check_demonstrations(run_dir, modes=None, task_order=None):
    manifest = read_json(run_dir / "demonstrations.json")
    common = manifest.get("common", manifest)
    if modes is None:
        modes = common.get("frame_sampling_modes")
        if modes is None and "common" in manifest:
            first_group = next(iter(manifest["groups"].values()))
            modes = tuple(next(iter(first_group.values()))["sampling"])
    modes = modes or MODES
    task_order = task_order or common.get("task_evaluation_order", TASK_ORDER)
    source = demo_source(common)
    frame_count = demo_frame_count(common)

    if source == "libero":
        from openpi.training.custom_dataset import CustomLeRobotDataset  # noqa: PLC0415

        repo_id = "physical-intelligence/libero"
        episodes = sorted({demo["episode_id"] for group in manifest["groups"].values() for demo in group.values()})
        root = Path(common["lerobot_home"]) / repo_id if "lerobot_home" in common else None
        dataset = CustomLeRobotDataset(
            repo_id,
            root=root,
            episodes=episodes,
            local_files_only=True,
            delta_timestamps={"actions": [i / 10 for i in range(50)]},
            num_sample_frames=frame_count,
            num_sample_actions=NUM_ACTIONS,
            random_select=False,
        )
        available = dataset.task_to_episode.copy()
    else:
        dataset = RoboMemArenaDemoDataset(Path(common["robomemarena_root"]), frame_count, NUM_ACTIONS)

    checks = {}
    for group in manifest["groups"]:
        reference_numeric_digests = {}
        for mode in modes:
            key = f"{group}/{mode}"
            protocol = read_json(run_dir / key / "protocol.json")
            if demo_source(protocol) != source or demo_frame_count(protocol) != frame_count:
                raise ValueError(f"Demonstration source or frame count differs from the manifest for {key}")
            specs = {int(task): demo for task, demo in protocol["demonstrations"].items()}
            if source == "libero":
                dataset.task_to_episode = available.copy()
            dataset.lock_policy_demonstrations(specs)
            checks[key] = {}
            for task in task_order:
                actual = dataset.load_incontext_demonstration(-1, task)
                states, actions = actual["dem_prompt_states"], actual["dem_prompt_actions"]
                if tuple(states.shape) != (NUM_ACTIONS, 8) or tuple(actions.shape) != (NUM_ACTIONS, 7):
                    raise ValueError(f"Unexpected state or action shape for {key}, task {task}")
                numeric_digests = [digest(states), digest(actions)]
                if reference_numeric_digests.setdefault(task, numeric_digests) != numeric_digests:
                    raise ValueError(f"State/action arrays changed across image modes for task {task}")
                if not np.array_equal(actual["selected_episode"], [specs[task]["episode_id"]]):
                    raise ValueError(f"Unexpected episode for {key}, task {task}")
                checks[key][task] = {
                    "episode_id": int(actual["selected_episode"][0]),
                    "frame_indices": specs[task]["frame_indices"],
                    "states_sha256": numeric_digests[0],
                    "actions_sha256": numeric_digests[1],
                }
    return checks


def main(run_dir):
    manifest = read_json(run_dir / "demonstrations.json")
    output = run_dir if "common" in manifest else run_dir / "smoke"
    output.mkdir(exist_ok=True)
    write_json(output / "all-demo-loads.json", check_demonstrations(run_dir))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)
