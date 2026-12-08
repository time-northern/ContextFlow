
"""Check all locked frames through the actual ContextFlow demo loader before formal trials."""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from openpi.training.custom_dataset import CustomLeRobotDataset
from prepare_new_demo_ablation import MODES, TASK_ORDER, read_json, write_json


def digest(array):
    return hashlib.sha256(array.numpy().tobytes()).hexdigest()


def check_demonstrations(run_dir, modes=MODES, task_order=TASK_ORDER):
    manifest = read_json(run_dir / "demonstrations.json")
    episodes = sorted(demo["episode_id"] for group in manifest["groups"].values() for demo in group.values())
    dataset = CustomLeRobotDataset(
        "physical-intelligence/libero",
        episodes=episodes,
        local_files_only=True,
        delta_timestamps={"actions": [i / 10 for i in range(50)]},
        num_sample_frames=8,
        num_sample_actions=128,
        random_select=False,
    )
    available = dataset.task_to_episode.copy()
    checks = {}
    for group in manifest["groups"]:
        reference_numeric_digests = {}
        for mode in modes:
            key = f"{group}/{mode}"
            dataset.task_to_episode = available.copy()
            protocol = read_json(run_dir / key / "protocol.json")
            specs = {int(task): demo for task, demo in protocol["demonstrations"].items()}
            dataset.lock_policy_demonstrations(specs)
            checks[key] = {}
            for task in task_order:
                actual = dataset.load_incontext_demonstration(-1, task)
                states, actions = actual["dem_prompt_states"], actual["dem_prompt_actions"]
                if tuple(states.shape) != (128, 8) or tuple(actions.shape) != (128, 7):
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
    write_json(run_dir / "smoke" / "all-demo-loads.json", check_demonstrations(run_dir))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)
