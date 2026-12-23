"""Prepare LIBERO IC-VFE reference data for locked ContextFlow retrieval tasks."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyarrow.parquet as pq

from vfe.data_splits import versioned_processed_dir
from vfe.labels import PER_DEMO_GROUND_TRUTH_VERSION, discretize_values, relative_progress_values
from vfe.libero_io import get_demo_length, list_demo_keys, save_demo_labels, write_json

PRESET = "libero100_seed123_70_30_query40_ctx10_new"
RAW_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
VIEWS = ("agentview_rgb", "eye_in_hand_rgb")
PROPRIO = (("joint_states", 7), ("gripper_states", 2))


def read_json(path):
    return json.loads(path.read_text())


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked_actions(protocol, task):
    task_id = task["task_index"]
    demo = protocol["demonstrations"][str(task_id)]
    episode = demo["episode_id"]
    dataset = Path(protocol["lerobot_home"]) / "physical-intelligence/libero"
    info = read_json(dataset / "meta/info.json")
    path = dataset / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    if file_sha256(path) != demo["source_sha256"]:
        raise ValueError(f"Locked demonstration checksum mismatch: {path}")
    table = pq.read_table(path, columns=["task_index", "episode_index", "actions"])
    if len(table) != demo["total_frames"] or set(table["task_index"].to_pylist()) != {task_id}:
        raise ValueError(f"Locked demonstration task or length mismatch: {path}")
    if set(table["episode_index"].to_pylist()) != {episode}:
        raise ValueError(f"Locked demonstration episode mismatch: {path}")
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    return episode, actions


def action_alignment(raw_actions, target_actions):
    """Find the locked action sequence in a raw demo, allowing dropped frames."""
    if raw_actions.shape[1:] != target_actions.shape[1:] or len(raw_actions) < len(target_actions):
        return None
    cursor = 0
    indices = []
    for target in target_actions:
        matches = np.flatnonzero(np.all(np.isclose(raw_actions[cursor:], target, atol=1e-6), axis=1))
        if not len(matches):
            return None
        index = cursor + int(matches[0])
        indices.append(index)
        cursor = index + 1
    return indices


def verify_demo(group, length):
    for key in VIEWS:
        data = group["obs"][key]
        if data.shape[0] != length or data.ndim != 4 or data.shape[-1] != 3 or data.dtype != np.uint8:
            raise ValueError(f"Invalid raw RGB data in {data.name}")
    for key, dim in PROPRIO:
        data = group.get(key)
        if data is None:
            data = group["obs"][key]
        if data.shape != (length, dim) or not np.isfinite(data[:]).all():
            raise ValueError(f"Invalid raw proprioception in {data.name}")


def prepare_task(protocol, task, raw_root, processed_dir):
    task_id = task["task_index"]
    # Local runtime IDs are outside the official LIBERO-100 ID range.
    vfe_id = 100 + task_id
    instruction = task["task"]
    task_name = instruction.replace(" ", "_")
    raw = raw_root / task["suite"] / f"{task_name}_demo.hdf5"
    episode, target_actions = locked_actions(protocol, task)
    matches = {}
    with h5py.File(raw, "r") as h5:
        demo_ids = list_demo_keys(h5)
        if len(demo_ids) < 2:
            raise ValueError(f"Need a reference and query demo in {raw}")
        lengths = {demo_id: get_demo_length(h5, demo_id) for demo_id in demo_ids}
        for demo_id, length in lengths.items():
            group = h5[f"data/{demo_id}"]
            verify_demo(group, length)
            alignment = action_alignment(np.asarray(group["actions"], dtype=np.float32), target_actions)
            if alignment is not None:
                matches[demo_id] = alignment

    reference = min(matches or lengths, key=lambda demo_id: lengths[demo_id])
    query_ids = [demo_id for demo_id in demo_ids if demo_id != reference]
    demos = []
    for demo_id, length in lengths.items():
        values = relative_progress_values(length)
        bins = discretize_values(values, num_bins=201, value_min=-1.0, value_max=0.0)
        label = processed_dir / "labels" / f"task_{vfe_id:03d}" / f"{demo_id}.npz"
        save_demo_labels(
            label, value_continuous=values, value_bin=bins, demo_length=length,
            demo_id=demo_id, task_id=vfe_id, task_name=task_name, demo_role="value",
            task_split="all", demo_split="all", source_hdf5=str(raw), num_bins=201,
            value_min=-1.0, value_max=0.0, data_split_preset=PRESET,
        )
        demos.append({
            "demo_id": demo_id, "demo_role": "value", "demo_split": "all",
            "demo_length": length, "label_path": str(label.relative_to(processed_dir)),
            "source_hdf5": str(raw),
        })
    task_metadata = {
        "task_id": vfe_id, "task_name": task_name, "suite": task["suite"],
        "language_instruction": instruction, "task_split": "all",
        "data_split_preset": PRESET, "dataset_path": str(raw), "demo_ids": demo_ids,
        "task_max_demo_length": max(lengths.values()), "num_bins": 201,
        "value_range": [-1.0, 0.0], "demos": demos,
    }
    metadata_path = Path("tasks") / f"task_{vfe_id:03d}.json"
    write_json(processed_dir / metadata_path, task_metadata)
    audit = {
        "contextflow_task_id": task_id, "vfe_task_id": vfe_id,
        "language_instruction": instruction, "contextflow_episode": episode,
        "raw_hdf5": str(raw), "raw_sha256": file_sha256(raw), "raw_dataset_revision": RAW_REVISION,
        "reference_demo": reference, "reference_frames": lengths[reference],
        "action_alignment_matches": sorted(matches),
        "reference_selection": "matching_locked_actions" if reference in matches else "shortest_same_task_demo",
        "matched_raw_frame_indices": matches.get(reference),
    }
    manifest_record = {
        "task_id": vfe_id, "suite": task["suite"], "task_name": task_name,
        "language_instruction": instruction, "eval_query_demo_ids": query_ids,
        "eval_context_demo_ids": [reference],
    }
    print(f"ContextFlow {task_id} -> VFE {vfe_id}, {reference} ({audit['reference_selection']})", flush=True)
    return {"task_id": vfe_id, "metadata_path": str(metadata_path)}, manifest_record, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, action="append", required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("/root/VICTR-libero100"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks, records, audit = [], [], []
    task_map = {}
    with TemporaryDirectory(dir=output.parent, prefix=".vfe-runtime-") as directory:
        stage = Path(directory)
        processed_dir = versioned_processed_dir(stage / "processed", PER_DEMO_GROUND_TRUTH_VERSION)
        for path in args.protocol:
            protocol = read_json(path)
            if protocol["demo_source"] != "libero":
                raise ValueError(f"Expected a LIBERO protocol: {path}")
            for task in protocol["tasks"]:
                task_id = str(task["task_index"])
                if task_id in task_map:
                    raise ValueError(f"Duplicate task {task_id}")
                stub, record, details = prepare_task(protocol, task, args.raw_root.resolve(), processed_dir)
                tasks.append(stub)
                records.append(record)
                audit.append(details)
                task_map[task_id] = record["task_id"]

        write_json(processed_dir / "summary.json", {
            "data_split_preset": PRESET, "dataset": "ContextFlow LIBERO runtime references",
            "tasks": tasks, "num_total_tasks": len(tasks),
        })
        write_json(stage / "reference-manifest.json", {
            "split_name": "contextflow_runtime_reference_demos", "train_tasks": [],
            "unseen_eval_tasks": records,
        })
        config = read_json(args.upstream / "libero100/vfe_data_splits.json")
        preset = config[PRESET]
        preset["description"] = "Local ContextFlow runtime references using the released checkpoint's label semantics."
        preset["manifest"] = "reference-manifest.json"
        preset["preprocess"]["dataset_root"] = str(args.raw_root.resolve())
        preset["preprocess"]["output_dir"] = str(output / "processed")
        write_json(stage / "vfe_data_splits.json", config)
        write_json(stage / "task-map.json", task_map)
        write_json(stage / "reference-audit.json", {"references": audit})
        stage.rename(output)


if __name__ == "__main__":
    main()
