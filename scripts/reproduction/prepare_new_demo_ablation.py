
"""Lock the new LIBERO demonstrations and sampling indices before evaluation."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from export_expert_demos import decode

REPRO = Path("logs/reproduction")
REFERENCE = REPRO / "frame_ablation_20261126_221756_full_uniform" / "protocol.json"
DATASET = Path("datasets/physical-intelligence/libero")
TASK_ORDER = (35, 36, 28, 25)
GROUPS = ("A", "B")
MODES = ("full_uniform", "half_uniform", "full_random", "second_half_uniform")
OLD_EPISODES = {35: 1278, 36: 1280, 28: 821, 25: 814}
FIXED_36 = {"A": 1285, "B": 1307}
DEMO_SELECTION_SEED = 20261130
IMAGE_SAMPLING_SEED = 831741
FRAME_COUNT = 8
TRIALS = 50


def read_json(path):
    return json.loads(path.read_text())


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def rng(*components):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(components)))


def frame_indices(task_id, episode, length):
    from openpi.training.demo_frame_sampling import uniform_frame_indices

    middle = length // 2
    return {
        "full_uniform": uniform_frame_indices(length, FRAME_COUNT).tolist(),
        "half_uniform": uniform_frame_indices(length, FRAME_COUNT, first_half=True).tolist(),
        "full_random": np.sort(
            rng(IMAGE_SAMPLING_SEED, task_id, episode).choice(length, FRAME_COUNT, replace=False)
        ).tolist(),
        "second_half_uniform": np.linspace(middle, length - 1, FRAME_COUNT, dtype=int).tolist(),
    }


def episode_source(dataset_info, episode):
    return DATASET / dataset_info["data_path"].format(
        episode_chunk=episode // dataset_info["chunks_size"], episode_index=episode
    )


def verify_candidate(source, revision, recorded, episode, task_id, length):
    relative = source.relative_to(DATASET)
    prior = recorded[str(relative)]
    hf_metadata = (DATASET / ".cache/huggingface/download" / f"{relative}.metadata")
    if hf_metadata.exists() and hf_metadata.read_text().splitlines()[:2] != [revision, prior["download_etag"]]:
        raise ValueError(f"Dataset revision or download etag mismatch: {source}")
    if source.stat().st_size != prior["bytes"] or length != prior["rows"]:
        raise ValueError(f"Dataset size or row count mismatch: {source}")
    table = pq.read_table(source, columns=["task_index", "episode_index", "frame_index"])
    if (
        len(table) != length
        or table["frame_index"].to_pylist() != list(range(length))
        or set(table["episode_index"].to_pylist()) != {episode}
        or set(table["task_index"].to_pylist()) != {task_id}
    ):
        raise ValueError(f"Invalid task, episode, or frame indices in {source}")


def describe_sampled_views(table, indices, episode):
    selected = table.take(indices)
    views = {}
    for view in ("image", "wrist_image"):
        pixels = np.stack([np.asarray(decode(value), dtype=np.uint8) for value in selected[view].to_pylist()])
        if pixels.shape != (FRAME_COUNT, 256, 256, 3):
            raise ValueError(f"Unexpected {view} shape in episode {episode}: {pixels.shape}")
        views[view] = {
            "frame_indices": indices,
            "shape": list(pixels.shape),
            "sha256_rgb_uint8": hashlib.sha256(pixels.tobytes()).hexdigest(),
        }
    return views


def describe_demo(task_id, episode, length, source, expected_sha256, sampling=None):
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Chosen episode bytes do not match the pinned download etag: {source}")
    table = pq.read_table(source, columns=["image", "wrist_image"])
    frames = {}
    if sampling is None:
        sampling = frame_indices(task_id, episode, length)
    for mode, indices in sampling.items():
        frames[mode] = {"frame_indices": indices, "views": describe_sampled_views(table, indices, episode)}
    return {
        "task_id": task_id,
        "episode_id": episode,
        "total_frames": length,
        "source": str(source.resolve()),
        "source_sha256": digest,
        "sampling": frames,
    }


def main(output):
    reference = read_json(REFERENCE)
    revision = reference["dataset_commit"]
    storage = read_json(Path("logs/storage/dataset-download-verification.json"))
    if (
        storage["revision"] != revision or not storage["verified"]
        or (REPRO / "dataset-revision.txt").read_text().strip() != revision
        or not storage["all_download_metadata_revisions_match"]
    ):
        raise ValueError("Installed dataset revision does not match the original ablation")

    candidates = {}
    groups = {group: {} for group in GROUPS}
    dataset_info = read_json(DATASET / "meta/info.json")
    descriptions = {record["task_index"]: record["task"] for record in jsonl(DATASET / "meta/tasks.jsonl")}
    episode_records = {record["episode_index"]: record for record in jsonl(DATASET / "meta/episodes.jsonl")}
    recorded = {entry["path"]: entry for entry in storage["files"]}
    for task_id in TASK_ORDER:
        valid = {}
        for episode, metadata in sorted(episode_records.items()):
            length = metadata["length"]
            if (
                descriptions[task_id] not in metadata["tasks"]
                or episode == OLD_EPISODES[task_id]
                or length // 2 < FRAME_COUNT
            ):
                continue
            source = episode_source(dataset_info, episode)
            verify_candidate(source, revision, recorded, episode, task_id, length)
            valid[episode] = length
        candidates[task_id] = valid
        if task_id == 36:
            choices = [FIXED_36[group] for group in GROUPS]
        else:
            choices = rng(DEMO_SELECTION_SEED, task_id).choice(list(valid), len(GROUPS), replace=False).tolist()
        for group, episode in zip(GROUPS, choices, strict=True):
            source = episode_source(dataset_info, episode)
            groups[group][task_id] = describe_demo(
                task_id, episode, valid[episode], source, recorded[str(source.relative_to(DATASET))]["download_etag"]
            )
            print(f"{group} task {task_id}: episode {episode}, {valid[episode]} frames, {len(valid)} eligible", flush=True)

    manifest = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_commit": revision,
        "source_protocol": str(REFERENCE),
        "task_evaluation_order": TASK_ORDER,
        "excluded_original_episodes": OLD_EPISODES,
        "demo_selection_seed": DEMO_SELECTION_SEED,
        "demo_selection_rule": "Sorted eligible episodes; PCG64 SeedSequence([demo_selection_seed, task_id]); draw A then B without replacement, except fixed task 36.",
        "image_sampling_seed": IMAGE_SAMPLING_SEED,
        "image_sampling_rule": "PCG64 SeedSequence([image_sampling_seed, task_id, episode_id]); choice without replacement, then sort; uniform modes use NumPy linspace with dtype=int and inclusive endpoints.",
        "verified_candidates_and_lengths": candidates,
        "groups": groups,
    }
    output.mkdir(parents=True)
    manifest_path = output / "demonstrations.json"
    write_json(manifest_path, manifest)
    manifest_path.chmod(0o444)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    common = {key: reference[key] for key in (
        "dataset_commit", "checkpoint", "checkpoint_load_dtype", "JAX_DEFAULT_MATMUL_PRECISION",
        "tasks", "seed", "model_config", "model_rng_seed", "suite_order", "dataset_local_files_only",
    )}
    for group in GROUPS:
        for mode in MODES:
            folder = output / group / mode
            folder.mkdir(parents=True)
            protocol = {
                **common,
                "status": "locked before evaluation",
                "demonstration_group": group,
                "frame_sampling_mode": mode,
                "demonstration_manifest": "../../demonstrations.json",
                "demonstration_manifest_sha256": manifest_hash,
                "repository_base_commit": reference["repository_commit"],
                "task_evaluation_order": TASK_ORDER,
                "initial_state_indices": list(range(TRIALS)),
                "trials_per_task": TRIALS,
                "expected_valid_rollouts": TRIALS * len(TASK_ORDER),
                "replan_steps": 5,
                "num_steps_wait": 10,
                "resize_size": 224,
                "max_steps": {"libero_spatial": 220, "libero_object": 280},
                "model_rng_rule": "JAX threefry2x32: fold_in(fold_in(key(base_seed), global_task_id), initial_state_index); fold_in(rollout_key, zero_based_replan_index).",
                "demonstrations": {
                    task_id: {
                        **{key: demo[key] for key in ("episode_id", "total_frames", "source_sha256")},
                        **demo["sampling"][mode],
                    }
                    for task_id, demo in groups[group].items()
                },
            }
            write_json(folder / "protocol.json", protocol)
            (folder / "protocol.json").chmod(0o444)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
