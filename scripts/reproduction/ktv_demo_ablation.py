"""Prepare and run a paired ContextFlow LIBERO frame ablation."""

import argparse
from collections import Counter
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import shlex
import signal
import sys
from time import perf_counter

from export_expert_demos import decode
import numpy as np
from prepare_new_demo_ablation import FRAME_COUNT
from prepare_new_demo_ablation import GROUPS
from prepare_new_demo_ablation import describe_sampled_views
from prepare_new_demo_ablation import jsonl
from prepare_new_demo_ablation import read_json
from prepare_new_demo_ablation import write_json
import pyarrow.parquet as pq
from run_new_demo_ablation import client_command
from run_new_demo_ablation import interrupted
from run_new_demo_ablation import now
from run_new_demo_ablation import run_condition
from run_new_demo_ablation import server_command
from run_new_demo_ablation import validate_records

from openpi.training.config_libero import LIBERO_UNSEEN_TASKS
from openpi.training.demo_frame_sampling import ktv_candidate_indices
from openpi.training.demo_frame_sampling import ktv_kmeans_indices
from openpi.training.demo_frame_sampling import uniform_frame_indices

MODES = ("full_uniform", "half_uniform", "ktv_dino_kmeans")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SELECTION_VIEW = "image"
DINO_MODEL = "facebook/dinov2-large"
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
SUPPLEMENT_RULE = "largest minimum temporal distance to selected frames in the candidate pool; earliest tie"
logger = logging.getLogger(__name__)


class DinoFeatures:
    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def __call__(self, image_column, candidates):
        import torch  # noqa: PLC0415

        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("Run KTV feature extraction on the GPU machine with CUDA-enabled PyTorch")
            from torchvision import transforms  # noqa: PLC0415
            from transformers import Dinov2Model  # noqa: PLC0415

            start = perf_counter()
            # KTV keyframe_select_new.py's fast_transform and DINOv2 pooler output.
            self.transform = transforms.Compose(
                [
                    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ]
            )
            model = self.settings["dinov2_model"]
            self.model = (
                Dinov2Model.from_pretrained(
                    model, revision=self.settings["revision"], use_safetensors=True, torch_dtype=torch.float32
                )
                .eval()
                .to("cuda")
            )
            logger.info("Loaded DINOv2 from %s in %.3fs", model, perf_counter() - start)

        batches = []
        batch_size = self.settings["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(candidates), batch_size):
                images = image_column.take(candidates[start : start + batch_size]).to_pylist()
                pixels = torch.stack([self.transform(decode(image)) for image in images]).to("cuda")
                batches.append(self.model(pixel_values=pixels).pooler_output.cpu().numpy())
        return np.concatenate(batches)


def load_config(config_path):
    config = read_json(config_path)
    checkpoint = Path(config["checkpoint"]).expanduser().resolve()
    if not (checkpoint / "params").is_dir() or not (checkpoint / "assets").is_dir():
        raise ValueError(f"Set checkpoint to a ContextFlow step directory with params/ and assets/: {checkpoint}")
    home = Path(config["lerobot_home"]).expanduser().resolve()
    dataset = home / "physical-intelligence/libero"
    tasks_by_id = {row["task_index"]: row["task"] for row in jsonl(dataset / "meta/tasks.jsonl")}
    if type(config["trials_per_task"]) is not int or not 1 <= config["trials_per_task"] <= 50:
        raise ValueError("trials_per_task must be an integer from 1 to 50")
    for key in ("seed", "model_rng_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**32:
            raise ValueError(f"{key} must be an unsigned 32-bit integer")
    if type(config["unseen_only"]) is not bool:
        raise ValueError("unseen_only must be a boolean")

    groups = (*GROUPS, "C") if any("C" in task for task in config["tasks"]) else GROUPS
    if "C" in groups:
        missing = [str(task["task_index"]) for task in config["tasks"] if task.get("C") is None]
        if missing:
            raise ValueError(f"Missing C episode IDs for tasks {', '.join(missing)}")
    episodes_by_id = {row["episode_index"]: row["tasks"] for row in jsonl(dataset / "meta/episodes.jsonl")}
    tasks = {}
    for task in config["tasks"]:
        task_id = task["task_index"]
        suite = task["suite"]
        if type(task_id) is not int or task_id not in tasks_by_id or task_id in tasks or suite not in MAX_STEPS:
            raise ValueError(f"Invalid suite or duplicate/unknown dataset task: {task}")
        if config["unseen_only"] and tasks_by_id[task_id] not in LIBERO_UNSEEN_TASKS:
            raise ValueError(f"Task {task_id} is outside the unseen split")
        episode_ids = [task.get(group) for group in groups]
        if any(type(ep) is not int or ep < 0 for ep in episode_ids) or len(set(episode_ids)) != len(groups):
            raise ValueError(f"Set distinct LeRobot episode IDs for {'/'.join(groups)} for task {task_id}")
        for group, episode in zip(groups, episode_ids, strict=True):
            if tasks_by_id[task_id] not in episodes_by_id.get(episode, ()):
                raise ValueError(f"Episode {episode} in group {group} does not belong to task {task_id}")
        tasks[task_id] = {**task, "task": tasks_by_id[task_id]}
    if not tasks:
        raise ValueError("Specify at least one LIBERO task with demonstration episode IDs")

    ktv = config["ktv"]
    maximum = ktv["max_candidates"]
    if maximum is not None and (type(maximum) is not int or maximum < FRAME_COUNT):
        raise ValueError(f"ktv.max_candidates must be null or an integer >= {FRAME_COUNT}")
    if type(ktv["batch_size"]) is not int or ktv["batch_size"] < 1:
        raise ValueError("ktv.batch_size must be a positive integer")
    model = ktv["dinov2_model"]
    if model != DINO_MODEL:
        model = Path(model).expanduser().resolve()
        if not (model / "config.json").is_file():
            raise ValueError(f"DINOv2 must be {DINO_MODEL} or a local snapshot directory: {model}")
        model = str(model)

    suite_order = list(dict.fromkeys(task["suite"] for task in tasks.values()))
    task_order = [tid for suite in suite_order for tid, task in tasks.items() if task["suite"] == suite]
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_load_dtype": "float32",
        "JAX_DEFAULT_MATMUL_PRECISION": "float32",
        "lerobot_home": str(home),
        "tasks": [tasks[tid] for tid in task_order],
        "task_evaluation_order": task_order,
        "suite_order": suite_order,
        "select_protocol_tasks": True,
        "unseen_only": config["unseen_only"],
        "seed": config["seed"],
        "model_rng_seed": config["model_rng_seed"],
        "trials_per_task": config["trials_per_task"],
        "initial_state_indices": list(range(config["trials_per_task"])),
        "replan_steps": 5,
        "num_steps_wait": 10,
        "resize_size": 224,
        "max_steps": {suite: MAX_STEPS[suite] for suite in suite_order},
        "ktv": {**ktv, "dinov2_model": model, "revision": DINO_REVISION if model == DINO_MODEL else None},
    }


def describe_demo(dataset, info, task_id, episode, ktv, encode):
    source = dataset / info["data_path"].format(
        episode_chunk=episode // info["chunks_size"],
        episode_index=episode,
    )
    table = pq.read_table(source, columns=["frame_index", "episode_index", "task_index", "image", "wrist_image"])
    length = len(table)
    if (
        table["frame_index"].to_pylist() != list(range(length))
        or set(table["episode_index"].to_pylist()) != {episode}
        or set(table["task_index"].to_pylist()) != {task_id}
    ):
        raise ValueError("Dataset rows do not match the configured episode, task, or original frame sequence")

    specs = {}
    for mode in MODES[:2]:
        start = perf_counter()
        first_half = mode == "half_uniform"
        indices = uniform_frame_indices(length, FRAME_COUNT, first_half=first_half).tolist()
        specs[mode] = {
            "frame_indices": indices,
            "sampling": {
                "method": mode,
                "candidate_count": length // 2 if first_half else length,
                "preprocessing_seconds": perf_counter() - start,
            },
        }

    candidates = ktv_candidate_indices(length, FRAME_COUNT, ktv["max_candidates"])
    start = perf_counter()
    features = encode(table[SELECTION_VIEW], candidates)
    encoded_at = perf_counter()
    indices, supplements = ktv_kmeans_indices(features, candidates, FRAME_COUNT)
    specs["ktv_dino_kmeans"] = {
        "frame_indices": indices,
        "sampling": {
            "method": "ktv_dino_kmeans",
            "camera": SELECTION_VIEW,
            "candidate_count": len(candidates),
            "candidate_pool": "uniform_capped" if len(candidates) < length else "full",
            "max_candidates": ktv["max_candidates"],
            "feature_extraction_seconds": encoded_at - start,
            "preprocessing_seconds": perf_counter() - start,
            "kmeans_seed": 0,
            "supplemented_indices": supplements,
            "supplement_rule": SUPPLEMENT_RULE if supplements else None,
        },
    }
    for spec in specs.values():
        spec["views"] = describe_sampled_views(table, spec["frame_indices"], episode)
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"episode_id": episode, "total_frames": length, "source_sha256": source_hash, "sampling": specs}


def condition_protocols(manifest, digest):
    for group, demos in manifest["groups"].items():
        for mode in MODES:
            demonstrations = {}
            for task, demo in demos.items():
                spec = demo["sampling"][mode]
                demonstrations[task] = {
                    **{key: demo[key] for key in ("episode_id", "total_frames", "source_sha256")},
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


def prepare(config_path, run_dir):
    if run_dir.exists():
        raise FileExistsError(f"Run directory exists: {run_dir}")
    common = load_config(config_path)
    dataset = Path(common["lerobot_home"]) / "physical-intelligence/libero"
    info = read_json(dataset / "meta/info.json")
    encode = DinoFeatures(common["ktv"])
    groups = {group: {} for group in (*GROUPS, "C") if group in common["tasks"][0]}
    for task in common["tasks"]:
        task_id = task["task_index"]
        for group in groups:
            episode = task[group]
            try:
                demo = describe_demo(dataset, info, task_id, episode, common["ktv"], encode)
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Demonstration {group}, task {task_id}, episode {episode}: {exc}") from exc
            groups[group][str(task_id)] = demo
            for spec in demo["sampling"].values():
                logger.info(
                    "%s task=%d episode=%d %s frames=%s",
                    group,
                    task_id,
                    episode,
                    spec["sampling"],
                    spec["frame_indices"],
                )

    manifest = {"common": common, "groups": groups}
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "demonstrations.json"
    write_json(manifest_path, manifest)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for relative, protocol in condition_protocols(manifest, digest):
        folder = run_dir / relative
        folder.mkdir(parents=True)
        write_json(folder / "protocol.json", protocol)


def write_results(run_dir, protocols):
    from report_new_demo_ablation import expected_model_keys

    reference = None
    journals = {}
    summary = {}
    for folder, protocol in protocols:
        records = jsonl(run_dir / folder / "rollouts.jsonl")
        validate_records(records, protocol, protocol["task_evaluation_order"])
        journals[folder] = records
        if any(len(row["initial_state_sha256"]) != 64 for row in records):
            raise ValueError(f"Invalid initial state hash: {folder}")
        paired = [(row["initial_state_sha256"], row["rollout_model_key"]) for row in records]
        if reference is None:
            reference = paired
        if paired != reference:
            raise ValueError(f"Initial states or rollout RNG differ across conditions: {folder}")
        successes = Counter(row["task_id"] for row in records if row["success"])
        count = sum(successes.values())
        summary[str(folder)] = {
            "successes": count,
            "rollouts": len(records),
            "success_rate": count / len(records),
            "by_task": {
                str(task): {
                    "episode_id": protocol["demonstrations"][str(task)]["episode_id"],
                    "frame_indices": protocol["demonstrations"][str(task)]["frame_indices"],
                    "successes": successes[task],
                    "rollouts": protocol["trials_per_task"],
                    "success_rate": successes[task] / protocol["trials_per_task"],
                }
                for task in protocol["task_evaluation_order"]
            },
        }
    coordinates = [(row["task_id"], row["initial_state_index"]) for row in next(iter(journals.values()))]
    keys = expected_model_keys(
        coordinates, max(row["replans"] for records in journals.values() for row in records),
        base_seed=protocols[0][1]["model_rng_seed"],
    )
    for folder, records in journals.items():
        for row in records:
            coordinate = row["task_id"], row["initial_state_index"]
            rollout_key, replan_keys = keys[coordinate]
            if row["rollout_model_key"] != rollout_key or row["replan_model_keys"] != replan_keys[:row["replans"]]:
                raise ValueError(f"Model RNG differs from the locked derivation: {folder} at {coordinate}")
    pending = run_dir / "comparison.json.tmp"
    pending.unlink(missing_ok=True)
    write_json(pending, summary)
    pending.replace(run_dir / "comparison.json")


def run(run_dir, port, *, dry_run):
    manifest_path = run_dir / "demonstrations.json"
    manifest = read_json(manifest_path)
    common = manifest["common"]
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    protocols = list(condition_protocols(manifest, digest))
    videos = run_dir / "videos"
    for relative, protocol in protocols:
        if read_json(run_dir / relative / "protocol.json") != protocol:
            raise ValueError(f"Condition protocol differs from the prepared manifest: {relative}")

    os.environ["LEROBOT_HOME"] = common["lerobot_home"]
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = common["JAX_DEFAULT_MATMUL_PRECISION"]
    if dry_run:
        print(f"export LEROBOT_HOME={shlex.quote(common['lerobot_home'])}")
        print(f"export JAX_DEFAULT_MATMUL_PRECISION={common['JAX_DEFAULT_MATMUL_PRECISION']}")
        for relative, protocol in protocols:
            folder = run_dir / relative
            command = server_command(protocol, port, folder / "protocol.json")
            print(f"{relative}\n  {shlex.join(command)}")
            for suite in protocol["suite_order"]:
                command = client_command(folder, folder / "attempt-01", protocol, suite, port, videos)
                print(f"  {shlex.join(command)}")
        return

    from verify_new_demo_preflight import check_demonstrations  # noqa: PLC0415

    with (run_dir / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (run_dir / "driver.pid").write_text(f"{os.getpid()}\n")
        if (run_dir / "comparison.json").exists():
            return
        attempt_number = len(list(run_dir.glob("driver-attempt-*.json"))) + 1
        status_path = run_dir / f"driver-attempt-{attempt_number:02d}.json"
        attempt = {"started_at_utc": now(), "port": port, "command": sys.argv}
        try:
            preflight_path = run_dir / "all-demo-loads.json"
            if not preflight_path.exists():
                write_json(preflight_path, check_demonstrations(run_dir, MODES, common["task_evaluation_order"]))
            preflight = read_json(preflight_path)
            for relative, _ in protocols:
                run_condition(
                    run_dir / relative, port, videos, preflight[str(relative)], digest,
                    task_order=common["task_evaluation_order"],
                )
            write_results(run_dir, protocols)
        except (Exception, KeyboardInterrupt) as exc:
            write_json(status_path, {**attempt, "ended_at_utc": now(), "exit_status": 1, "reason": repr(exc)})
            raise
        else:
            write_json(status_path, {**attempt, "ended_at_utc": now(), "exit_status": 0})


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Extract DINOv2 features and lock all configured protocols")
    prep.add_argument("config", type=Path)
    prep.add_argument("run_dir", type=Path)
    evaluate = commands.add_parser("run", help="Run all prepared conditions")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--port", type=int, default=8177)
    evaluate.add_argument("--dry-run", action="store_true", help="Print the command sets without starting them")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.config, args.run_dir)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        run(args.run_dir, args.port, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
