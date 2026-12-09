"""Prepare paired ContextFlow frame protocols and run LIBERO ablations."""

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

import numpy as np
from PIL import Image
from prepare_demo_protocol import condition_protocols
from prepare_demo_protocol import load_demo_config
from prepare_demo_protocol import prepare_protocols
from prepare_demo_protocol import uniform_sampling
from prepare_new_demo_ablation import GROUPS
from prepare_new_demo_ablation import jsonl
from prepare_new_demo_ablation import read_json
from prepare_new_demo_ablation import write_json
from run_new_demo_ablation import client_command
from run_new_demo_ablation import interrupted
from run_new_demo_ablation import now
from run_new_demo_ablation import run_condition
from run_new_demo_ablation import server_command
from run_new_demo_ablation import validate_records

from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source
from openpi.training.demo_frame_sampling import ktv_candidate_indices
from openpi.training.demo_frame_sampling import ktv_kmeans_indices

MODES = ("full_uniform", "half_uniform", "ktv_dino_kmeans")
RMA_MODES = ("full_uniform", "ktv_dino_kmeans")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
SELECTION_VIEW = "image"
DINO_MODEL = "facebook/dinov2-large"
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
SUPPLEMENT_RULE = "largest minimum temporal distance to selected frames, including endpoints; earliest interior tie"
logger = logging.getLogger(__name__)


class DinoFeatures:
    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def __call__(self, read_frames, candidates):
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
                images = read_frames(candidates[start : start + batch_size])
                pixels = torch.stack([self.transform(Image.fromarray(image)) for image in images]).to("cuda")
                batches.append(self.model(pixel_values=pixels).pooler_output.cpu().numpy())
        return np.concatenate(batches)


def load_libero_evaluation_config(config, tasks):
    checkpoint = Path(config["checkpoint"]).expanduser().resolve()
    if not (checkpoint / "params").is_dir() or not (checkpoint / "assets").is_dir():
        raise ValueError(f"Set checkpoint to a ContextFlow step directory with params/ and assets/: {checkpoint}")
    if type(config["trials_per_task"]) is not int or not 1 <= config["trials_per_task"] <= 50:
        raise ValueError("trials_per_task must be an integer from 1 to 50")
    for key in ("seed", "model_rng_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**32:
            raise ValueError(f"{key} must be an unsigned 32-bit integer")
    if type(config["unseen_only"]) is not bool:
        raise ValueError("unseen_only must be a boolean")
    for task in tasks:
        if task.get("suite") not in MAX_STEPS:
            raise ValueError(f"Invalid LIBERO suite for task {task['task_index']}: {task.get('suite')}")

    suite_order = list(dict.fromkeys(task["suite"] for task in tasks))
    tasks = [task for suite in suite_order for task in tasks if task["suite"] == suite]
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_load_dtype": "float32",
        "JAX_DEFAULT_MATMUL_PRECISION": "float32",
        "tasks": tasks,
        "task_evaluation_order": [task["task_index"] for task in tasks],
        "suite_order": suite_order,
        "select_protocol_tasks": True,
        "audit_loaded_demo_episode": True,
        "unseen_only": config["unseen_only"],
        "seed": config["seed"],
        "model_rng_seed": config["model_rng_seed"],
        "trials_per_task": config["trials_per_task"],
        "initial_state_indices": list(range(config["trials_per_task"])),
        "replan_steps": 5,
        "num_steps_wait": 10,
        "resize_size": 224,
        "max_steps": {suite: MAX_STEPS[suite] for suite in suite_order},
    }


def load_config(config_path):
    config = read_json(config_path)
    libero = demo_source(config) == "libero"
    common, groups = load_demo_config(config, required_groups=GROUPS if libero else ())
    if libero:
        common.update(load_libero_evaluation_config(config, common["tasks"]))
    supported_modes = MODES if libero else RMA_MODES
    modes = config.get("frame_sampling_modes", list(supported_modes))
    if (
        not isinstance(modes, list)
        or not modes
        or any(mode not in supported_modes for mode in modes)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError(f"frame_sampling_modes must be a nonempty list of distinct modes from {supported_modes}")
    common["frame_sampling_modes"] = modes

    count = demo_frame_count(common)
    ktv = {"dinov2_model": DINO_MODEL, "batch_size": 32, "max_candidates": None, **config.get("ktv", {})}
    maximum = ktv["max_candidates"]
    if maximum is not None and (type(maximum) is not int or maximum < count):
        raise ValueError(f"ktv.max_candidates must be null or an integer >= {count}")
    if type(ktv["batch_size"]) is not int or ktv["batch_size"] < 1:
        raise ValueError("ktv.batch_size must be a positive integer")
    model = ktv["dinov2_model"]
    if model != DINO_MODEL:
        model = Path(model).expanduser().resolve()
        if not (model / "config.json").is_file():
            raise ValueError(f"DINOv2 must be {DINO_MODEL} or a local snapshot directory: {model}")
        model = str(model)
    common["ktv"] = {**ktv, "dinov2_model": model, "revision": DINO_REVISION if model == DINO_MODEL else None}
    return common, groups


def select_ktv_frames(trajectory, count, ktv, encode):
    length = trajectory.length
    candidates = ktv_candidate_indices(length, count, ktv["max_candidates"])
    start = perf_counter()
    interior = candidates[1:-1]
    features = encode(lambda indices: trajectory.read_view(SELECTION_VIEW, indices), interior)
    encoded_at = perf_counter()
    indices, supplements = ktv_kmeans_indices(features, candidates, count)
    return {
        "frame_indices": indices,
        "sampling": {
            "method": "ktv_dino_kmeans",
            "camera": SELECTION_VIEW,
            "candidate_count": len(candidates),
            "fixed_frame_indices": [int(candidates[0]), int(candidates[-1])],
            "cluster_candidate_count": len(interior),
            "cluster_frame_budget": count - 2,
            "candidate_pool": "uniform_capped" if len(candidates) < length else "full",
            "max_candidates": ktv["max_candidates"],
            "feature_extraction_seconds": encoded_at - start,
            "preprocessing_seconds": perf_counter() - start,
            "kmeans_seed": 0,
            "supplemented_indices": supplements,
            "supplement_rule": SUPPLEMENT_RULE if supplements else None,
        },
    }


def prepare(config_path, run_dir):
    common, groups = load_config(config_path)
    settings = common["ktv"]
    encode = DinoFeatures(settings)
    count = demo_frame_count(common)

    def select(trajectory):
        specs = {}
        for mode in common["frame_sampling_modes"]:
            if mode == "ktv_dino_kmeans":
                specs[mode] = select_ktv_frames(trajectory, count, settings, encode)
            else:
                specs[mode] = uniform_sampling(trajectory.length, count, mode)
        return specs

    prepare_protocols(common, groups, run_dir, select)


def write_results(run_dir, protocols):
    from report_new_demo_ablation import expected_model_keys  # noqa: PLC0415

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
    if demo_source(common) == "robomemarena":
        raise ValueError("For RoboMemArena tasks, preflight the protocols and use the RoboMemArena evaluation benchmark")
    modes = common.get("frame_sampling_modes", MODES)
    protocols = list(condition_protocols(manifest, digest, modes))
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
                write_json(preflight_path, check_demonstrations(run_dir, modes, common["task_evaluation_order"]))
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
    evaluate = commands.add_parser("run", help="Run all prepared LIBERO conditions")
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
