"""Lock the middle-60% frame ablation against each group's archived baseline."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from prepare_new_demo_ablation import (
    DATASET, FRAME_COUNT, REPRO, TASK_ORDER, describe_demo, episode_source,
    jsonl, read_json, verify_candidate, write_json,
)
from run_new_demo_ablation import tasks_in_suite, validate_records

MODE = "middle_60_uniform"
ALL_GROUPS = ("A", "B", "C")
EPISODES = {
    "A": (1629, 1285, 874, 1039),
    "B": (1437, 1307, 1249, 1161),
    "C": (1278, 1280, 821, 814),
}
MANIFEST = "middle_60_uniform-demonstrations.json"
SMOKE_DIR = "middle_60_uniform-smoke"
COMMON_KEYS = (
    "checkpoint", "checkpoint_load_dtype", "dataset_commit", "JAX_DEFAULT_MATMUL_PRECISION",
    "dataset_local_files_only", "model_config", "model_rng_seed", "seed", "suite_order",
    "tasks", "task_evaluation_order", "initial_state_indices", "trials_per_task", "expected_valid_rollouts",
)
CLIENT_DEFAULTS = {
    "replan_steps": 5, "num_steps_wait": 10, "resize_size": 224,
    "max_steps": {"libero_spatial": 220, "libero_object": 280},
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_json(path, content):
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Existing lock differs from verified inputs: {path}")
    else:
        write_json(path, content)
        path.chmod(0o444)


def validate_historical_client(directory, protocol, suite, records):
    task_labels = {task["task_index"]: task["task"] for task in protocol["tasks"]}
    client_log = (directory / f"{suite}.log").read_text()
    expected = [(task_labels[row["task_id"]], row["initial_state_index"] + 1, row["success"]) for row in records]
    logged = re.findall(r"Task: ([^\n]+)\nINFO:root:Starting episode (\d+)\.\.\.\s*INFO:root:Success: (True|False)", client_log)
    if "Caught exception:" in client_log or [(task, int(index), success == "True") for task, index, success in logged] != expected:
        raise ValueError(f"Historical journal disagrees with client log: {directory}, {suite}")
    for row in records:
        task = task_labels[row["task_id"]].replace(" ", "_")
        suffix = "success" if row["success"] else "failure"
        video = Path(row["video"])
        if video.name != f"rollout_{task}_ep{row['initial_state_index']:03d}_{suffix}.mp4" or not video.stat().st_size:
            raise ValueError(f"Missing or mismatched historical video: {video}")


def verify_baseline(run_dir, group, protocol):
    folder = run_dir / group / "full_uniform"
    historical = group == "C"
    records = jsonl(folder / "rollouts.jsonl")
    validate_records(records, protocol, TASK_ORDER, historical=historical)
    rows = []
    for suite in protocol["suite_order"]:
        acceptance = read_json(folder / f"{suite}-accepted.json")
        attempt = folder / acceptance["attempt"]
        suite_rows = jsonl(attempt / acceptance["journal"])
        validate_records(suite_rows, protocol, tasks_in_suite(protocol, suite), historical=historical)
        rows.extend(suite_rows)
        if historical:
            validate_historical_client(attempt, protocol, suite, suite_rows)
            continue
        command = read_json(attempt / f"{suite}-command.json")
        if command[command.index("--seed") + 1] != str(protocol["seed"]):
            raise ValueError(f"Historical client seed mismatch: {attempt}")
        if "Caught exception:" in (attempt / f"{suite}.log").read_text():
            raise ValueError(f"Historical client recorded an exception: {attempt}")
        command = read_json(attempt / "server-command.json")
        if command[command.index("--policy.inference-dtype") + 1] != protocol["checkpoint_load_dtype"]:
            raise ValueError(f"Historical server precision mismatch: {attempt}")
    if records != rows:
        raise ValueError(f"Baseline accepted and consolidated journals differ: {folder}")
    attempt = folder / "attempt-01"
    server_log = (attempt / "server.log").read_text()
    checkpoint = (Path("checkpoints") / protocol["checkpoint"]).resolve()
    if f"Restoring checkpoint from {checkpoint}/params" not in server_log:
        raise ValueError(f"Historical checkpoint mismatch: {attempt}")
    if historical:
        checked = read_json(attempt / "verification.json")
        for path, digest in checked["shared_inputs_sha256"].items():
            if path == "examples/libero/main_incontext.py":
                content = subprocess.check_output(["git", "show", f"{protocol['repository_commit']}:{path}"])
                actual = hashlib.sha256(content).hexdigest()
            else:
                actual = sha256(Path(path))
            if actual != digest:
                raise ValueError(f"Historical C input mismatch: {path}")
        episodes = [(int(task), int(ep)) for task, ep in re.findall(r"\(index=(\d+)\), demo episode\(s\): \[(\d+)\]", server_log)]
        if episodes != list(zip(TASK_ORDER, EPISODES[group], strict=True)):
            raise ValueError("Historical C server demonstration order differs from the protocol")
        if checked["total_episodes"] != len(records) or checked["total_successes"] != sum(row["success"] for row in records):
            raise ValueError("Historical C verification and journals disagree")


def prepare(run_dir):
    storage = read_json(Path("logs/storage/dataset-download-verification.json"))
    dataset_info = read_json(DATASET / "meta/info.json")
    recorded = {entry["path"]: entry for entry in storage["files"]}
    historical_runtime = read_json(run_dir / "checkpoint-and-runtime-verification.json")
    versions = {name: version(name) for name in historical_runtime["versions"]}
    if versions != historical_runtime["versions"]:
        raise ValueError(f"Server dependencies differ from the A/B baseline: {versions}")
    for state in read_json(run_dir / "initial-states.json").values():
        if sha256(Path(state["initial_states_file"])) != state["initial_states_file_sha256"]:
            raise ValueError(f"Initial-state asset differs from the baseline: {state['initial_states_file']}")

    manifest_groups, protocols = {}, {}
    for group in ALL_GROUPS:
        baseline_path = run_dir / group / "full_uniform" / "protocol.json"
        baseline = read_json(baseline_path)
        verify_baseline(run_dir, group, baseline)
        if (
            not storage["verified"] or storage["revision"] != baseline["dataset_commit"]
            or (REPRO / "dataset-revision.txt").read_text().strip() != baseline["dataset_commit"]
            or not storage["all_download_metadata_revisions_match"]
            or baseline["task_evaluation_order"] != list(TASK_ORDER)
            or baseline["seed"] != 7 or baseline["model_rng_seed"] != 0
            or baseline["initial_state_indices"] != list(range(50))
            or baseline["JAX_DEFAULT_MATMUL_PRECISION"] != os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
        ):
            raise ValueError(f"Unverified baseline settings: {baseline_path}")
        protocol = {key: baseline[key] for key in COMMON_KEYS}
        # C's values are the defaults and suite limits in its hash-verified client.
        protocol.update({key: baseline.get(key, default) for key, default in CLIENT_DEFAULTS.items()})
        protocol.update(
            status="locked before evaluation", demonstration_group=group, frame_sampling_mode=MODE,
            model_rng_mode="continuous" if group == "C" else "paired",
            model_rng_rule=baseline.get("model_rng_rule", "JAX key(0), split once per inference on one server."),
            baseline_protocol="../full_uniform/protocol.json", baseline_protocol_sha256=sha256(baseline_path),
            baseline_rollouts_sha256=sha256(baseline_path.with_name("rollouts.jsonl")),
            demonstration_manifest=f"../../{MANIFEST}",
            server_port=8000 if group == "C" else 8177,
        )
        if group == "C":
            protocol["historical_client_commit"] = baseline["repository_commit"]
            protocol["configuration_notes"] = [
                "Replan interval, wait, resize, and step limits recovered from the hash-verified historical client.",
                "Continuous model noise advances with inference count. The historical baseline has no per-rollout model keys or initial-state hashes.",
                "Historical startup used port 8000, one server and two sequential suite clients. This run binds the server to loopback.",
            ]
        demos = {}
        for task, episode in zip(TASK_ORDER, EPISODES[group], strict=True):
            previous = baseline["demonstrations"][str(task)]
            length = previous["total_frames"]
            if previous["episode_id"] != episode or previous["frame_indices"] != np.linspace(0, length - 1, FRAME_COUNT, dtype=int).tolist():
                raise ValueError(f"Baseline demonstration mismatch: group {group}, task {task}")
            trim = length // 5
            indices = np.linspace(trim, length - 1 - trim, num=FRAME_COUNT, dtype=int).tolist()
            if len(set(indices)) != FRAME_COUNT:
                raise ValueError(f"Repeated frame indices: group {group}, task {task}")
            source = episode_source(dataset_info, episode)
            prior = recorded[str(source.relative_to(DATASET))]
            verify_candidate(source, baseline["dataset_commit"], recorded, episode, task, length)
            demo = describe_demo(task, episode, length, source, prior["download_etag"],
                                 {"full_uniform": previous["frame_indices"], MODE: indices})
            if "views" in previous and (
                previous["views"] != demo["sampling"]["full_uniform"]["views"]
                or previous["source_sha256"] != demo["source_sha256"]
            ):
                raise ValueError(f"Dataset pixels differ from baseline: group {group}, task {task}")
            demos[str(task)] = demo
        manifest_groups[group] = demos
        protocols[group] = protocol

    checkpoint_manifest = REPRO / "checkpoint-manifest.sha256.json"
    checkpoint_files = read_json(checkpoint_manifest)
    for checkpoint in {protocol["checkpoint"] for protocol in protocols.values()}:
        for entry in checkpoint_files:
            path = Path("checkpoints") / checkpoint / entry["path"]
            if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                raise ValueError(f"Checkpoint differs from the baseline: {path}")
    manifest = {
        "sampling_rule": "trim = T // 5; np.linspace(trim, T - 1 - trim, num=8, dtype=int).tolist()",
        "checkpoint_manifest_sha256": sha256(checkpoint_manifest),
        "checkpoint_files_verified": len(checkpoint_files),
        "server_versions": versions,
        "groups": manifest_groups,
    }
    manifest_path = run_dir / MANIFEST
    lock_json(manifest_path, manifest)
    for group, protocol in protocols.items():
        protocol["demonstration_manifest_sha256"] = sha256(manifest_path)
        protocol["demonstrations"] = {
            task: {
                **{key: demo[key] for key in ("episode_id", "total_frames", "source_sha256")},
                **demo["sampling"][MODE],
            }
            for task, demo in manifest_groups[group].items()
        }
        folder = run_dir / group / MODE
        folder.mkdir(exist_ok=True)
        lock_json(folder / "protocol.json", protocol)
        print(f"Locked {group}/{MODE}: " + ", ".join(
            f"task{task} ep{demo['episode_id']} T={demo['total_frames']} {demo['frame_indices']}"
            for task, demo in protocol["demonstrations"].items()), flush=True)
    return manifest
