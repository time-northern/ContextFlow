"""Lock, smoke-test, and run the five frame schedules for each new demonstration group."""
import argparse
from collections import Counter
import dataclasses
import fcntl
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess

import numpy as np

from prepare_middle_60_ablation import COMMON_KEYS, EPISODES, MODE, lock_json, sha256
from prepare_new_demo_ablation import (
    DATASET, FRAME_COUNT, IMAGE_SAMPLING_SEED, MODES, REPRO, TASK_ORDER,
    describe_demo, episode_source, frame_indices, jsonl, read_json, rng,
    verify_candidate, write_json,
)
from report_new_demo_ablation import expected_model_keys
from run_new_demo_ablation import (
    interrupted, now, run_condition, server_command, stop, validate_demos, validate_records,
)
from smoke_new_demo_ablation import inference_smoke, wait_for_server
from verify_new_demo_preflight import digest

HISTORY = REPRO / "frame_ablation_new_demos_20261130"
RUN = REPRO / "frame_ablation_de_20261201"
ARCHIVE = Path("output/reproduction") / HISTORY.name
VIDEOS = ARCHIVE
GROUPS = ("D", "E")
ALL_MODES = (*MODES, MODE)
SEED = 20261201
REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
SETTINGS = {
    "checkpoint": "ContextFlow/ContextFlow_run1/19999",
    "dataset_commit": REVISION, "checkpoint_load_dtype": "float32",
    "JAX_DEFAULT_MATMUL_PRECISION": "float32", "seed": 7, "model_rng_seed": 0,
    "task_evaluation_order": list(TASK_ORDER), "initial_state_indices": list(range(50)),
    "trials_per_task": 50, "expected_valid_rollouts": 200,
    "suite_order": ["libero_spatial", "libero_object"], "dataset_local_files_only": True,
    "replan_steps": 5, "num_steps_wait": 10, "resize_size": 224,
    "max_steps": {"libero_spatial": 220, "libero_object": 280},
}
COORDINATES = [(task, index) for task in TASK_ORDER for index in range(50)]


def verify_runtime(baseline):
    from openpi.training import config

    historical = read_json(HISTORY / "checkpoint-and-runtime-verification.json")
    versions = {name: version(name) for name in historical["versions"]}
    actual_model = dataclasses.asdict(config.get_config("ContextFlow").model)
    if (
        versions != historical["versions"]
        or any(actual_model[key] != value for key, value in baseline["model_config"].items())
        or actual_model["dtype"] != "bfloat16"
        or os.environ.get("JAX_DEFAULT_MATMUL_PRECISION") != "float32"
    ):
        raise ValueError("Current versions, precision, or model config differ from the A/B protocol")
    manifest = REPRO / "checkpoint-manifest.sha256.json"
    matches = []
    for entry in read_json(manifest):
        path = Path("checkpoints") / baseline["checkpoint"] / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Checkpoint differs from the historical hash: {path}")
        matches.append({"path": entry["path"], "bytes": entry["bytes"], "sha256": entry["sha256"]})
    if len(matches) != historical["checkpoint_files_matched"]:
        raise ValueError("Checkpoint manifest file count differs from the historical verification")
    states_path = HISTORY / "initial-states.json"
    states = read_json(states_path)
    if set(states) != set(map(str, TASK_ORDER)):
        raise ValueError("Initial-state manifest task set differs from the protocol")
    for task, state in states.items():
        if (
            sha256(Path(state["initial_states_file"])) != state["initial_states_file_sha256"]
            or len(state["initial_state_indices_0_to_49_sha256"]) != 50
        ):
            raise ValueError(f"Initial-state asset differs from the lock for task {task}")
    verification = {
        "checkpoint": baseline["checkpoint"], "checkpoint_manifest_sha256": sha256(manifest),
        "checkpoint_files": matches, "server_versions": versions,
        "server_python": platform.python_version(),
        "initial_states_sha256": sha256(states_path), "model_config": baseline["model_config"],
        "JAX_DEFAULT_MATMUL_PRECISION": os.environ["JAX_DEFAULT_MATMUL_PRECISION"],
    }
    lock_json(RUN / "checkpoint-and-runtime-verification.json", verification)
    lock_json(RUN / "initial-states.json", states)
    return verification


def prepare():
    baseline = read_json(HISTORY / "A/full_uniform/protocol.json")
    other = read_json(HISTORY / "B/full_uniform/protocol.json")
    if (
        any(baseline[key] != value for key, value in SETTINGS.items())
        or any(baseline[key] != other[key] for key in (*COMMON_KEYS, *SETTINGS))
    ):
        raise ValueError("A/B baselines differ from the requested protocol")
    runtime = verify_runtime(baseline)
    storage = read_json(Path("logs/storage/dataset-download-verification.json"))
    if (
        storage["revision"] != REVISION or not storage["verified"]
        or (REPRO / "dataset-revision.txt").read_text().strip() != REVISION
        or not storage["all_download_metadata_revisions_match"]
    ):
        raise ValueError("Installed LIBERO source differs from the pinned revision")

    info = read_json(DATASET / "meta/info.json")
    titles = {row["task_index"]: row["task"] for row in jsonl(DATASET / "meta/tasks.jsonl")}
    recorded = {row["path"]: row for row in storage["files"]}
    episodes = sorted(jsonl(DATASET / "meta/episodes.jsonl"), key=lambda row: row["episode_index"])
    groups = {group: {} for group in GROUPS}
    pools = {}
    old = {group: dict(zip(TASK_ORDER, ids, strict=True)) for group, ids in EPISODES.items()}
    for group, demos in old.items():
        old_protocol = HISTORY / group / "full_uniform/protocol.json"
        if old_protocol.exists():
            old_spec = read_json(old_protocol)
            for task, episode in demos.items():
                if old_spec["demonstrations"][str(task)]["episode_id"] != episode:
                    logging.warning("Historical exclusion differs from requested ID: %s task %s", group, task)
        else:
            logging.warning("Historical baseline unavailable for exclusion check: %s", old_protocol)
    for task in TASK_ORDER:
        exclusions = {old[group][task]: group for group in old}
        eligible, excluded = {}, []
        for row in episodes:
            if titles[task] not in row["tasks"]:
                continue
            episode, length = row["episode_index"], row["length"]
            half, trim = length // 2, length // 5
            source = episode_source(info, episode)
            entry = recorded[str(source.relative_to(DATASET))]
            verify_candidate(source, REVISION, recorded, episode, task, length)
            item = {
                "episode_id": episode, "total_frames": length, "source": str(source),
                "pinned_source_sha256": entry["download_etag"],
            }
            if episode in exclusions:
                excluded.append({**item, "reason": "historical demonstration", "group": exclusions[episode]})
            elif min(half, length - half, length - 2 * trim) < FRAME_COUNT:
                excluded.append({**item, "reason": "sampling interval has fewer than 8 frames"})
            else:
                eligible[episode] = item
        if {entry["episode_id"] for entry in excluded if "group" in entry} != set(exclusions):
            raise ValueError(f"Historical exclusions do not all belong to task {task}")
        seed = [SEED, task]
        picks = rng(*seed).choice(list(eligible), len(GROUPS), replace=False).tolist()
        pools[str(task)] = {
            "seed_sequence": seed, "eligible_episodes": list(eligible.values()),
            "excluded_episodes": excluded, "selected_episodes_in_draw_order": picks,
        }
        for group, episode in zip(GROUPS, picks, strict=True):
            item = eligible[episode]
            length = item["total_frames"]
            sampling = frame_indices(task, episode, length)
            trim = length // 5
            sampling[MODE] = np.linspace(trim, length - 1 - trim, num=8, dtype=int).tolist()
            if any(len(set(indices)) != 8 for indices in sampling.values()):
                raise ValueError(f"Sampling duplicated a frame at task {task}, episode {episode}")
            demo = describe_demo(task, episode, length, Path(item["source"]), item["pinned_source_sha256"], sampling)
            demo["full_random_seed_sequence"] = [IMAGE_SAMPLING_SEED, task, episode]
            groups[group][str(task)] = demo
            print(f"{group} task {task}: episode {episode}, {length} frames, {len(eligible)} candidates", flush=True)
    manifest = {
        "dataset_commit": REVISION, "task_evaluation_order": list(TASK_ORDER),
        "draw_order": list(GROUPS), "demo_selection_seed": SEED,
        "demo_selection_rule": "PCG64 SeedSequence([seed, task_id]); sorted candidates; no replacement.",
        "image_sampling_seed": IMAGE_SAMPLING_SEED,
        "image_sampling_rule": "PCG64 SeedSequence([seed, task_id, episode_id]); sorted unique random frames. Uniform uses inclusive np.linspace with dtype=int.",
        "task_candidates": pools, "groups": groups,
        "checkpoint_manifest_sha256": runtime["checkpoint_manifest_sha256"],
        "initial_states_sha256": sha256(RUN / "initial-states.json"),
    }
    path = RUN / "demonstrations.json"
    lock_json(path, manifest)
    common = {key: baseline[key] for key in COMMON_KEYS}
    for group, demos in groups.items():
        for mode in ALL_MODES:
            folder = RUN / group / mode
            folder.mkdir(parents=True, exist_ok=True)
            lock_json(folder / "protocol.json", {
                **common, **SETTINGS, "status": "locked before evaluation",
                "demonstration_group": group, "frame_sampling_mode": mode,
                "demonstration_manifest": "../../demonstrations.json",
                "demonstration_manifest_sha256": sha256(path),
                "checkpoint_manifest_sha256": manifest["checkpoint_manifest_sha256"],
                "initial_states_manifest": "../../initial-states.json",
                "initial_states_sha256": manifest["initial_states_sha256"],
                "model_rng_mode": "paired", "model_rng_rule": baseline["model_rng_rule"],
                "demonstrations": {
                    task: {
                        **{key: demo[key] for key in ("episode_id", "total_frames", "source_sha256")},
                        **demo["sampling"][mode],
                    }
                    for task, demo in demos.items()
                },
            })
    return manifest


def preflight(manifest):
    from openpi.training.custom_dataset import CustomLeRobotDataset

    episodes = sorted(demo["episode_id"] for demos in manifest["groups"].values() for demo in demos.values())
    data = CustomLeRobotDataset(
        "physical-intelligence/libero", episodes=episodes, local_files_only=True,
        delta_timestamps={"actions": [i / 10 for i in range(50)]},
        num_sample_frames=8, num_sample_actions=128, random_select=True,
    )
    available = data.task_to_episode.copy()
    checks = {}
    for group in GROUPS:
        reference = {}
        for mode in ALL_MODES:
            protocol = read_json(RUN / group / mode / "protocol.json")
            specs = {int(task): demo for task, demo in protocol["demonstrations"].items()}
            data.task_to_episode = available.copy()
            data.lock_policy_demonstrations(specs)
            loaded = {}
            for task in TASK_ORDER:
                actual = data.load_incontext_demonstration(-1, task)
                spec = specs[task]
                states, actions = actual["dem_prompt_states"], actual["dem_prompt_actions"]
                state_action = (digest(states), digest(actions))
                if (
                    actual["selected_episode"].tolist() != [spec["episode_id"]]
                    or list(states.shape) != [128, 8] or list(actions.shape) != [128, 7]
                    or reference.setdefault(task, state_action) != state_action
                ):
                    raise ValueError(f"Unexpected numeric inputs for {group}/{mode}, task {task}")
                # The loader verifies actual row indices and hashes both decoded views against the lock.
                loaded[str(task)] = {
                    **{key: spec[key] for key in ("episode_id", "total_frames", "frame_indices", "views")},
                    "states_shape": list(states.shape), "actions_shape": list(actions.shape),
                    "states_sha256": state_action[0], "actions_sha256": state_action[1],
                }
            checks[f"{group}/{mode}"] = loaded
    lock_json(RUN / "smoke/all-demo-loads.json", checks)
    print(f"{now()} loader preflight passed for {len(checks)} conditions", flush=True)
    return checks


def verify_rows(records, keys, states, references=()):
    counts = Counter()
    for row in records:
        task, index = coordinate = row["task_id"], row["initial_state_index"]
        rollout_key, replan_keys = keys[coordinate]
        state = states[str(task)]["initial_state_indices_0_to_49_sha256"][index]
        if (
            row["initial_state_sha256"] != state or row["rollout_model_key"] != rollout_key
            or row["replan_model_keys"] != replan_keys[:row["replans"]]
            or not 1 <= row["replans"] <= len(replan_keys)
        ):
            raise ValueError(f"State or model key formula audit failed at {coordinate}")
        counts["rollouts_verified_against_state_asset_and_key_formula"] += 1
        counts["replans_verified_against_key_formula"] += row["replans"]
        for label, reference in references:
            prior = reference[coordinate]
            common = min(row["replans"], prior["replans"])
            if (
                prior["initial_state_sha256"] != state or prior["rollout_model_key"] != rollout_key
                or prior["replan_model_keys"] != replan_keys[:prior["replans"]]
                or prior["replan_model_keys"][:common] != row["replan_model_keys"][:common]
            ):
                raise ValueError(f"State or model key mismatch with {label} at {coordinate}")
            counts[f"{label}_matched_rollouts"] += 1
            counts[f"{label}_matched_common_replans"] += common
            counts[f"{label}_formula_verified_unshared_replans"] += abs(row["replans"] - prior["replans"])
    return dict(counts)


def smoke_group(group, port, checks, keys, states):
    root = RUN / "smoke" / group
    root.mkdir(parents=True, exist_ok=True)
    folder = RUN / group / "full_uniform"
    protocol_path = folder / "protocol.json"
    accepted = root / "accepted.json"
    if accepted.exists():
        value = read_json(accepted)
        if value["protocol_sha256"] != sha256(protocol_path) or not value["successor_keys_identical"]:
            raise ValueError(f"Smoke does not match the locked protocol: {group}")
        return
    attempt = root / f"attempt-{len(list(root.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    protocol = read_json(protocol_path)
    suite, task = ("libero_spatial", 35) if group == "D" else ("libero_object", 28)
    command = server_command(protocol, port, protocol_path)
    write_json(attempt / "server-command.json", command)
    write_json(attempt / "protocol.json", protocol)
    server = None
    status = {"status": "finished", "started_at_utc": now()}
    try:
        with (attempt / "server.log").open("x") as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            (attempt / "server.pid").write_text(f"{server.pid}\n")
            wait_for_server(server, port)
            if group == "D":
                write_json(attempt / "default-and-explicit-rng.json", inference_smoke(protocol, port))
            records = {}
            for label, limit in (("short", 1), ("long", 3)):
                spec = attempt / f"{label}-protocol.json"
                smoke_protocol = {
                    **protocol, "status": "smoke only", "initial_state_indices": [0, 1],
                    "trials_per_task": 2, "task_evaluation_order": [task], "expected_valid_rollouts": 2,
                    "smoke_first_rollout_replan_limit": limit,
                }
                write_json(spec, smoke_protocol)
                journal = attempt / f"{label}-rollouts.jsonl"
                command = [
                    "examples/libero/.venv/bin/python", "-u", "examples/libero/main_incontext.py",
                    "--host", "127.0.0.1", "--port", str(port), "--task-suite-name", suite,
                    "--unseen-task-index", "0", "--num-trials-per-task", "2", "--seed", "7",
                    "--rollout-protocol", str(spec), "--rollout-results-path", str(journal),
                    "--results-out-path", str(attempt / f"{label}.json"),
                    "--video-out-path", str(ARCHIVE / "smoke-videos" / group / attempt.name / label),
                ]
                write_json(attempt / f"{label}-command.json", command)
                with (attempt / f"{label}-client.log").open("x") as log:
                    client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    (attempt / f"{label}-client.pid").write_text(f"{client.pid}\n")
                    try:
                        if client.wait(timeout=240):
                            raise RuntimeError(f"{group} {label} smoke client exited with {client.returncode}")
                    finally:
                        stop(client)
                        write_json(attempt / f"{label}-exit-status.json", {"returncode": client.returncode})
                records[label] = jsonl(journal)
                validate_records(records[label], smoke_protocol, [task])
                verify_rows(records[label], keys, states)
                if records[label][0]["replans"] != limit:
                    raise ValueError(f"{group} {label} smoke predecessor did not consume {limit} replans")
            short, long = records["short"][1], records["long"][1]
            if short["replan_model_keys"][0] != long["replan_model_keys"][0]:
                raise ValueError(f"The successor's first JAX key differs in {group} smoke")
            validate_demos(attempt / "server.log", protocol, checks[f"{group}/full_uniform"], [task])
            lock_json(accepted, {
                "attempt": attempt.name, "protocol_sha256": sha256(protocol_path),
                "simulation_rollouts": 4, "task_id": task, "predecessor_replans": [1, 3],
                "successor_initial_state_index": 1, "successor_keys_identical": True,
                "successor_first_key": short["replan_model_keys"][0],
            })
    except BaseException as exc:
        status.update(status="infrastructure error", reason=repr(exc))
        raise
    finally:
        stop(server)
        status.update(ended_at_utc=now(), server_returncode=server.returncode if server is not None else None)
        write_json(attempt / "status.json", status)
    print(f"{now()} {group} simulation smoke passed (4 rollouts)", flush=True)


def audit_for(folder, keys, states):
    def audit(records, task_ids, attempt):
        audit_counts = verify_rows(records, keys, states)
        protocol = read_json(folder / "protocol.json")
        labels = {entry["task_index"]: entry["task"].replace(" ", "_") for entry in protocol["tasks"]}
        suite = next(entry["suite"] for entry in protocol["tasks"] if entry["task_index"] == task_ids[0])
        video_dir = VIDEOS / folder.parent.name / folder.name / attempt.name / suite
        for row in records:
            label = labels[row["task_id"]]
            index = row["initial_state_index"]
            outcome = "success" if row["success"] else "failure"
            video = video_dir / f"rollout_{label}_ep{index:03d}_{outcome}.mp4"
            if not video.stat().st_size:
                raise ValueError(f"Missing or empty video: {video}")
        write_json(attempt / f"{suite}-validation.json", audit_counts)
    return audit


def main(port):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
    manifest_path = RUN / "demonstrations.json"
    manifest = prepare()
    smoke = RUN / "smoke"
    smoke.mkdir(exist_ok=True)
    preflight_path = smoke / "all-demo-loads.json"
    checks = read_json(preflight_path) if preflight_path.exists() else preflight(manifest)
    if set(checks) != {f"{group}/{mode}" for group in GROUPS for mode in ALL_MODES}:
        raise ValueError("Incomplete demonstration load preflight")
    states = read_json(RUN / "initial-states.json")
    keys = expected_model_keys(COORDINATES, 56)
    for group in GROUPS:
        smoke_group(group, port, checks, keys, states)
    for group in GROUPS:
        for mode in ALL_MODES:
            folder = RUN / group / mode
            run_condition(folder, port, VIDEOS, checks[f"{group}/{mode}"], sha256(manifest_path),
                          audit_for(folder, keys, states))
    lock_json(RUN / "formal-complete.json", {"conditions": 10, "rollouts": 2000})
    print(f"{now()} D/E formal evaluation completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8177)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, interrupted)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / "driver.pid").write_text(f"{os.getpid()}\n")
        main(args.port)
