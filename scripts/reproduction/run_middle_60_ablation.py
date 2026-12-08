"""Run and verify only the three middle-60% conditions."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess

import numpy as np
from openpi_client import websocket_client_policy

from prepare_middle_60_ablation import ALL_GROUPS, MANIFEST, MODE, SMOKE_DIR, prepare, sha256
from prepare_new_demo_ablation import TASK_ORDER, jsonl, read_json, write_json
from run_new_demo_ablation import interrupted, now, run_condition, server_command, stop, validate_demos
from smoke_new_demo_ablation import wait_for_server
from verify_new_demo_preflight import digest


def baseline_rows(run_dir, group):
    return {
        (row["task_id"], row["initial_state_index"]): row
        for row in jsonl(run_dir / group / "full_uniform" / "rollouts.jsonl")
    }


def baseline_digests(run_dir, group, manifest):
    if group != "C":
        return read_json(run_dir / "smoke/all-demo-loads.json")[f"{group}/full_uniform"]
    from openpi.training.custom_dataset import CustomLeRobotDataset

    demos = manifest["groups"][group]
    dataset = CustomLeRobotDataset(
        "physical-intelligence/libero",
        episodes=sorted(demo["episode_id"] for demo in demos.values()),
        local_files_only=True,
        delta_timestamps={"actions": [i / 10 for i in range(50)]},
        num_sample_frames=8,
        num_sample_actions=128,
        random_select=True,
    )
    dataset.lock_policy_demonstrations({
        int(task): {
            **{key: demo[key] for key in ("episode_id", "total_frames")},
            **demo["sampling"]["full_uniform"],
        } for task, demo in demos.items()
    })
    checks = {}
    for task in TASK_ORDER:
        data = dataset.load_incontext_demonstration(-1, task)
        checks[str(task)] = {
            "states_sha256": digest(data["dem_prompt_states"]),
            "actions_sha256": digest(data["dem_prompt_actions"]),
        }
    return checks


def smoke_group(run_dir, group, manifest):
    folder = run_dir / group / MODE
    spec = folder / "protocol.json"
    protocol = read_json(spec)
    smoke = run_dir / SMOKE_DIR / group
    smoke.mkdir(parents=True, exist_ok=True)
    accepted = smoke / "accepted.json"
    if accepted.exists():
        check = read_json(accepted)
        if check["protocol_sha256"] != sha256(spec):
            raise ValueError(f"Smoke approval does not match {spec}")
        return check["live_demos"]

    attempt = smoke / f"attempt-{len(list(smoke.glob('attempt-*'))) + 1:02d}"
    attempt.mkdir()
    port = protocol["server_port"]
    command = server_command(protocol, port, spec)
    write_json(attempt / "server-command.json", command)
    write_json(attempt / "protocol.json", protocol)
    status = {"status": "finished", "started_at_utc": now()}
    server = None
    try:
        print(f"{now()} {group}: smoke loading all four demonstrations", flush=True)
        reference = baseline_digests(run_dir, group, manifest)
        with (attempt / "server.log").open("x") as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            (attempt / "server.pid").write_text(f"{server.pid}\n")
            wait_for_server(server, port)
            client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
            rows = baseline_rows(run_dir, group)
            labels = {task["task_index"]: task["task"] for task in protocol["tasks"]}
            observations = []
            for task in TASK_ORDER:
                observation = {
                    "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
                    "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                    "observation/state": np.zeros(8, dtype=np.float32),
                    "prompt": labels[task],
                    "task_index": task,
                    "split": "test",
                }
                paired = protocol["model_rng_mode"] == "paired"
                if paired:
                    observation["rollout_rng"] = {"base_seed": 0, "initial_state_index": 0, "replan_index": 0}
                response = client.infer(observation)
                actions = response["actions"]
                if actions.shape != (50, 7) or not np.isfinite(actions).all():
                    raise ValueError(f"Smoke server returned invalid actions for task {task}")
                check = {"task_id": task, "action_shape": list(actions.shape)}
                if paired:
                    keys = {key: value.tolist() for key, value in response["rollout_rng"].items()}
                    baseline = rows[task, 0]
                    if keys != {"rollout_key": baseline["rollout_model_key"], "sample_key": baseline["replan_model_keys"][0]}:
                        raise ValueError(f"Smoke keys differ from baseline for {group}, task {task}")
                    check["rollout_rng"] = keys
                elif set(response) != {"actions"}:
                    raise ValueError("Continuous RNG inference returned unexpected keys")
                observations.append(check)
            loaded = validate_demos(attempt / "server.log", protocol, reference, TASK_ORDER)
            write_json(attempt / "client-results.json", observations)
            result = {
                "attempt": attempt.name, "accepted_at_utc": now(),
                "protocol_sha256": sha256(spec), "live_demos": loaded,
                "numeric_reference": "historical baseline mode loaded from pinned dataset" if group == "C"
                else "archived full_uniform loader digests",
            }
    except BaseException as exc:
        status.update(status="infrastructure error", reason=repr(exc))
        raise
    finally:
        stop(server)
        status.update(ended_at_utc=now(), server_returncode=server.returncode if server is not None else None)
        write_json(attempt / "status.json", status)
    write_json(accepted, result)
    print(f"{now()} {group}: smoke passed for {len(loaded)} demonstrations", flush=True)
    return loaded


def audit_rollouts(records, protocol, baseline, state_hashes, video_dir):
    labels = {task["task_index"]: task["task"] for task in protocol["tasks"]}
    counts = {"paired_initial_state_hashes": 0, "paired_rollout_keys": 0, "paired_replan_keys": 0}
    for row in records:
        task, index = coordinate = row["task_id"], row["initial_state_index"]
        prior = baseline[coordinate]
        if row["initial_state_sha256"] != state_hashes[str(task)]["initial_state_indices_0_to_49_sha256"][index]:
            raise ValueError(f"Initial-state asset mismatch at {coordinate}")
        suffix = "success" if row["success"] else "failure"
        label = labels[task].replace(" ", "_")
        video_path = video_dir / f"rollout_{label}_ep{index:03d}_{suffix}.mp4"
        if Path(row["video"]) != video_path or not video_path.stat().st_size:
            raise ValueError(f"Missing or mismatched video for {coordinate}: {video_path}")
        if protocol["model_rng_mode"] == "paired":
            common = min(row["replans"], prior["replans"])
            if (
                row["initial_state_sha256"] != prior["initial_state_sha256"]
                or row["rollout_model_key"] != prior["rollout_model_key"]
                or row["replan_model_keys"][:common] != prior["replan_model_keys"][:common]
            ):
                raise ValueError(f"Initial state or paired model key mismatch at {coordinate}")
            counts["paired_initial_state_hashes"] += 1
            counts["paired_rollout_keys"] += 1
            counts["paired_replan_keys"] += common
        elif "rollout_model_key" in row or "replan_model_keys" in row:
            raise ValueError(f"Explicit rollout keys were recorded in the continuous condition at {coordinate}")
    return counts


def main(run_dir):
    manifest = prepare(run_dir)
    preflight = {group: smoke_group(run_dir, group, manifest) for group in ALL_GROUPS}
    state_hashes = read_json(run_dir / "initial-states.json")
    manifest_hash = sha256(run_dir / MANIFEST)
    videos = Path("output/reproduction") / run_dir.name
    for group in ALL_GROUPS:
        folder = run_dir / group / MODE
        protocol = read_json(folder / "protocol.json")
        baseline = baseline_rows(run_dir, group)

        def audit(records, _, attempt):
            suite = state_hashes[str(records[0]["task_id"])]["suite"]
            video_dir = videos / group / MODE / attempt.name / suite
            counts = audit_rollouts(records, protocol, baseline, state_hashes, video_dir)
            write_json(attempt / f"{suite}-pairing-verification.json", counts)

        run_condition(folder, protocol["server_port"], videos, preflight[group], manifest_hash, audit)
    subprocess.run([".venv/bin/python", "scripts/reproduction/report_new_demo_ablation.py", str(run_dir)], check=True)
    print(f"{now()} all three middle-60% conditions and the combined report verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    with (args.run_dir / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.run_dir / f"{MODE}-driver.pid").write_text(f"{os.getpid()}\n")
        main(args.run_dir)
