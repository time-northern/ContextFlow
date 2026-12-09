
"""Run and monitor the eight pre-registered conditions on one GPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from prepare_new_demo_ablation import GROUPS, MODES, TASK_ORDER, jsonl, read_json, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def tasks_in_suite(protocol, suite):
    return [
        task_id for task_id in protocol["task_evaluation_order"]
        if any(task["task_index"] == task_id and task["suite"] == suite for task in protocol["tasks"])
    ]


def validate_records(records, protocol, task_ids, historical=False):
    expected = [(task, index) for task in task_ids for index in protocol["initial_state_indices"]]
    actual = [(row["task_id"], row["initial_state_index"]) for row in records]
    if actual != expected:
        raise ValueError("Rollout journal is incomplete, duplicated or out of protocol order")
    for row in records:
        task_id = str(row["task_id"])
        if (
            row["demonstration_group"] != protocol["demonstration_group"]
            or row["sampling_mode"] != protocol["frame_sampling_mode"]
            or row["demo_episode_id"] != protocol["demonstrations"][task_id]["episode_id"]
            or (
                protocol.get("audit_loaded_demo_episode")
                and (
                    type(row.get("loaded_demo_episode_id")) is not int
                    or row["loaded_demo_episode_id"] != row["demo_episode_id"]
                )
            )
            or type(row["success"]) is not bool
            or (not historical and (type(row["replans"]) is not int or row["replans"] < 1))
        ):
            raise ValueError(f"Invalid rollout record for task {task_id}, state {row['initial_state_index']}")
        if not historical and protocol.get("model_rng_mode", "paired") == "paired":
            if (
                row["replans"] != len(row["replan_model_keys"])
                or len(row["rollout_model_key"]) != 2
                or any(len(key) != 2 for key in row["replan_model_keys"])
            ):
                raise ValueError(f"Invalid model RNG for task {task_id}, state {row['initial_state_index']}")


def validate_demos(server_log, protocol, preflight, task_ids):
    loaded = {}
    for line in server_log.read_text().splitlines():
        if "LOCKED_DEMO " in line:
            demo = json.loads(line.split("LOCKED_DEMO ", 1)[1])
            loaded[demo["task_id"]] = demo
    for task_id in task_ids:
        expected = protocol["demonstrations"][str(task_id)]
        actual = loaded[task_id]
        if (
            any(actual[key] != expected[key] for key in ("episode_id", "total_frames", "frame_indices", "views"))
            or actual.get("sampling") != expected.get("sampling")
            or any(actual[key] != preflight[str(task_id)][key] for key in ("states_sha256", "actions_sha256"))
            or actual["states_shape"] != [128, 8]
            or actual["actions_shape"] != [128, 7]
        ):
            raise ValueError(f"Live dataset differs from the lock for task {task_id}")
    return {str(task_id): loaded[task_id] for task_id in task_ids}


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def client_command(folder, attempt, protocol, suite, port, videos):
    command = [
        "examples/libero/.venv/bin/python", "-u", "examples/libero/main_incontext.py",
        "--host", "127.0.0.1", "--port", str(port), "--task-suite-name", suite,
        "--num-trials-per-task", str(protocol["trials_per_task"]), "--seed", str(protocol["seed"]),
        "--rollout-protocol", str(folder / "protocol.json"),
        "--rollout-results-path", str(attempt / f"{suite}-rollouts.jsonl"),
        "--results-out-path", str(attempt / f"{suite}.json"),
        "--video-out-path", str(videos / folder.parent.name / folder.name / attempt.name / suite),
    ]
    if protocol.get("select_protocol_tasks"):
        command.append("--unseen-only" if protocol["unseen_only"] else "--no-unseen-only")
    return command


def server_command(protocol, port, protocol_path):
    return [
        ".venv/bin/python", "-u", "scripts/serve_policy.py", "--host", "127.0.0.1", "--port", str(port),
        "policy:checkpoint", "--policy.inference-dtype", protocol["checkpoint_load_dtype"],
        "--policy.local-files-only", "--policy.config", "ContextFlow",
        "--policy.dir", str(Path("checkpoints") / protocol["checkpoint"]),
        "--policy.demo-protocol", str(protocol_path),
    ]


def evaluate_suite(folder, attempt, protocol, suite, server, port, videos, preflight, audit=None):
    journal = attempt / f"{suite}-rollouts.jsonl"
    aggregate = attempt / f"{suite}.json"
    command = client_command(folder, attempt, protocol, suite, port, videos)
    print(f"{now()} {folder.parent.name}/{folder.name} {suite} {attempt.name}: started", flush=True)
    write_json(attempt / f"{suite}-command.json", command)
    with (attempt / f"{suite}.log").open("x") as log:
        client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        (attempt / f"{suite}-client.pid").write_text(f"{client.pid}\n")
        progress_time = time.monotonic()
        last_size = 0
        try:
            while client.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server exited with status {server.returncode}")
                size = journal.stat().st_size if journal.exists() else 0
                if size != last_size:
                    last_size = size
                    progress_time = time.monotonic()
                if time.monotonic() - progress_time > 600:
                    raise TimeoutError(f"{suite} made no rollout progress in 10 minutes")
                time.sleep(2)
            if client.returncode:
                raise RuntimeError(f"{suite} client exited with status {client.returncode}")
        finally:
            stop(client)
            write_json(attempt / f"{suite}-exit-status.json", {"returncode": client.returncode})
    records = jsonl(journal)
    task_ids = tasks_in_suite(protocol, suite)
    validate_records(records, protocol, task_ids)
    validate_demos(attempt / "server.log", protocol, preflight, task_ids)
    if read_json(aggregate)["summary"]["total_successes"] != sum(row["success"] for row in records):
        raise ValueError("Client's aggregate disagrees with rollout journal")
    if audit is not None:
        audit(records, task_ids, journal.parent)
    accepted_dir = attempt if protocol.get("model_rng_mode") == "continuous" else folder
    write_json(accepted_dir / f"{suite}-accepted.json", {
        "attempt": attempt.name, "journal": journal.name, "accepted_at_utc": now(),
    })
    print(f"{now()} {folder.parent.name}/{folder.name} {suite}: accepted {len(records)} rollouts", flush=True)


def run_condition(folder, port, videos, preflight, manifest_hash, audit=None, *, task_order=TASK_ORDER):
    from smoke_new_demo_ablation import wait_for_server

    protocol = read_json(folder / "protocol.json")
    if (
        protocol["demonstration_group"] != folder.parent.name
        or protocol["frame_sampling_mode"] != folder.name
        or protocol["demonstration_manifest_sha256"] != manifest_hash
        or protocol["task_evaluation_order"] != list(task_order)
        or protocol["JAX_DEFAULT_MATMUL_PRECISION"] != os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
    ):
        raise ValueError(f"Condition protocol/settings mismatch: {folder}")

    continuous = protocol.get("model_rng_mode") == "continuous"

    def pending_suites(directory):
        return [suite for suite in protocol["suite_order"] if not (directory / f"{suite}-accepted.json").exists()]

    accepted_dir = folder
    if continuous:
        accepted_dir = next((
            path.parent for path in sorted(folder.glob("attempt-*/status.json"))
            if read_json(path)["status"] == "finished" and not pending_suites(path.parent)
        ), None)

    for _ in range(4):
        pending = pending_suites(accepted_dir) if accepted_dir is not None else protocol["suite_order"]
        if not pending:
            break
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is already in use by a policy server or another process")
        last_attempt = max((int(path.name.split("-")[1]) for path in folder.glob("attempt-*")), default=0)
        attempt = folder / f"attempt-{last_attempt + 1:02d}"
        attempt.mkdir()
        server = None
        spec = folder / "protocol.json"
        if audit is not None:
            write_json(attempt / "protocol.json", protocol)
        command = server_command(protocol, port, spec)
        write_json(attempt / "server-command.json", command)
        began = now()
        status = {"status": "finished", "started_at_utc": began}
        try:
            with (attempt / "server.log").open("x") as log:
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                (attempt / "server.pid").write_text(f"{server.pid}\n")
                print(f"{began} {folder.parent.name}/{folder.name}: server PID {server.pid}", flush=True)
                wait_for_server(server, port)
                for suite in pending:
                    evaluate_suite(folder, attempt, protocol, suite, server, port, videos, preflight, audit)
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server exited with status {server.returncode}")
        except (OSError, RuntimeError, ValueError, KeyError, KeyboardInterrupt) as exc:
            status.update(status="infrastructure error", reason=repr(exc))
            print(f"{now()} {attempt}: {exc!r}", flush=True)
            if isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            stop(server)
            status["ended_at_utc"] = now()
            status["server_returncode"] = server.returncode if server is not None else None
            write_json(attempt / "status.json", status)
        if continuous and status["status"] == "finished":
            accepted_dir = attempt
    if accepted_dir is None or pending_suites(accepted_dir):
        raise RuntimeError(f"{folder} has unfinished suites after four attempts")

    records = []
    for suite in protocol["suite_order"]:
        accepted = read_json(accepted_dir / f"{suite}-accepted.json")
        if continuous and accepted["attempt"] != accepted_dir.name:
            raise ValueError("Continuous RNG requires both suites from the same attempt")
        records.extend(jsonl(folder / accepted["attempt"] / accepted["journal"]))
    validate_records(records, protocol, list(task_order))
    temp = folder / "rollouts.tmp"
    with temp.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row) + "\n")
    temp.replace(folder / "rollouts.jsonl")
    if not (folder / "completed.json").exists():
        completed = {
            "ended_at_utc": now(),
            "valid_rollouts": len(records),
            "successes_by_task": dict(Counter(row["task_id"] for row in records if row["success"])),
        }
        if continuous:
            completed["attempt"] = accepted_dir.name
        write_json(folder / "completed.json", completed)
    print(f"{now()} {folder.parent.name}/{folder.name}: verified {len(records)} valid rollouts", flush=True)


def main(run_dir, port):
    smoke = read_json(run_dir / "smoke/checks.json")
    if not smoke["live_rng"]["successor_actions_identical"] or len(smoke["simulation_rollouts"]) != 4:
        raise ValueError("Live smoke checks are incomplete")
    all_preflight = read_json(run_dir / "smoke/all-demo-loads.json")
    manifest_hash = hashlib.sha256((run_dir / "demonstrations.json").read_bytes()).hexdigest()
    videos = Path("output/reproduction") / run_dir.name
    for group in GROUPS:
        for mode in MODES:
            run_condition(run_dir / group / mode, port, videos, all_preflight[f"{group}/{mode}"], manifest_hash)
    subprocess.run([".venv/bin/python", "scripts/reproduction/report_new_demo_ablation.py", str(run_dir)], check=True)
    print(f"{now()} all eight formal conditions complete", flush=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, default=8177)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    with (args.run_dir / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.run_dir / "driver.pid").write_text(f"{os.getpid()}\n")
        main(args.run_dir, args.port)
