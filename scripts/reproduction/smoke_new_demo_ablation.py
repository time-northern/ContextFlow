
"""Check the live ContextFlow server's explicit RNG path and run small LIBERO evaluations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from openpi_client import websocket_client_policy
from websockets.sync.client import connect

from prepare_new_demo_ablation import write_json


def wait_for_server(server, port):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        code = server.poll()
        if code is not None:
            raise RuntimeError(f"Policy server exited with status {code}")
        try:
            with connect(f"ws://127.0.0.1:{port}", open_timeout=2, close_timeout=2) as ws:
                ws.recv(timeout=2)
            return
        except (OSError, TimeoutError):
            time.sleep(1)
    raise TimeoutError("Policy server not ready after 600 seconds")


def inference_smoke(protocol, port):
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    task_id = 36
    prompt = next(task["task"] for task in protocol["tasks"] if task["task_index"] == task_id)
    observation = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": prompt,
        "task_index": task_id,
        "split": "test",
    }

    def infer(initial_state_index, replan_index):
        response = client.infer({
            **observation,
            "rollout_rng": {
                "base_seed": 0,
                "initial_state_index": initial_state_index,
                "replan_index": replan_index,
            },
        })
        actions = response["actions"]
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("Smoke server returned invalid actions")
        return response

    first_prefix = [infer(0, 0)]
    after_short = infer(1, 0)
    second_prefix = [infer(0, index) for index in range(3)]
    default_response = client.infer(observation)
    after_long = infer(1, 0)
    if set(default_response) != {"actions"}:
        raise ValueError("Default inference altered its response schema")

    def keys(response):
        return {name: value.tolist() for name, value in response["rollout_rng"].items()}

    if keys(after_short) != keys(after_long) or not np.array_equal(after_short["actions"], after_long["actions"]):
        raise ValueError("Successor first inference changed after varying the predecessor's inference count")
    if keys(first_prefix[0]) != keys(second_prefix[0]):
        raise ValueError("Predecessor first inference was not reproducible")
    if len({tuple(keys(response)["sample_key"]) for response in second_prefix + [after_long]}) != 4:
        raise ValueError("Distinct rollout/replan coordinates used the same sample key")
    return {
        "task_id": task_id,
        "short_predecessor": [keys(response) for response in first_prefix],
        "long_predecessor": [keys(response) for response in second_prefix],
        "successor_initial_state_index": 1,
        "successor_after_short": keys(after_short),
        "successor_after_long": keys(after_long),
        "successor_actions_identical": True,
        "default_inference_response_keys": sorted(default_response),
    }


def main(output, port):
    smoke_dir = output / "smoke"
    protocol = json.loads((smoke_dir / "protocol.json").read_text())
    server_pid = int((smoke_dir / "server.pid").read_text())

    class Server:
        @staticmethod
        def poll():
            os.kill(server_pid, 0)
            return None

    wait_for_server(Server(), port)
    checks = {"live_rng": inference_smoke(protocol, port)}
    print("Live RNG test passed", flush=True)
    protocol.update({"status": "smoke only", "initial_state_indices": [0], "trials_per_task": 1, "expected_valid_rollouts": 4})
    spec = smoke_dir / "rollout_protocol.json"
    write_json(spec, protocol)
    checks["simulation_rollouts"] = []
    for suite in protocol["suite_order"]:
        journal = smoke_dir / f"{suite}-rollouts.jsonl"
        command = [
            "examples/libero/.venv/bin/python", "-u", "examples/libero/main_incontext.py",
            "--host", "127.0.0.1", "--port", str(port), "--task-suite-name", suite,
            "--num-trials-per-task", "1", "--seed", str(protocol["seed"]),
            "--rollout-protocol", str(spec), "--rollout-results-path", str(journal),
            "--results-out-path", str(smoke_dir / f"{suite}.json"),
            "--video-out-path", str(smoke_dir / "videos" / suite),
        ]
        with (smoke_dir / f"{suite}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        checks["simulation_rollouts"].extend(json.loads(line) for line in journal.read_text().splitlines())
    if [record["task_id"] for record in checks["simulation_rollouts"]] != protocol["task_evaluation_order"]:
        raise ValueError("Simulation smoke task order mismatch")
    if any(not record["replans"] for record in checks["simulation_rollouts"]):
        raise ValueError("Smoke simulation did not query the policy")
    write_json(smoke_dir / "checks.json", checks)
    print("Smoke simulation passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    main(args.output, args.port)
