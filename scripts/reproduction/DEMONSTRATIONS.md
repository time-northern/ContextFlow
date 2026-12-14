# Local LIBERO demonstrations

| Source | JSON example | Local root | Task and demonstration IDs |
| --- | --- | --- | --- |
| LIBERO | [libero_demo.example.json](libero_demo.example.json) | `lerobot_home` is the directory containing `physical-intelligence/libero` | `tasks[].task_index` is the global LeRobot task index from `meta/tasks.jsonl`. `A`, `B` and optional `C` contain LeRobot episode IDs. |

Set `demo_frame_count` to `8` or `16` in the example JSON. The default is 8. Omitting
`demo_source` selects LIBERO, including for older protocols. The frame budget is
the number of unique time points; each camera contributes one image per time
point. The numeric prompt independently samples 128 state/action pairs and
repeats the final pair when a trajectory is shorter.

## Prepare and preflight

Run from the ContextFlow repository root with the model Python environment
active. Copy and edit the LIBERO example JSON, then use a new output directory.

```bash
PYTHONPATH=src python scripts/reproduction/prepare_demo_protocol.py /path/to/demo-config.json /tmp/demo-protocol
PYTHONPATH=src python scripts/reproduction/verify_new_demo_preflight.py /tmp/demo-protocol
```

Each group gets a `full_uniform/protocol.json`. The manifest and condition
protocols capture episode identity, source SHA-256, aligned indices, and a
digest of each sampled view. Preflight reads the condition through the policy
demonstration loader and checks numeric prompt shapes and hashes. Its report
is `all-demo-loads.json` under the run directory.

## Closed-loop evaluation

Pass the selected condition protocol to `scripts/serve_policy.py` using
`policy:checkpoint --policy.config ContextFlow --policy.dir <checkpoint-step> --policy.demo-protocol <condition-protocol.json>`.
