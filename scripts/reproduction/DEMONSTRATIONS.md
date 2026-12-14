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

## KTV frame selection

On `experiments/ktv-dino-kmeans`, replace `prepare_demo_protocol.py` with
`ktv_demo_ablation.py prepare` in the preparation command. Use
[ktv_demo_ablation.example.json](ktv_demo_ablation.example.json), which also sets
checkpoint and rollout options. The preparation writes protocols for
the configured modes, which default to full uniform, half uniform, and KTV.

KTV extracts DINOv2 features from the external view and uses K-means to select
`demo_frame_count` frames. The first and last frames compete for the same slots
as all other candidates. Each occupied cluster contributes its nearest member.
An empty cluster uses the unused frame closest to its centroid in feature space.
Both views share the selected time indices. The uniform and KTV protocols use the
same frame budget. The default KTV candidate pool covers the full trajectory.
You can set `ktv.max_candidates` to cap the pool at or above the frame budget,
and `ktv.dinov2_model` to reuse a local snapshot. Setup and the LIBERO runner
are described in the [KTV ablation guide](../../examples/libero/LIBERO_README.md#paired-demonstration-frame-ablation).

## Closed-loop evaluation

Pass the selected condition protocol to `scripts/serve_policy.py` using
`policy:checkpoint --policy.config ContextFlow --policy.dir <checkpoint-step> --policy.demo-protocol <condition-protocol.json>`.
