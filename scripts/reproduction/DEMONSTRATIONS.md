# Local demonstration sources

| Source | JSON example | Local root | Task and demonstration IDs |
| --- | --- | --- | --- |
| LIBERO | [libero_demo.example.json](libero_demo.example.json) | `lerobot_home` is the directory containing `physical-intelligence/libero` | `tasks[].task_index` is the global LeRobot task index from `meta/tasks.jsonl`. `A`, `B` and optional `C` contain LeRobot episode IDs. |
| RoboMemArena | [robomemarena_demo.example.json](robomemarena_demo.example.json) | `robomemarena_root` contains the released category directories or the task directories directly | `tasks[].task_id` is the official 1–26 BDDL task ID. Each group gives the trajectory filename's `seed` and the HDF5 subgroup number `demo_id`. |

Set `demo_frame_count` to `8` or `16` in either JSON. The default is 8. Omitting
`demo_source` selects LIBERO, including for older protocols. The frame budget is
the number of unique time points; each camera contributes one image per time
point. The numeric prompt independently samples 128 state/action pairs and
repeats the final pair when a trajectory is shorter.

## RoboMemArena layout and schema

When your connection allows it, download `full_trajectory` for the tasks you
plan to evaluate from the [official ModelScope release](https://modelscope.cn/profile/haodong123).
Keep the category and task folders, for example
`<robomemarena_root>/Multi-Object_Sequence/1_cookies_tomato_basket_dataset/full_trajectory/cookies_tomato_basket_full_seed100_task1.hdf5`.
The loader checks both the task-directory prefix and the filename's task suffix
when resolving a seed. Set `demo_id` to the number in `data/demo_N` inside the
file. For offline comparison with the authors' `keyframe_indices`, also download
the corresponding task's `subtask_data`. Sampling reads the full trajectory. [Upstream dataset layout](https://github.com/OpenHelix-Team/RoboMemArena#dataset-structure)

Install `h5py` in the ContextFlow Python environment if it is missing. The loader
expects the upstream observation/action fields under `data/demo_N` and checks
that their leading time dimension agrees. It reads `obs/agentview_rgb` as the
external view and `obs/eye_in_hand_rgb` as the wrist view, both in stored RGB
orientation. Each view is indexed by the same zero-based frame list. It
concatenates the six `obs/ee_states` and two `obs/gripper_states` components
for the 8-D model state and reads the 7-D end-effector `actions` as float32.
The 7-D `obs/joint_states` is validated separately. The file seed is recorded as
`episode_id` for the policy, and the protocol also records the subgroup and
relative file path. The public conversion code documents the schema for
`subtask_data`. Verify these fields and the stored camera orientation with your
downloaded `full_trajectory` files during preflight. [Upstream HDF5 conversion code](https://github.com/OpenHelix-Team/RoboMemArena/blob/main/RoboMemArena_dataset_builder.py)

## Prepare and preflight

Run from the ContextFlow repository root with the model Python environment
active. Copy and edit either example JSON, then use a new output directory.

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
`ktv_demo_ablation.py prepare` in the preparation command. For LIBERO, use
[ktv_demo_ablation.example.json](ktv_demo_ablation.example.json), which also sets
checkpoint and rollout options. For RoboMemArena, use
[robomemarena_demo.example.json](robomemarena_demo.example.json) and run the same
preflight command. The KTV preparation writes paired `full_uniform` and
`ktv_dino_kmeans` protocols. LIBERO still includes `half_uniform`.

KTV extracts DINOv2 features from the external view and uses K-means to select
`demo_frame_count` frames. The first and last frames compete for the same slots
as all other candidates. Each occupied cluster contributes its nearest member.
An empty cluster uses the unused frame closest to its centroid in feature space.
Both views share the selected time indices. The uniform and KTV protocols use the
same frame budget. The default KTV candidate pool covers the full trajectory.
You can set `ktv.max_candidates` to cap the pool at or above the frame budget,
and `ktv.dinov2_model` to reuse a local snapshot. Setup and the LIBERO runner
are described in the [KTV ablation guide](../../examples/libero/LIBERO_README.md#paired-demonstration-frame-ablation).
For RoboMemArena, use the prepared protocol with the closed-loop entry below.

## Closed-loop evaluation

Pass the selected condition protocol to `scripts/serve_policy.py` using
`policy:checkpoint --policy.config ContextFlow --policy.dir <checkpoint-step> --policy.demo-protocol <condition-protocol.json>`.
For RoboMemArena closed-loop evaluation, use the upstream
`evaluation_benchmark/scripts/run_all_tasks1_26.py` with the RoboMemArena
environment and BDDL definitions. Supply a ContextFlow adapter via
`--adapter-spec /path/to/adapter.py:build_adapter`. The adapter subclasses the upstream
`BasePolicyAdapter` and implements `reset()` and `infer_actions(obs, prompt, resize_size)` and returns action
chunks of shape `[horizon, 7]`. Forward the official task ID as ContextFlow's
`task_index` with `split="test"`, and adapt the live RGB observations, robot
state and language prompt to the ContextFlow policy input. The adapter receives
the prompt but needs its own task ID mapping. For a single task, set
`--task-start N --task-end N` and pass its ID to the adapter via
`--adapter-kwargs`. For a sweep, map the official prompts to task IDs in the
adapter and use a protocol covering the selected tasks. [Upstream evaluation guide](https://github.com/OpenHelix-Team/RoboMemArena/blob/main/evaluation_benchmark/docs/evaluate_your_model.md)
