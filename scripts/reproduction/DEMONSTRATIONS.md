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
the corresponding task's `subtask_data`. Uniform sampling reads the full
trajectory. [Upstream dataset layout](https://github.com/OpenHelix-Team/RoboMemArena#dataset-structure)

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

## Closed-loop evaluation

Pass the selected condition protocol to `scripts/serve_policy.py` using
`policy:checkpoint --policy.config ContextFlow --policy.dir <checkpoint-step> --policy.demo-protocol <condition-protocol.json>`.
For RoboMemArena closed-loop evaluation, use the upstream
`evaluation_benchmark/scripts/run_all_tasks1_26.py` with the RoboMemArena
environment and BDDL definitions. Supply a ContextFlow adapter via
`--adapter-spec /path/to/adapter.py:build_adapter`. The adapter implements
`reset()` and `infer_actions(obs, prompt, resize_size)` and returns action
chunks of shape `[horizon, 7]`. Forward the official task ID as ContextFlow's
`task_index` with `split="test"`, and adapt the live RGB observations, robot
state and language prompt to the ContextFlow policy input. The adapter receives
the prompt but needs its own task ID mapping. For a single task, set
`--task-start N --task-end N` and pass its ID to the adapter via
`--adapter-kwargs`. For a sweep, map the official prompts to task IDs in the
adapter and use a protocol covering the selected tasks. [Upstream evaluation guide](https://github.com/OpenHelix-Team/RoboMemArena/blob/main/evaluation_benchmark/docs/evaluate_your_model.md)

## VICTR retrieval experiment

This experiment uses the ContextFlow checkpoint and the episode already selected
by a `full_uniform` protocol. It indexes overlapping windows within that episode
and retrieves one window per action replan. The external view at the start of
each window is its DINOv2 ViT-B/14 CLS key. The selected window supplies the
original aligned camera views, states and actions through ContextFlow's existing
input transforms. A short state/action window is padded to the checkpoint's
input length with its final pair.

Use the [ContextFlow policy and simulator environments](../../examples/libero/LIBERO_README.md).
Use absolute data paths in the demonstration config when moving between worktrees.
Pick a fresh run directory, then build a bank from the corresponding fixed
baseline. The DINOv2 weights are fetched at the pinned revision on first use.
For offline systems, pass `--dino-snapshot /path/to/snapshot` before the subcommand
and `--policy.victr-dino-snapshot /path/to/snapshot` to the policy server.

```bash
export LEROBOT_HOME=/path/to/datasets
export RUN="$PWD/logs/reproduction/victr_trial"
PYTHONPATH=src .venv/bin/python scripts/reproduction/prepare_demo_protocol.py \
  /path/to/libero-demo-config.json "$RUN/locked"
export DEMO_PROTOCOL="$RUN/locked/A/full_uniform/protocol.json"
PYTHONPATH=src .venv/bin/python scripts/reproduction/victr_retrieval.py --device cuda \
  build "$DEMO_PROTOCOL" "$RUN/bank" --chunk-frames 30 --stride 5
PYTHONPATH=src .venv/bin/python scripts/reproduction/victr_retrieval.py \
  lock-libero "$DEMO_PROTOCOL" "$RUN/rollout.json" --trials 1 --seed 7 --model-seed 7
```

To query the bank without loading the policy, replace 36 with the task ID in
your protocol and run:

```bash
PYTHONPATH=src .venv/bin/python scripts/reproduction/victr_retrieval.py \
  query "$DEMO_PROTOCOL" "$RUN/bank" 36 observation.png
```

Use separate tmux panes for the server and client. For the fixed baseline,
omit the VICTR options from the server command and use separate logs, journals
and video directories. Use the same rollout lock and checkpoint in both runs.

```bash
JAX_DEFAULT_MATMUL_PRECISION=float32 .venv/bin/python -u scripts/serve_policy.py \
  --host 127.0.0.1 --port 8000 policy:checkpoint \
  --policy.config ContextFlow --policy.dir /path/to/checkpoint-step \
  --policy.local-files-only --policy.inference-dtype float32 \
  --policy.demo-protocol "$DEMO_PROTOCOL" --policy.victr-bank "$RUN/bank" \
  --policy.victr-metric vision --policy.victr-device cpu 2>&1 | tee "$RUN/vision-server.log"
```

```bash
PYTHONPATH=src examples/libero/.venv/bin/python -u examples/libero/main_incontext.py \
  --host 127.0.0.1 --port 8000 --task-suite-name libero_spatial \
  --num-trials-per-task 1 --seed 7 --rollout-protocol "$RUN/rollout.json" \
  --rollout-results-path "$RUN/vision-rollouts.jsonl" \
  --results-out-path "$RUN/vision-results.json" --video-out-path "$RUN/vision-videos"
```

Set the suite and trial count to match the rollout lock. The server logs each
selected episode, window, image indices and score as `VICTR_RETRIEVAL`.
The bank also supports RoboMemArena protocols with the RoboMemArena client
described above.

### Add the IC-VFE progress signal

The vision+value mode uses the upstream LIBERO IC-VFE service over loopback.
Follow the [pinned LIBERO-100 release guide](https://github.com/ai4ce/VICTR/blob/c3ffe2771ba2969a4dd6f7950a99990d497d0ce6/libero100/README.md)
to prepare its reference demonstrations, install its separate VFE environment,
download the `vfe` checkpoint via `libero100/download.py vfe`, and get access to
the two Gemma backbones. Start the upstream service from that checkout:

```bash
python scripts/serve_vfe_progress.py --host 127.0.0.1 --port 8765 \
  --checkpoint libero100/local/checkpoints/vfe/checkpoint_step_30000.pt \
  --data-split-config libero100/local/vfe_data_splits.json \
  --vfe-config libero100/vfe_presets.json
```

Supply a JSON object mapping ContextFlow task IDs (keys) to official IC-VFE task
IDs (integer values) for the **same tasks**, using the instructions in the locked
protocol and the upstream `libero100/task_split.json`. Use tasks present in both
datasets. The task-36 LIBERO Spatial example above is for vision-only use.
Start the ContextFlow server with `--policy.victr-metric vision-value
--policy.victr-vfe-port 8765 --policy.victr-vfe-task-map /path/to/task-map.json`.
The matching LIBERO client supplies the two original query views and seven
joint plus two gripper positions. Candidate progress is `start / (T - 1)`.
The server sums separately standardized visual and progress distances, with
equal weights by default. [Official VICTR code](https://github.com/ai4ce/VICTR/tree/42b658852bd159d6c933f81a768e0692db8db035)
