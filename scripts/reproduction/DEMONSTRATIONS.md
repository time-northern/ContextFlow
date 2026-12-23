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

## VICTR retrieval experiment

This experiment uses the ContextFlow checkpoint and the episode already selected
by a `full_uniform` protocol. It indexes overlapping windows within that episode
and retrieves one window per action replan. The external view at the start of
each window is its DINOv2 ViT-B/14 CLS key. The selected window supplies the
original aligned camera views, states and actions through ContextFlow's existing
input transforms. Compact retrieval uses 10 consecutive steps (1 second at the
LIBERO dataset's 10 Hz rate) and four uniformly sampled RGB frames per camera.
The default `--policy.victr-prompt-mode compact-compressed` feeds the 10 real
state/action steps to their trained Perceiver compressors, yielding 32 latent
tokens per numeric modality with zero temporal padding. The image compressor
also retains its 32 learned queries per view.

For the direct-projection ablation, use the same 10-step bank with
`--policy.victr-prompt-mode compact` to emit 10 state and 10 action tokens.
For the earlier 30-step, 128-position padded and compressed experiment, use
its original bank and `--policy.victr-prompt-mode legacy`. The locked full-demo
protocol supplies the source identity and baseline image budget in all modes.
The reduced input sequence length requires rollout evaluation even when
the original trained compressors are used.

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
  build "$DEMO_PROTOCOL" "$RUN/bank" --chunk-frames 10 --stride 5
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

### Local IC-VFE setup for ContextFlow tasks 25, 28 and 35

On this host, source `scripts/reproduction/vfe_env.sh` to select the separate
VFE Python environment, pinned LIBERO-100 checkpoint, Hugging Face cache and
raw reference data under the persistent ContextFlow storage.

The three Object/Spatial tasks are outside the official LIBERO-100 task
manifest. The local runtime uses task IDs 125, 128 and 135, respectively, and
raw HDF5 reference demonstrations with the exact ContextFlow task instructions.
The preparation script checks the locked LeRobot episode actions against the
HDF5 demos and uses a matching reference when available. Otherwise it uses the
shortest raw demo of that same task. Reference selection and the source
checksums are recorded in `$VFE_WORK/runtime/reference-audit.json`.
This local reference set defines the ContextFlow inference protocol using
the checkpoint released with Table III.

To prepare the runtime data from the existing locked protocols (one-time):

```bash
cd /root/ContextFlow-victr
source scripts/reproduction/vfe_env.sh
RUN=logs/reproduction/victr_vision_followup_20261220
"$VFE_PYTHON" scripts/reproduction/prepare_victr_vfe.py \
  --protocol "$RUN/task-25/locked/A/full_uniform/protocol.json" \
  --protocol "$RUN/task-28/locked/A/full_uniform/protocol.json" \
  --protocol "$RUN/task-35/locked/A/full_uniform/protocol.json" \
  --raw-root "$VFE_WORK/datasets" --output "$VFE_WORK/runtime"
```

Start the local service after all Gemma weights are cached, in a GPU allocation:

```bash
cd /root/ContextFlow-victr
bash scripts/reproduction/serve_victr_vfe.sh --device cuda
```

Source `scripts/reproduction/vfe_env.sh` in the policy-server terminal and add
these options to the previously used checkpoint arguments. Use the bank for
the matching task under `$VFE_BANK_ROOT/task-25`, `task-28` or `task-35`.
The environment now points to the prepared 10-step banks. Task 36 also has a
10-step vision-only bank under `$VFE_BANK_ROOT/task-36`. The earlier 30-step
banks remain available under `$VFE_WORK/retrieval-banks`.

```bash
--policy.victr-bank "$VFE_BANK_ROOT/task-25" \
--policy.victr-prompt-mode compact-compressed \
--policy.victr-metric vision-value \
--policy.victr-dino-snapshot "$VFE_DINO_SNAPSHOT" \
--policy.victr-vfe-port 8765 \
--policy.victr-vfe-task-map "$VFE_TASK_MAP"
```

The local service loads the official LIBERO IC-VFE checkpoint and uses the
official 104-slot, two-camera, 9-dimensional proprioception runtime. It caches
reference tokens on demand. The policy-server and VFE processes use separate
Python environments.
