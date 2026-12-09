# LIBERO: Training and Evaluating the In-Context Models

Complete the [repository installation](../../README.md#installation) first. Run the commands below from the repository root to train and evaluate **ContextFlow** on LIBERO.

## 1. Environments

Two Python environments are involved:

- the **repo environment** (Python 3.11, managed by `uv`) — training and the policy server.
- the **LIBERO client environment** (Python 3.8) — runs the simulator and the evaluation clients.

Create the client environment:

```bash
# Create virtual environment
uv venv --python 3.8 examples/libero/.venv
uv pip install --python examples/libero/.venv/bin/python \
    -r examples/libero/requirements.txt -r third_party/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install --python examples/libero/.venv/bin/python \
    -e packages/openpi-client -e third_party/libero
```

Alternatively, with Docker:

```bash
# Grant access to the X11 server:
sudo xhost +local:docker
export SERVER_ARGS="--env LIBERO"
docker compose -f examples/libero/compose.yml up --build
```

## 2. Required Artifacts

| Artifact | Where to get it | Needed for |
| --- | --- | --- |
| LIBERO dataset (`physical-intelligence/libero`) | auto-downloaded from HuggingFace on first use | training and evaluation |
| Checkpoints | Google Drive (see [root README](../../README.md#in-context-model-checkpoints-google-drive)) | evaluation |

Follow the [checkpoint download instructions](../../README.md#in-context-model-checkpoints-google-drive) to evaluate released weights, then skip to evaluation below.

Before starting the evaluation client, ensure the dataset is available under `$LEROBOT_HOME/physical-intelligence/libero` (`LEROBOT_HOME` defaults to `~/.cache/huggingface/lerobot`). If the simulator runs on a separate machine, place the dataset's `meta/` directory at that location on the client machine.

### Paired demonstration frame ablation

Copy [the example configuration](../../scripts/reproduction/ktv_demo_ablation.example.json) and fill in `checkpoint` (the checkpoint step directory), `lerobot_home` (the parent of `physical-intelligence/libero`), and each task's `A` and `B` (distinct `episode_index` values for that task). Add `C` with a third distinct episode to every task for a three-demonstration experiment. `task_index` is the global ID in `meta/tasks.jsonl`. The example uses `libero_spatial` task 36. Set `demo_frame_count` to 8 (the default) or 16 per view. Add task entries to evaluate more tasks. Paths are relative to the repository root or absolute. For seen tasks, set `unseen_only` to `false`.

Use the two environments above and install the additional selector dependency in the repo environment. The repo environment already provides PyTorch, TorchVision, Transformers and PyArrow. `prepare` downloads the pinned `facebook/dinov2-large` weights on first use. Set `ktv.dinov2_model` to a local snapshot directory with `config.json` and safetensors weights for offline use. The selector uses frozen weights and needs no training.

```bash
uv pip install --python .venv/bin/python 'scikit-learn==1.6.1'
mkdir -p logs/reproduction
cp scripts/reproduction/ktv_demo_ablation.example.json logs/reproduction/ktv-config.json
# Fill in the paths and episode IDs in logs/reproduction/ktv-config.json before launching.
tmux new-session -d -s contextflow-ktv '
  set -o pipefail
  export PYTHONPATH="$PWD/src:$PWD/third_party/libero:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  {
    .venv/bin/python -u scripts/reproduction/ktv_demo_ablation.py prepare logs/reproduction/ktv-config.json logs/reproduction/ktv-01 &&
    .venv/bin/python -u scripts/reproduction/ktv_demo_ablation.py run logs/reproduction/ktv-01
  } 2>&1 | tee logs/reproduction/ktv-01.log
'
```

`prepare` writes one `protocol.json` per demonstration group and sampling mode under `ktv-01/`, giving six conditions with A/B or nine with A/B/C. `run` uses a fresh policy server for each condition and evaluates the same initial-state indices, environment seed, and per-rollout model seed. `run <run_dir> --dry-run` prints all server/client command sets after preparation. To resume an already prepared run, use `run <run_dir>` with the same environment. The driver retains accepted suites and their logs. Select a new run directory and tmux session for a new experiment. Use `--port` to choose another port when needed.

- `full_uniform` uses ContextFlow's original integer `linspace` over the full episode. It remains the default for ordinary evaluation.
- `half_uniform` takes the configured number of samples from `[0, length // 2)`. For odd lengths the first half rounds down. Preparation fails with group, task, episode and available frame count if that half has fewer frames than the configured budget.
- `ktv_dino_kmeans` reserves the first and last frames within the configured budget. It uses the DINOv2 global feature of each interior candidate from the external `image` camera. K-means fills the remaining slots using seed 0, k-means++ and 10 initializations. Each occupied cluster contributes the member nearest its centroid, with the earlier candidate winning a tie. If there are fewer representatives than remaining slots, each additional frame maximizes its minimum temporal distance to the selected frames, including the two endpoints, with the earlier interior candidate winning a tie. The selected original indices are sorted and shared by both cameras. The manifests and policy logs record any added indices, candidate count, camera, and elapsed preprocessing time. The first feature-extraction time includes model loading. Setting `ktv.max_candidates` optionally enables a uniform candidate cap, logged as `uniform_capped` when it takes effect. [KTV feature extraction](https://github.com/hktk07/KTV/blob/main/keyframe_select_new.py), [KTV clustering](https://github.com/hktk07/KTV/blob/main/cluster_keyframe_and_order.py)

Monitor `tail -f logs/reproduction/ktv-01.log`. Each condition saves its protocol, commands, attempt logs, loaded frame audit, and `rollouts.jsonl`. `comparison.json` contains success rates by sampling strategy and demonstration group and is written after all conditions pass validation, including cross-condition checks of initial-state hashes and verification of rollout and replan RNG keys against the locked seed.

## 3. Training

Train with the config name and an experiment name (checkpoints go to `./checkpoints/<config>/<exp-name>/<step>/`):

```bash
uv run scripts/compute_norm_stats.py --config-name ContextFlow
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py ContextFlow \
    --exp-name=my_run
```

- Config name: `ContextFlow`.
- ContextFlow trains for 20k steps with `batch_size=32`, starting from the π₀ base checkpoint (auto-downloaded from S3).
- Training excludes the eight held-out tasks (`remove_task_list=LIBERO_UNSEEN_TASKS` in the config).
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` lets JAX use 90% of GPU memory (default 75%). Multi-GPU: run under `CUDA_VISIBLE_DEVICES=0,1` (data-parallel sharding is automatic across visible devices).

## 4. Evaluation

Evaluation is server/client: the policy server runs in the repo environment on a GPU, the LIBERO simulator client in the Python 3.8 environment.

**Terminal 1 — policy server** (float32 recommended for in-context models):

```bash
export JAX_DEFAULT_MATMUL_PRECISION=float32
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.inference_dtype=float32 \
    --policy.config=ContextFlow \
    --policy.dir=checkpoints/ContextFlow/ContextFlow_run1/19999
```

For your own trained model, use `checkpoints/ContextFlow/my_run/19999` instead.

**Terminal 2 — evaluate unseen Spatial and Object tasks:**

```bash
export MUJOCO_GL=egl
export PYTHONPATH="$PWD/src:$PWD/third_party/libero:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
for suite in libero_spatial libero_object; do
    uv run --no-project --python examples/libero/.venv/bin/python python \
        examples/libero/main_incontext.py \
        --task-suite-name "$suite" --num-trials-per-task 50 \
        --results-out-path "logs/eval_results/unseen/${suite}.json" \
        --video-out-path "output/libero_incontext/videos/unseen/${suite}"
done
```

Results are written as JSON to `logs/eval_results/` (override with `--results-out-path`). Read `summary.unseen_success_rate` for the unseen success rate, expressed as a fraction between 0 and 1. For repeated evaluations, use separate `--results-out-path` and `--video-out-path` locations for each run.

## 5. Troubleshooting

See the [root README troubleshooting table](../../README.md#troubleshooting). The most common LIBERO-specific pitfalls: missing `MUJOCO_GL=egl` (black renders / EGL crashes), and running in-context inference without `float32` precision.
