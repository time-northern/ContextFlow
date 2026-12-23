"""Build a VICTR retrieval bank or probe it with a real RGB observation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from prepare_demo_protocol import open_demo

from openpi.policies import victr_retrieval as victr
from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source
from openpi.training.demo_frame_sampling import sampled_view_metadata
from openpi.training.demo_frame_sampling import validate_locked_frames

LIBERO_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def lock_libero_rollout(protocol: Path, output: Path, trials: int, seed: int, model_seed: int) -> None:
    locked = json.loads(protocol.read_text())
    demo_source(locked)
    if not 1 <= trials <= 50:
        raise ValueError("A LIBERO rollout requires 1 to 50 trials per task")
    if any(not 0 <= value < 2**32 for value in (seed, model_seed)):
        raise ValueError("Rollout seeds must be unsigned 32-bit integers")
    tasks = locked["tasks"]
    suites = {task.get("suite") for task in tasks}
    if not suites or not suites <= LIBERO_MAX_STEPS.keys():
        raise ValueError("Set a valid LIBERO suite for every task in the source demonstration config")
    locked.update(
        select_protocol_tasks=True,
        seed=seed,
        model_rng_seed=model_seed,
        replan_steps=5,
        num_steps_wait=10,
        resize_size=224,
        initial_state_indices=list(range(trials)),
        trials_per_task=trials,
        max_steps={suite: LIBERO_MAX_STEPS[suite] for suite in sorted(suites)},
    )
    with output.open("x") as stream:
        json.dump(locked, stream, indent=2)
        stream.write("\n")


def chunk_starts(length: int, chunk_frames: int, stride: int) -> np.ndarray:
    last = length - chunk_frames
    return np.asarray([*range(0, last, stride), last], dtype=int)


def build(protocol: Path, output: Path, encode, *, chunk_frames: int, stride: int, batch_size: int) -> None:
    locked = json.loads(protocol.read_text())
    count = demo_frame_count(locked)
    if chunk_frames < 1 or stride < 1 or batch_size < 1:
        raise ValueError("Chunk length, stride and batch size must be positive")
    if output.exists():
        raise FileExistsError(output)
    if not locked["demonstrations"]:
        raise ValueError("The demonstration protocol has no tasks")
    source = demo_source(locked)
    manifest = {
        "version": 1,
        "demo_protocol_sha256": victr.file_sha256(protocol),
        "upstream_revision": victr.UPSTREAM_REVISION,
        "encoder": {"model": victr.DINO_MODEL, "revision": victr.DINO_REVISION},
        "demo_source": source,
        "chunk_frames": chunk_frames,
        "stride": stride,
        "tasks": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp_dir:
        stage = Path(temp_dir)
        for task, spec in locked["demonstrations"].items():
            validate_locked_frames(spec, count, victr.VIEWS)
            episode = spec["episode_id"]
            with open_demo(locked, int(task), episode) as (trajectory, source_file, actual_identity):
                if (
                    trajectory.length != spec["total_frames"]
                    or any(spec[key] != value for key, value in actual_identity.items())
                    or victr.file_sha256(source_file) != spec["source_sha256"]
                ):
                    raise ValueError(f"Trajectory identity or checksum differs from the protocol for task {task}")
                length = trajectory.length
                all_indices = np.arange(length)
                states, actions = trajectory.read_states_actions(all_indices)
                images = {view: trajectory.read_view(view, all_indices) for view in victr.VIEWS}
            locked_indices = spec["frame_indices"]
            if (
                sampled_view_metadata({view: images[view][locked_indices] for view in images}, locked_indices)
                != spec["views"]
            ):
                raise ValueError(f"Camera pixels differ from the locked baseline for task {task}")
            if (
                states.shape != (length, 8)
                or actions.shape != (length, 7)
                or not np.isfinite(states).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError(f"Invalid demonstration states or actions for task {task}")
            clip_frames = min(chunk_frames, length)
            starts = chunk_starts(length, clip_frames, stride)
            print(f"Task {task}, episode {episode}: encoding {len(starts)} candidates", flush=True)
            embeddings = np.concatenate(
                [encode(images["image"][starts[i : i + batch_size]]) for i in range(0, len(starts), batch_size)]
            )
            if embeddings.shape != (len(starts), 768) or not np.isfinite(embeddings).all():
                raise ValueError(f"Invalid DINOv2 embeddings for task {task}")
            bank_path = stage / f"task-{int(task)}.npz"
            np.savez_compressed(
                bank_path,
                starts=starts,
                embeddings=embeddings,
                progress=starts.astype(np.float32) / (length - 1),
                states=states,
                actions=actions,
                **images,
            )
            manifest["tasks"][task] = {
                **actual_identity,
                "chunk_frames": clip_frames,
                "candidate_count": len(starts),
                "sha256": victr.file_sha256(bank_path),
            }
            print(f"Task {task}, episode {episode}: indexed {len(starts)} chunks", flush=True)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dino-snapshot", type=Path, help="Local snapshot of the pinned DINOv2 ViT-B/14")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("protocol", type=Path)
    build_parser.add_argument("bank", type=Path)
    build_parser.add_argument("--chunk-frames", type=int, default=victr.DEFAULT_CHUNK_FRAMES)
    build_parser.add_argument("--stride", type=int, default=5)
    build_parser.add_argument("--batch-size", type=int, default=16)
    query = subparsers.add_parser("query")
    query.add_argument("protocol", type=Path)
    query.add_argument("bank", type=Path)
    query.add_argument("task", type=int)
    query.add_argument("rgb", type=Path, help="External view as a PNG or JPEG")
    query.add_argument(
        "--prompt-mode", choices=["compact-compressed", "compact", "legacy"], default="compact-compressed"
    )
    rollout = subparsers.add_parser("lock-libero")
    rollout.add_argument("protocol", type=Path)
    rollout.add_argument("output", type=Path)
    rollout.add_argument("--trials", type=int, default=1)
    rollout.add_argument("--seed", type=int, default=7)
    rollout.add_argument("--model-seed", type=int, default=7)
    args = parser.parse_args()
    if args.command == "lock-libero":
        lock_libero_rollout(args.protocol, args.output, args.trials, args.seed, args.model_seed)
        return
    encoder = victr.DinoEncoder(args.device, args.dino_snapshot)
    if args.command == "build":
        build(
            args.protocol,
            args.bank,
            encoder,
            chunk_frames=args.chunk_frames,
            stride=args.stride,
            batch_size=args.batch_size,
        )
    else:
        compact = args.prompt_mode != "legacy"
        retriever = victr.VictrRetriever(
            args.bank,
            args.protocol,
            encoder,
            None if compact else 128,
            image_count=victr.COMPACT_IMAGE_COUNT if compact else None,
        )
        with Image.open(args.rgb) as image:
            demo, audit = retriever.retrieve(
                {"task_index": args.task, "observation/image": np.asarray(image.convert("RGB"))}
            )
        result = {
            **audit,
            "states_shape": list(demo["dem_prompt_states"].shape),
            "actions_shape": list(demo["dem_prompt_actions"].shape),
        }
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
