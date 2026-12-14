"""Exercise local LIBERO demonstration protocols and frame budgets."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from prepare_demo_protocol import LIBERO_REPO
from prepare_demo_protocol import prepare
import pytest

from openpi.training.demo_frame_sampling import demo_frame_count

LENGTH = 40
TASK = 1
EPISODES = (100, 101, 102)
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"


@pytest.fixture
def dataset(tmp_path):
    home = tmp_path / "datasets"
    root = home / LIBERO_REPO
    meta = root / "meta"
    meta.mkdir(parents=True)
    prompt = "put the bowl on the plate"
    (meta / "info.json").write_text(json.dumps({"data_path": DATA_PATH, "chunks_size": 1000}))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": TASK, "task": prompt}) + "\n")
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": episode, "tasks": [prompt]}) + "\n" for episode in EPISODES)
    )

    frames = np.arange(LENGTH)
    images = np.broadcast_to(frames[:, None, None, None], (LENGTH, 4, 5, 3)).astype(np.uint8)
    for episode in EPISODES:
        path = root / DATA_PATH.format(episode_chunk=0, episode_index=episode)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "frame_index": frames,
                    "task_index": [TASK] * LENGTH,
                    "episode_index": [episode] * LENGTH,
                    "image": images.tolist(),
                    "wrist_image": (images + 80).tolist(),
                    "state": (frames[:, None] + np.arange(8)).tolist(),
                    "actions": (episode + frames[:, None] + np.arange(7)).tolist(),
                }
            ),
            path,
        )
    return {"lerobot_home": str(home), "tasks": [{"task_index": TASK, "A": 100, "B": 101}]}


@pytest.mark.parametrize("count", [8, 16])
def test_libero_uniform_protocol(tmp_path, dataset, count):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**dataset, "demo_frame_count": count}))
    run = tmp_path / "run"
    prepare(config, run)

    protocol = json.loads((run / "B/full_uniform/protocol.json").read_text())
    spec = protocol["demonstrations"][str(TASK)]
    indices = np.linspace(0, LENGTH - 1, count, dtype=int).tolist()
    assert (run / "A/full_uniform/protocol.json").is_file()
    assert protocol["demo_source"] == "libero"
    assert protocol["demo_frame_count"] == count
    assert spec["episode_id"] == 101
    assert spec["total_frames"] == LENGTH
    assert spec["frame_indices"] == indices
    assert set(spec["views"]) == {"image", "wrist_image"}
    for view in spec["views"].values():
        assert view["frame_indices"] == indices
        assert view["shape"] == [count, 4, 5, 3]
    assert spec["views"]["image"]["sha256_rgb_uint8"] != spec["views"]["wrist_image"]["sha256_rgb_uint8"]


@pytest.mark.parametrize(
    ("task", "message"),
    [
        ({"task_index": 2}, "Unknown LIBERO task"),
        ({"A": 999}, "Set a LeRobot episode ID"),
        ({"B": 100}, "Set distinct demonstrations"),
    ],
)
def test_invalid_libero_demonstration(tmp_path, dataset, task, message):
    dataset["tasks"][0].update(task)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match=message):
        prepare(config, tmp_path / "run")


def test_unsupported_demo_source(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"demo_source": "unsupported"}))
    with pytest.raises(ValueError, match="demo_source must be libero"):
        prepare(config, tmp_path / "run")


def test_frame_budget_default_and_invalid_values():
    assert demo_frame_count({}) == 8
    for count in (4, 32, True, "16"):
        with pytest.raises(ValueError, match="demo_frame_count"):
            demo_frame_count({"demo_frame_count": count})


@pytest.mark.parametrize("count", [8, 16])
def test_ktv_libero_preparation(tmp_path, dataset, count, monkeypatch):
    pytest.importorskip("sklearn")
    import ktv_demo_ablation as ktv  # noqa: PLC0415

    candidate_requests = []

    def build_encoder(settings):
        def encode(read_frames, candidates):
            images = read_frames(candidates)
            np.testing.assert_array_equal(images[:, 0, 0, 0], candidates)
            candidate_requests.append(candidates)
            return np.column_stack((candidates, candidates % 3)).astype(np.float32)

        return encode

    monkeypatch.setattr(ktv, "DinoFeatures", build_encoder)
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "params").mkdir(parents=True)
    (checkpoint / "assets").mkdir()
    dataset["tasks"][0].update(suite="libero_spatial", C=102)
    dataset.update(
        checkpoint=str(checkpoint), unseen_only=False, trials_per_task=1, seed=7, model_rng_seed=0
    )
    if count == 16:
        dataset["demo_frame_count"] = count
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dataset))
    run = tmp_path / "run"
    ktv.prepare(config, run)
    assert len(candidate_requests) == 3
    assert all(np.array_equal(indices, np.arange(LENGTH)) for indices in candidate_requests)
    for group, episode in zip(("A", "B", "C"), EPISODES, strict=True):
        for mode in ktv.MODES:
            protocol = json.loads((run / group / mode / "protocol.json").read_text())
            spec = protocol["demonstrations"][str(TASK)]
            indices = spec["frame_indices"]
            assert spec["episode_id"] == episode
            assert protocol["audit_loaded_demo_episode"]
            assert protocol["demo_frame_count"] == len(indices) == count
            assert indices == sorted(set(indices))
            if mode == "ktv_dino_kmeans":
                assert spec["sampling"]["cluster_candidate_count"] == LENGTH
                assert spec["sampling"]["cluster_frame_budget"] == count
            else:
                last_frame = LENGTH // 2 - 1 if mode == "half_uniform" else LENGTH - 1
                assert (indices[0], indices[-1]) == (0, last_frame)
            assert all(view["frame_indices"] == indices for view in spec["views"].values())
