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


@pytest.mark.parametrize("frame_count", [8, 16])
def test_victr_libero_bank_and_live_queries(tmp_path, dataset, frame_count):
    from victr_retrieval import build  # noqa: PLC0415

    from openpi.policies.victr_retrieval import VictrRetriever  # noqa: PLC0415

    config = tmp_path / "config.json"
    config.write_text(json.dumps({**dataset, "demo_frame_count": frame_count}))
    prepare(config, tmp_path / "locked")
    protocol = tmp_path / "locked/A/full_uniform/protocol.json"
    bank = tmp_path / "bank"

    def encode(images):
        keys = np.zeros((len(images), 768), dtype=np.float32)
        keys[:, 0] = images[:, 0, 0, 0]
        return keys

    def query(pixel):
        return {"observation/image": np.full((4, 5, 3), pixel, dtype=np.uint8), "task_index": TASK}

    build(protocol, bank, encode, chunk_frames=20, stride=5, batch_size=2)
    retriever = VictrRetriever(bank, protocol, encode, 128)
    _, early = retriever.retrieve(query(0))
    demo, late = retriever.retrieve(query(20))
    assert early["start"] == 0
    assert late["start"] == 20
    assert late["pool_size"] == 5
    assert len(late["frame_indices"]) == frame_count
    np.testing.assert_array_equal(demo["dem_prompt_images"]["image"][:, 0, 0, 0], late["frame_indices"])
    np.testing.assert_array_equal(
        demo["dem_prompt_images"]["wrist_image"][:, 0, 0, 0], np.array(late["frame_indices"]) + 80
    )
    assert demo["dem_prompt_states"].shape == (128, 8)
    assert demo["dem_prompt_actions"].shape == (128, 7)
    assert demo["dem_prompt_states"][0, 0] == 20
    assert demo["dem_prompt_actions"][-1, 0] == 139

    value_retriever = VictrRetriever(bank, protocol, encode, 128, progress=lambda _data, _task: 20 / 39, value_weight=3)
    _, fused = value_retriever.retrieve(query(0))
    assert fused["start"] == late["start"]
    assert fused["query_progress"] == 20 / 39

    another_protocol = tmp_path / "locked/B/full_uniform/protocol.json"
    with pytest.raises(ValueError, match="was not built for this demonstration protocol"):
        VictrRetriever(bank, another_protocol, encode, 128)


def test_compact_victr_preserves_every_numeric_step(tmp_path, dataset):
    from victr_retrieval import build  # noqa: PLC0415

    from openpi.policies.victr_retrieval import COMPACT_IMAGE_COUNT  # noqa: PLC0415
    from openpi.policies.victr_retrieval import VictrRetriever  # noqa: PLC0415

    # The original full-demo protocol can retain its 16-frame budget even
    # though retrieved windows use four frames and ten numeric steps.
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**dataset, "demo_frame_count": 16}))
    prepare(config, tmp_path / "locked")
    protocol = tmp_path / "locked/A/full_uniform/protocol.json"
    bank = tmp_path / "bank"

    def encode(images):
        keys = np.zeros((len(images), 768), dtype=np.float32)
        keys[:, 0] = images[:, 0, 0, 0]
        return keys

    build(protocol, bank, encode, chunk_frames=10, stride=5, batch_size=2)
    retriever = VictrRetriever(bank, protocol, encode, image_count=COMPACT_IMAGE_COUNT)
    demo, audit = retriever.retrieve(
        {"observation/image": np.full((4, 5, 3), 30, dtype=np.uint8), "task_index": TASK}
    )
    assert audit["start"] == 30
    assert audit["end_exclusive"] == 40
    assert audit["frame_indices"] == [30, 33, 36, 39]
    assert audit["numeric_frame_count"] == 10
    assert audit["numeric_padding_count"] == 0
    np.testing.assert_array_equal(demo["dem_prompt_states"], np.arange(30, 40)[:, None] + np.arange(8))
    np.testing.assert_array_equal(demo["dem_prompt_actions"], 100 + np.arange(30, 40)[:, None] + np.arange(7))
    np.testing.assert_array_equal(demo["dem_prompt_images"]["image"][:, 0, 0, 0], audit["frame_indices"])
    np.testing.assert_array_equal(
        demo["dem_prompt_images"]["wrist_image"][:, 0, 0, 0], np.asarray(audit["frame_indices"]) + 80
    )
