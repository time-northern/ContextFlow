"""Exercise RoboMemArena protocol generation and the policy's demo loader locally."""

import json
from pathlib import Path

import numpy as np
from prepare_demo_protocol import prepare
import pytest
from verify_new_demo_preflight import check_demonstrations

from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.robomemarena_demo import RoboMemArenaDemoDataset

EXAMPLE = Path(__file__).with_name("robomemarena_demo.example.json")
LENGTH = 40


@pytest.fixture
def dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    root = tmp_path / "data"
    full = root / "Multi-Object_Sequence/1_cookies_tomato_basket_dataset/full_trajectory"
    full.mkdir(parents=True)
    for seed in (100, 101):
        path = full / f"cookies_tomato_basket_full_seed{seed}_task1.hdf5"
        with h5py.File(path, "w") as handle:
            demo = handle.create_group("data/demo_0")
            obs = demo.create_group("obs")
            times = np.arange(LENGTH)
            demo["actions"] = (times[:, None] + np.arange(7) + seed).astype(np.float64)
            obs["ee_states"] = times[:, None] + np.arange(6)
            obs["gripper_states"] = times[:, None] + np.array([50, 51])
            obs["joint_states"] = np.zeros((LENGTH, 7))
            main = np.broadcast_to(times[:, None, None, None], (LENGTH, 4, 5, 3)).astype(np.uint8)
            obs["agentview_rgb"] = main
            obs["eye_in_hand_rgb"] = main + 80
            demo["keyframe_indices"] = [11, 12]
    cfg = json.loads(EXAMPLE.read_text())
    cfg["robomemarena_root"] = str(root)
    return cfg


@pytest.mark.parametrize("count", [8, 16])
def test_robomemarena_uniform_protocol(tmp_path, dataset, count):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**dataset, "demo_frame_count": count}))
    run = tmp_path / "run"
    prepare(path, run)
    checked = check_demonstrations(run)
    assert set(checked) == {"A/full_uniform", "B/full_uniform"}

    protocol = json.loads((run / "B/full_uniform/protocol.json").read_text())
    spec = protocol["demonstrations"]["1"]
    loader = RoboMemArenaDemoDataset(Path(dataset["robomemarena_root"]), count, 128)
    loader.lock_policy_demonstrations({1: spec})
    demo = loader.load_incontext_demonstration(-1, 1)
    indices = np.linspace(0, LENGTH - 1, count, dtype=int)
    assert protocol["demo_frame_count"] == count
    assert spec["demo_id"] == 0
    assert spec["episode_id"] == 101
    assert spec["frame_indices"] == indices.tolist()
    for view, offset in (("image", 0), ("wrist_image", 80)):
        images = demo["dem_prompt_images"][view]
        assert images.shape == (count, 4, 5, 3)
        assert np.array_equal(images[:, 0, 0, 0], indices + offset)
        assert spec["views"][view]["frame_indices"] == indices.tolist()

    states, actions = demo["dem_prompt_states"], demo["dem_prompt_actions"]
    assert states.dtype == actions.dtype == np.float32
    assert states[13].tolist() == [13, 14, 15, 16, 17, 18, 63, 64]
    assert actions[13].tolist() == [114, 115, 116, 117, 118, 119, 120]
    assert np.all(states[LENGTH:] == states[LENGTH - 1])
    assert np.all(actions[LENGTH:] == actions[LENGTH - 1])


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("wrong_task", "No full_trajectory"),
        ("wrong_demo", "data/demo_9"),
        ("short_wrist", "eye_in_hand_rgb must have aligned"),
        ("invalid_gripper", "gripper_states must have numeric shape"),
    ],
)
def test_invalid_robomemarena_trajectory(tmp_path, dataset, fault, message):
    h5py = pytest.importorskip("h5py")
    if fault == "wrong_task":
        dataset["tasks"][0]["task_id"] = 2
    elif fault == "wrong_demo":
        dataset["tasks"][0]["A"]["demo_id"] = 9
    else:
        path = next(Path(dataset["robomemarena_root"]).glob("**/*seed100_task1.hdf5"))
        with h5py.File(path, "r+") as handle:
            obs = handle["data/demo_0/obs"]
            if fault == "short_wrist":
                del obs["eye_in_hand_rgb"]
                obs["eye_in_hand_rgb"] = np.zeros((LENGTH - 1, 4, 5, 3), dtype=np.uint8)
            else:
                del obs["gripper_states"]
                obs["gripper_states"] = np.zeros((LENGTH, 1))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dataset))
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        prepare(config, tmp_path / "run")


def test_frame_budget_default_and_invalid_values():
    assert demo_frame_count({}) == 8
    for count in (4, 32, True, "16"):
        with pytest.raises(ValueError, match="demo_frame_count"):
            demo_frame_count({"demo_frame_count": count})


@pytest.mark.parametrize("frame_count", [8, 16])
def test_victr_robomemarena_bank_and_live_queries(tmp_path, dataset, frame_count):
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
        return {"observation/image": np.full((4, 5, 3), pixel, dtype=np.uint8), "task_index": 1}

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
