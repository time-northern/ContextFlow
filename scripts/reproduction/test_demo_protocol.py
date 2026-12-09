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


@pytest.mark.parametrize("count", [8, 16])
def test_ktv_robomemarena_preparation(tmp_path, dataset, count, monkeypatch):
    pytest.importorskip("sklearn")
    import ktv_demo_ablation as ktv  # noqa: PLC0415

    candidate_requests = []

    def build_encoder(settings):
        def encode(read_frames, candidates):
            images = read_frames(candidates)
            assert np.array_equal(images[:, 0, 0, 0], candidates)
            candidate_requests.append(candidates)
            return np.column_stack((candidates, candidates % 3)).astype(np.float32)

        return encode

    monkeypatch.setattr(ktv, "DinoFeatures", build_encoder)
    dataset.pop("demo_frame_count")
    if count == 16:
        dataset["demo_frame_count"] = count
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dataset))
    run = tmp_path / "run"
    ktv.prepare(config, run)
    checked = check_demonstrations(run)
    assert len(candidate_requests) == 2
    assert all(np.array_equal(indices, np.arange(1, LENGTH - 1)) for indices in candidate_requests)
    for group in ("A", "B"):
        for mode in ("full_uniform", "ktv_dino_kmeans"):
            protocol = json.loads((run / group / mode / "protocol.json").read_text())
            spec = protocol["demonstrations"]["1"]
            indices = spec["frame_indices"]
            assert protocol["demo_frame_count"] == len(indices) == count
            assert indices == sorted(set(indices))
            assert (indices[0], indices[-1]) == (0, LENGTH - 1)
            if mode == "ktv_dino_kmeans":
                sampling = spec["sampling"]
                assert sampling["fixed_frame_indices"] == [0, LENGTH - 1]
                assert sampling["candidate_count"] == LENGTH
                assert sampling["cluster_candidate_count"] == LENGTH - 2
                assert sampling["cluster_frame_budget"] == count - 2
            assert all(view["frame_indices"] == indices for view in spec["views"].values())
            assert checked[f"{group}/{mode}"][1]["frame_indices"] == indices
        assert (
            checked[f"{group}/full_uniform"][1]["states_sha256"]
            == checked[f"{group}/ktv_dino_kmeans"][1]["states_sha256"]
        )
