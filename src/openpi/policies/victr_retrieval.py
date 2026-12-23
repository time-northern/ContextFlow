"""VICTR retrieval adapted to ContextFlow's demonstration inputs.

Scoring follows the upstream LIBERO-100 release: DINOv2 CLS L2 distance,
optionally fused with progress distance after standardizing each over the pool.
"""

import functools
import hashlib
import io
import json
import logging
from pathlib import Path
import pickle
import socket
import struct

import numpy as np

from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source

DINO_MODEL = "facebook/dinov2-base"
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
UPSTREAM_REVISION = "c3ffe2771ba2969a4dd6f7950a99990d497d0ce6"
VIEWS = ("image", "wrist_image")
COMPACT_IMAGE_COUNT = 4
DEFAULT_CHUNK_FRAMES = 10  # LIBERO demonstrations are recorded at 10 Hz.
logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DinoEncoder:
    def __init__(self, device: str, snapshot: Path | None = None):
        import torch  # noqa: PLC0415
        from transformers import Dinov2Model  # noqa: PLC0415

        self.torch = torch
        self.device = device
        if snapshot is not None and file_sha256(snapshot / "model.safetensors") != DINO_WEIGHTS_SHA256:
            raise ValueError("The local DINOv2 weights do not match the pinned ViT-B/14 model")
        self.model = (
            Dinov2Model.from_pretrained(
                str(snapshot) if snapshot else DINO_MODEL,
                revision=None if snapshot else DINO_REVISION,
                local_files_only=snapshot is not None,
                use_safetensors=True,
            )
            .eval()
            .to(device)
        )
        if self.model.config.hidden_size != 768 or self.model.config.patch_size != 14:
            raise ValueError("The retrieval encoder must be DINOv2 ViT-B/14")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
            raise ValueError("DINOv2 expects a batch of HWC uint8 RGB images")
        torch = self.torch
        with torch.inference_mode():
            pixels = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
            if pixels.shape[-2:] != (224, 224):
                pixels = torch.nn.functional.interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False)
            pixels = (pixels.to(self.device) - self.mean) / self.std
            return self.model(pixel_values=pixels).last_hidden_state[:, 0].float().cpu().numpy()


def _zscore(distances: np.ndarray) -> np.ndarray:
    std = distances.std()
    if std < 1e-8:
        return np.zeros_like(distances)
    return (distances - distances.mean()) / std


def rank_chunks(
    embeddings: np.ndarray, query: np.ndarray, progress: np.ndarray, query_progress: float | None, weight: float
) -> np.ndarray:
    if query.shape != embeddings.shape[1:] or not np.isfinite(query).all():
        raise ValueError("Invalid DINOv2 query embedding")
    vision = np.linalg.norm(embeddings - query, axis=1)
    if query_progress is None:
        return vision
    if not 0 <= query_progress <= 1:
        raise ValueError(f"IC-VFE progress is outside [0, 1]: {query_progress}")
    return _zscore(vision) + weight * _zscore(np.abs(progress - query_progress))


class _ProgressResponseUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"Unexpected object in IC-VFE response: {module}.{name}")


class LiberoProgressClient:
    """Send upstream IC-VFE observations to a trusted, local progress service."""

    def __init__(self, port: int, task_map: dict[str, int], tasks: set[str]):
        if not 1 <= port <= 65535 or not tasks <= set(task_map):
            raise ValueError("Supply a local IC-VFE port and a task mapping covering every retrieval task")
        if any(type(task_map[task]) is not int or task_map[task] < 0 for task in tasks):
            raise ValueError("IC-VFE task IDs must be nonnegative integers")
        self.port = port
        self.task_map = task_map
        self._request({"type": "health"})

    def _request(self, request: dict) -> dict:
        payload = pickle.dumps(request, protocol=4)
        with socket.create_connection(("127.0.0.1", self.port), timeout=120) as conn, conn.makefile("rb") as stream:
            conn.sendall(struct.pack("!Q", len(payload)) + payload)
            header = stream.read(8)
            if len(header) != 8:
                raise RuntimeError("IC-VFE closed the connection before responding")
            size = struct.unpack("!Q", header)[0]
            if size > 65536:
                raise RuntimeError("IC-VFE response exceeded 64 KiB")
            response = _ProgressResponseUnpickler(io.BytesIO(stream.read(size))).load()
        if not response["ok"]:
            raise RuntimeError(f"IC-VFE failed: {response['error']}")
        return response

    def __call__(self, data: dict, task: str) -> float:
        proprio = np.asarray(data["vfe_query_proprio"], dtype=np.float32)
        if proprio.shape != (9,) or not np.isfinite(proprio).all():
            raise ValueError("LIBERO IC-VFE requires seven joint positions and two gripper positions")
        observation = {
            "query_top_image": data["vfe_query_top_image"],
            "query_wrist_image": data["vfe_query_wrist_image"],
            "vfe_query_proprio": proprio,
        }
        return float(self._request({"observation": observation, "task_id": self.task_map[task]})["progress"])


class VictrRetriever:
    def __init__(
        self,
        bank: Path,
        protocol: Path,
        encode,
        action_count: int | None = None,
        *,
        image_count: int | None = None,
        progress=None,
        value_weight: float = 1.0,
    ):
        self.bank = bank
        self.manifest = json.loads((bank / "manifest.json").read_text())
        if self.manifest["version"] != 1 or self.manifest["demo_protocol_sha256"] != file_sha256(protocol):
            raise ValueError("The retrieval bank was not built for this demonstration protocol")
        if self.manifest["encoder"] != {"model": DINO_MODEL, "revision": DINO_REVISION}:
            raise ValueError("The bank uses a different DINOv2 encoder")
        locked = json.loads(protocol.read_text())
        demo_source(locked)
        locked_frame_count = demo_frame_count(locked)
        self.frame_count = locked_frame_count if image_count is None else image_count
        if type(self.frame_count) is not int or self.frame_count < 1:
            raise ValueError("The retrieval image count must be a positive integer")
        if action_count is not None and (type(action_count) is not int or action_count < 1):
            raise ValueError("The fixed numeric count must be a positive integer")
        self.encode = encode
        self.action_count = action_count
        self.progress = progress
        if not np.isfinite(value_weight) or value_weight < 0:
            raise ValueError("The IC-VFE score weight must be finite and nonnegative")
        self.value_weight = value_weight
        self._load_task = functools.lru_cache(maxsize=1)(self._read_task)

    def _read_task(self, task: str) -> dict[str, np.ndarray]:
        spec = self.manifest["tasks"][task]
        path = self.bank / f"task-{int(task)}.npz"
        if file_sha256(path) != spec["sha256"]:
            raise ValueError(f"Retrieval bank checksum mismatch for task {task}")
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)

    def retrieve(self, data: dict) -> tuple[dict, dict]:
        task = str(int(data["task_index"]))
        episode = self.manifest["tasks"].get(task)
        if episode is None:
            raise ValueError(f"No VICTR candidates for task {task}")
        bank = self._load_task(task)
        query_image = data.get("victr_query_image", data["observation/image"])
        query = self.encode(np.asarray(query_image)[None])[0]
        progress = self.progress(data, task) if self.progress else None
        scores = rank_chunks(bank["embeddings"], query, bank["progress"], progress, self.value_weight)
        choice = int(scores.argmin())
        start = int(bank["starts"][choice])
        end = start + episode["chunk_frames"]
        image_count = min(self.frame_count, end - start)
        image_indices = np.linspace(start, end - 1, image_count, dtype=int)
        if self.action_count is None:
            numeric_indices = np.arange(start, end)
            padding_count = 0
        else:
            count = min(self.action_count, end - start)
            numeric_indices = np.linspace(start, end - 1, count, dtype=int)
            padding_count = self.action_count - count
            numeric_indices = np.pad(numeric_indices, (0, padding_count), mode="edge")
        demo = {
            "dem_prompt_images": {view: bank[view][image_indices] for view in VIEWS},
            "dem_prompt_states": bank["states"][numeric_indices],
            "dem_prompt_actions": bank["actions"][numeric_indices],
            "selected_episode": np.array([episode["episode_id"]], dtype=np.int32),
        }
        audit = {
            "task_id": int(task),
            "episode_id": episode["episode_id"],
            "start": start,
            "end_exclusive": end,
            "frame_indices": image_indices.tolist(),
            "numeric_frame_count": len(numeric_indices),
            "numeric_padding_count": padding_count,
            "pool_size": len(scores),
            "score": float(scores[choice]),
            "query_progress": progress,
            "chunk_progress": float(bank["progress"][choice]),
        }
        return demo, audit

    def __call__(self, data: dict) -> dict:
        demo, audit = self.retrieve(data)
        logger.info("VICTR_RETRIEVAL %s", json.dumps(audit, sort_keys=True))
        return {**data, **demo}
