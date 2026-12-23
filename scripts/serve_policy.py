import dataclasses
import enum
import json
import logging
import os
import pathlib
import socket
from typing import Literal

# Allocate GPU memory on demand instead of JAX's default 75% (or the 90% the eval scripts
# request via XLA_PYTHON_CLIENT_MEM_FRACTION) up-front preallocation, so a policy server only
# takes the ~15-18 GB it needs and can co-locate with training. Override by exporting the var.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from openpi.training.demo_frame_sampling import demo_frame_count
from openpi.training.demo_frame_sampling import demo_source


class EnvMode(enum.Enum):
    """Supported environments."""

    LIBERO = "libero"


class LoaderMode(enum.Enum):
    """Policy construction mode."""

    AUTO = "auto"
    NORMAL = "normal"
    INCONTEXT = "incontext"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "ContextFlow").
    config: str
    # Checkpoint directory (e.g., "checkpoints/ContextFlow/exp/10000").
    dir: str
    # Optional: Override inference dtype (e.g., "float32", "bfloat16"). Defaults to bfloat16 if not specified.
    inference_dtype: str | None = None
    # Read the prepared dataset without synchronizing it from the Hugging Face Hub.
    local_files_only: bool = False
    # Optional evaluation protocol containing locked demonstration episodes and image frames.
    demo_protocol: pathlib.Path | None = None
    # Optional bank built from demo_protocol by scripts/reproduction/victr_retrieval.py.
    victr_bank: pathlib.Path | None = None
    victr_metric: Literal["vision", "vision-value"] | None = None
    # Both compact modes use four images and every recorded numeric step.
    # Compact-compressed retains the trained numeric compressors; compact bypasses them.
    # Legacy restores the original sampled/padded and compressed prompts.
    victr_prompt_mode: Literal["compact-compressed", "compact", "legacy"] = "compact-compressed"
    victr_device: str = "cpu"
    victr_dino_snapshot: pathlib.Path | None = None
    victr_vfe_port: int | None = None
    victr_vfe_task_map: pathlib.Path | None = None
    victr_value_weight: float = 1.0


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.LIBERO

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Policy loader to use. Auto chooses the in-context loader for in-context model configs.
    loader: LoaderMode = LoaderMode.AUTO

    # Port to serve the policy on.
    port: int = 8000
    # Server bind address.
    host: str = "0.0.0.0"
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.LIBERO: Checkpoint(
        config="pi0_fast_libero",
        dir="s3://openpi-assets/checkpoints/pi0_fast_libero",
    ),
}


def _is_incontext_config(train_config: _config.TrainConfig) -> bool:
    model_config = train_config.model
    model_type = type(model_config)
    if "incontext" in model_type.__name__.lower() or "incontext" in model_type.__module__.lower():
        return True
    # use_image_prompts / use_action_state_prompts default to True on BaseModelConfig, so on
    # their own they don't distinguish in-context models. Only trust them when the config also
    # carries the in-context sampling field the in-context loader dereferences (plain Pi0Config /
    # Pi0FASTConfig have no sample_actions field, so they must route to the plain loader).
    if not hasattr(model_config, "sample_actions"):
        return False
    return bool(
        getattr(model_config, "use_image_prompts", False) or getattr(model_config, "use_action_state_prompts", False)
    )


def create_policy_from_checkpoint(
    checkpoint: Checkpoint,
    *,
    default_prompt: str | None = None,
    loader: LoaderMode = LoaderMode.AUTO,
) -> _policy.Policy:
    train_config = _config.get_config(checkpoint.config)
    if checkpoint.local_files_only:
        data_config = dataclasses.replace(
            train_config.data,
            base_config=dataclasses.replace(
                train_config.data.base_config or _config.DataConfig(), local_files_only=True
            ),
        )
        train_config = dataclasses.replace(train_config, data=data_config)
    use_incontext = loader == LoaderMode.INCONTEXT or (loader == LoaderMode.AUTO and _is_incontext_config(train_config))

    if checkpoint.demo_protocol is not None:
        if not use_incontext or not hasattr(train_config.data, "policy_demo_specs"):
            raise ValueError("Locked demonstrations require the ContextFlow in-context loader")
        protocol = json.loads(checkpoint.demo_protocol.read_text())
        specs = {int(task_id): demo for task_id, demo in protocol["demonstrations"].items()}
        source = demo_source(protocol)
        count = demo_frame_count(protocol)
        data = dataclasses.replace(
            train_config.data,
            sample_frames=count,
            policy_demo_specs=specs,
            policy_lerobot_home=pathlib.Path(protocol["lerobot_home"]) if "lerobot_home" in protocol else None,
        )
        train_config = dataclasses.replace(train_config, data=data)
        logging.info("Locked demonstration protocol: %s", checkpoint.demo_protocol.resolve())

    demo_retriever = None
    if checkpoint.victr_bank is not None:
        if checkpoint.demo_protocol is None:
            raise ValueError("VICTR retrieval needs --policy.demo-protocol")
        from openpi.policies import victr_retrieval as victr  # noqa: PLC0415

        metric = checkpoint.victr_metric or "vision"
        progress = None
        if metric == "vision-value":
            if source != "libero" or checkpoint.victr_vfe_port is None or checkpoint.victr_vfe_task_map is None:
                raise ValueError("Vision+value requires a LIBERO protocol and the local IC-VFE port and task map")
            progress = victr.LiberoProgressClient(
                checkpoint.victr_vfe_port,
                json.loads(checkpoint.victr_vfe_task_map.read_text()),
                set(protocol["demonstrations"]),
            )
        compact = checkpoint.victr_prompt_mode != "legacy"
        if compact and not isinstance(train_config.model, _config.contextflow.ContextFlowConfig):
            raise ValueError("Compact VICTR prompts require a ContextFlow model")
        encoder = victr.DinoEncoder(checkpoint.victr_device, checkpoint.victr_dino_snapshot)
        demo_retriever = victr.VictrRetriever(
            checkpoint.victr_bank,
            checkpoint.demo_protocol,
            encoder,
            None if compact else train_config.data.sample_actions,
            image_count=victr.COMPACT_IMAGE_COUNT if compact else None,
            progress=progress,
            value_weight=checkpoint.victr_value_weight,
        )
        if compact:
            # Compress the short, unpadded numeric sequence with the checkpoint's
            # learned queries unless the direct-projection ablation is selected.
            prompt_config = {
                "sample_frames": demo_retriever.frame_count,
                "sample_actions": demo_retriever.manifest["chunk_frames"],
            }
            train_config = dataclasses.replace(
                train_config,
                model=dataclasses.replace(
                    train_config.model,
                    **prompt_config,
                    compress_state_action_prompts=checkpoint.victr_prompt_mode == "compact-compressed",
                ),
                data=dataclasses.replace(train_config.data, **prompt_config),
            )
        train_config = dataclasses.replace(
            train_config,
            policy_metadata={
                **(train_config.policy_metadata or {}),
                "victr_metric": metric,
                "victr_prompt_mode": checkpoint.victr_prompt_mode,
                "victr_chunk_frames": demo_retriever.manifest["chunk_frames"],
                "victr_image_frames": demo_retriever.frame_count,
                "victr_state_action_compression": getattr(train_config.model, "compress_state_action_prompts", None),
            },
        )
    elif checkpoint.victr_metric is not None:
        raise ValueError("Setting a VICTR metric requires --policy.victr-bank")

    if use_incontext:
        return _policy_config.create_trained_policy_incontext(
            train_config,
            checkpoint.dir,
            default_prompt=default_prompt,
            inference_dtype=checkpoint.inference_dtype,
            demo_retriever=demo_retriever,
        )

    return _policy_config.create_trained_policy(
        train_config,
        checkpoint.dir,
        default_prompt=default_prompt,
    )


def create_default_policy(
    env: EnvMode,
    *,
    default_prompt: str | None = None,
    loader: LoaderMode = LoaderMode.AUTO,
) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return create_policy_from_checkpoint(checkpoint, default_prompt=default_prompt, loader=loader)
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            return create_policy_from_checkpoint(
                args.policy,
                default_prompt=args.default_prompt,
                loader=args.loader,
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt, loader=args.loader)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
