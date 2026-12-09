from collections.abc import Sequence
import logging
import pathlib
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def rollout_model_keys(task_id: int, request: dict) -> tuple[at.KeyArrayLike, at.KeyArrayLike]:
    components = (request["base_seed"], task_id, request["initial_state_index"], request["replan_index"])
    if any(type(value) is not int or not 0 <= value < 2**32 for value in components):
        raise ValueError("Rollout RNG components must be unsigned 32-bit integers")
    base_seed, task_id, initial_state_index, replan_index = components
    task_key = jax.random.fold_in(jax.random.key(base_seed, impl="threefry2x32"), task_id)
    rollout_key = jax.random.fold_in(task_key, initial_state_index)
    return rollout_key, jax.random.fold_in(rollout_key, replan_index)


class PolicyIncontext(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        # self._sample_actions = model.sample_actions
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._rng = rng or jax.random.key(0)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        
    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        rollout_rng = inputs.pop("rollout_rng", None)
        if rollout_rng is not None:
            rollout_key, sample_rng = rollout_model_keys(inputs["task_index"], rollout_rng)
        # TODO: The _input_transform should be consistent with the one
        # used in transform_dataset. The definition of _input_transform is in create_trained_policy_incontext
        inputs = self._input_transform(inputs)
        selected_episode = inputs.get("selected_episode")
        
        # Make a batch and convert to jax.Array.
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        if rollout_rng is None:
            self._rng, sample_rng = jax.random.split(self._rng)
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng, _model.ObservationIncontext.from_dict(inputs), **self._sample_kwargs),
        }

        # Unbatch and convert to np.ndarray.
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        if rollout_rng is not None:
            outputs["rollout_rng"] = {
                "rollout_key": np.asarray(jax.random.key_data(rollout_key)),
                "sample_key": np.asarray(jax.random.key_data(sample_rng)),
            }
            if selected_episode is not None:
                outputs["demo_episode_id"] = int(np.asarray(selected_episode).item())
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
