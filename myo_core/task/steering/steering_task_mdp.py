"""Contains the observation, reward, termination and event functions necessary for the steering task."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg


def _get_target_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
    """
    Get the target wheel angle tensor from the environment metadata.

    Args:
        env: The environment instance.

    Returns:
        The target wheel angle tensor.
    """

    return env.metadata.setdefault(
        "target_wheel_angle",
        torch.zeros((env.num_envs, 1), device=env.device),
    )


def angle_error_reward(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """
    Compute the angle error reward for the given environment and asset configuration.

    Args:
        env: The environment instance.
        asset_cfg: The asset configuration.

    Returns:
        The angle error reward tensor.
    """

    current = wheel_angle(env, asset_cfg)
    target = target_wheel_angle(env)

    return -torch.abs(current - target).squeeze(-1)


def sample_target_wheel_angle(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    angle_range: tuple[float, float],
) -> None:
    """
    Sample target wheel angles for the given environment IDs and angle range.

    Args:
        env: The environment instance.
        env_ids: The environment IDs to sample for.
        angle_range: The angle range to sample from.
    """

    targets = _get_target_tensor(env)
    low, high = angle_range
    targets[env_ids] = (
        torch.rand((len(env_ids), 1), device=env.device) * (high - low) + low
    )


def target_wheel_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    """
    Get the target wheel angle tensor from the environment metadata.

    Args:
        env: The environment instance.

    Returns:
        The target wheel angle tensor.
    """

    return _get_target_tensor(env)


def wheel_angle(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    Get the wheel angle tensor for the given asset configuration.

    Args:
        env: The environment instance.
        asset_cfg: The asset configuration.

    Returns:
        The wheel angle tensor.
    """

    asset: Entity = env.scene[asset_cfg.name]

    return asset.data.joint_pos[:, asset_cfg.joint_ids]
