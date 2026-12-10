"""Contains the observation, reward, termination and event functions necessary for the steering task."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg


def _get_target_tensor(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.metadata.setdefault(
        "target_wheel_angle",
        torch.zeros((env.num_envs, 1), device=env.device),
    )


def angle_error_reward(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    current = wheel_angle(env, asset_cfg)
    target = target_wheel_angle(env)
    return -torch.abs(current - target).squeeze(-1)


def sample_target_wheel_angle(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    angle_range: tuple[float, float],
) -> None:
    targets = _get_target_tensor(env)
    low, high = angle_range
    targets[env_ids] = (
        torch.rand((len(env_ids), 1), device=env.device) * (high - low) + low
    )


def target_wheel_angle(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _get_target_tensor(env)


def wheel_angle(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids]
