from dataclasses import dataclass, field

from myo_core.task.task_config import TaskConfig

DEFAULT_ELV_ANGLE: float = 1.50
DEFAULT_SHOULDER_ELV: float = 0.80
DEFAULT_SHOULDER_ROT: float = 0.25
DEFAULT_ELBOW_FLEXION: float = 1.15
DEFAULT_PRO_SUP: float = 0.4


@dataclass
class RewardConfig:
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "angle_error": 1.0,
            "dc_effort": 0.1,
            "jac_effort": 0.0,
        }
    )
    distance_exponential: bool = False
    distance_metric: float = 10.0


@dataclass
class SteeringTaskConfig(TaskConfig):
    model_path: str = (
        "myo_user/envs/myo/assets/arm/mobl_arms_index_steering_myouser.xml"
    )

    constraint_type: str = "connect"  # or weld
    hand_body_name: str = "hand"
    reward: RewardConfig = field(default_factory=RewardConfig)
    wheel_grip_site: str = "wheel_grip"

    init_join_pos: dict[str, float] = field(
        default_factory=lambda: {
            "elv_angle": DEFAULT_ELV_ANGLE,
            "shoulder_elv": DEFAULT_SHOULDER_ELV,
            "shoulder_rot": DEFAULT_SHOULDER_ROT,
            "elbow_flexion": DEFAULT_ELBOW_FLEXION,
            "pro_sup": DEFAULT_PRO_SUP,
        }
    )

    agent_state_keys: list[str] = field(
        default_factory=lambda: ["act", "qacc", "qpos", "qvel", "wheel_angle"]
    )
    task_state_keys: list[str] = field(default_factory=lambda: ["target_wheel_angle"])
