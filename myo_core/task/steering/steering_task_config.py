from dataclasses import dataclass, field

from myo_core.task.task_config import TaskConfig

DEFAULT_ELV_ANGLE: float = 1.50
DEFAULT_SHOULDER_ELV: float = 0.80
DEFAULT_SHOULDER_ROT: float = 0.25
DEFAULT_ELBOW_FLEXION: float = 1.15
DEFAULT_PRO_SUP: float = 0.4


@dataclass
class SteeringTaskConfig(TaskConfig):
    model_path: str = (
        "myo_user/envs/myo/assets/arm/mobl_arms_index_steering_myouser.xml"
    )

    constraint_type: str = "connect"  # or weld
    hand_body_name: str = "hand"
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
