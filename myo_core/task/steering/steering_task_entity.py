from dataclasses import dataclass

from mjlab.entity import EntityCfg
from mjlab.envs.mdp import Entity

from myo_core.task.steering.steering_task_config import SteeringTaskConfig


class SteeringTaskEntity(Entity):
    pass


@dataclass
class SteeringTaskEntityCfg(EntityCfg):
    task_cfg: SteeringTaskConfig | None = None

    def build(self) -> SteeringTaskEntity:
        """Build steering task entity instance from this config."""

        return SteeringTaskEntity(self)
