import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import events as event_fns
from mjlab.envs.mdp import terminations as mdp_terminations
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

import myo_core.common as myo
import myo_core.task.steering.steering_task_mdp as mdp
from myo_core.task.steering.steering_task_config import SteeringTaskConfig
from myo_core.task.steering.steering_task_entity import SteeringTaskEntityCfg
from myo_core.task.task_registry import myo_register_task


@myo_register_task("steering")
class SteeringTaskComponent(myo.MyoComponent):
    def __init__(self, cfg: SteeringTaskConfig) -> None:
        self.cfg = cfg
        self.entity_name = "steering_robot"
        self.site_names = ["wheel_grip"]

    def _observation_terms(
        self, entity_cfg: SceneEntityCfg, wheel_cfg: SceneEntityCfg
    ) -> dict[str, ObservationTermCfg]:
        return {
            "act": ObservationTermCfg(func=myo.act, params={"asset_cfg": entity_cfg}),
            "qacc": ObservationTermCfg(
                func=myo.joint_qacc, params={"asset_cfg": entity_cfg}
            ),
            "qpos": ObservationTermCfg(
                func=myo.joint_qpos, params={"asset_cfg": entity_cfg}
            ),
            "qvel": ObservationTermCfg(
                func=myo.joint_qvel, params={"asset_cfg": entity_cfg}
            ),
            "target_wheel_angle": ObservationTermCfg(func=mdp.target_wheel_angle),
            "wheel_angle": ObservationTermCfg(
                func=mdp.wheel_angle, params={"asset_cfg": wheel_cfg}
            ),
            # "time": ObservationTermCfg(func=myo.time), # useful in future?
        }

    def apply_init_pose(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """
        Set independent init joints and propagate MoBL's coupled joint equalities.

        Args:
            model: The MuJoCo model.
            data: The MuJoCo data.
        """
        for name, pos in self.cfg.init_join_pos.items():
            data.joint(name).qpos = pos

        # propagate MoBL's coupled joint equalities
        for eq_id in range(model.neq):
            # skip inactive constraints
            if (
                not model.eq_active0[eq_id]
                or model.eq_type[eq_id] != mujoco.mjtEq.mjEQ_JOINT
            ):
                continue

            # j1 = ID of dependent joint, j2 = ID of driving joint
            j1 = int(model.eq_obj1id[eq_id])
            j2 = int(model.eq_obj2id[eq_id])
            c = model.eq_data[eq_id]
            if j2 >= 0:
                q2 = float(data.qpos[model.jnt_qposadr[j2]])
                data.qpos[model.jnt_qposadr[j1]] = c[0] + c[1] * q2
            else:
                data.qpos[model.jnt_qposadr[j1]] = c[0]

        mujoco.mj_forward(model, data)

    def _create_model(
        self,
    ) -> tuple[mujoco.MjSpec, myo.MyoModelNames, dict[str, float]]:
        """
        Load the MuJoCo model and hand body from the XML file.

        Returns:
            spec: The MuJoCo model specification.
            model_names: The Myo model names.
        """
        # load XML & hand
        spec = mujoco.MjSpec.from_file(self.cfg.model_path)
        hand_body = spec.body(self.cfg.hand_body_name)

        # connect hand to site
        hand_body.add_site(
            name="hand_grip",
            pos=[0.034, -0.078, -0.035],
            size=[0.015, 0.015, 0.015],
            rgba=[1, 0, 0, 1],
        )

        model = spec.compile()
        data = mujoco.MjData(model)

        # set initial joint position (including coupled shoulder/clavicle joints)
        self.apply_init_pose(model, data)
        model_names = myo.myo_get_model_names(model)

        # grab all joint values
        init_joint_values = {
            name: float(data.joint(name).qpos[0]) for name in model_names.joint_names
        }

        # position of sites
        wheel_pos = data.site(self.cfg.wheel_grip_site).xpos
        hand_pos = data.site("hand_grip").xpos

        # move wheel to hand
        wheel_base = spec.body("steering_wheel_base")
        wheel_base.pos = np.array(wheel_base.pos) + (hand_pos - wheel_pos)

        # constrain hand to wheel
        eq = spec.add_equality()
        eq.name = "hand_to_wheel"
        eq.type = (
            mujoco.mjtEq.mjEQ_CONNECT
            if self.cfg.constraint_type == "connect"
            else mujoco.mjtEq.mjEQ_WELD
        )
        eq.objtype = mujoco.mjtObj.mjOBJ_SITE
        eq.name1 = "hand_grip"
        eq.name2 = self.cfg.wheel_grip_site
        eq.solref = [0.02, 1.0]

        return spec, model_names, init_joint_values

    def modify_env_cfg(self, cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
        """
        Modify the environment config in place.

        Args:
            cfg: Environment config to modify.
            play: Whether the config is being prepared for train/play mode.
        """

        spec, model_names, init_joint_values = self._create_model()
        entity_name = self.entity_name

        cfg.scene.entities.update(
            {
                entity_name: SteeringTaskEntityCfg(
                    spec_fn=lambda: self._create_model()[0],
                    articulation=EntityArticulationInfoCfg(
                        actuators=(
                            XmlActuatorCfg(
                                target_names_expr=tuple(model_names.tendon_names),
                                transmission_type=TransmissionType.TENDON,
                            ),
                        )
                    ),
                    task_cfg=self.cfg,
                    init_state=EntityCfg.InitialStateCfg(joint_pos=init_joint_values),
                )
            }
        )

        site_names = ["wheel_grip"]

        entity_cfg = SceneEntityCfg(
            entity_name,
            joint_names=model_names.independent_joint_names,
            site_names=site_names,
        )

        wheel_cfg = SceneEntityCfg(
            entity_name, joint_names=["steering_wheel_hinge"], site_names=site_names
        )

        _obs_terms_complete = self._observation_terms(
            entity_cfg=entity_cfg, wheel_cfg=wheel_cfg
        )

        # update actions, events, observatinos, rewards & terminations
        cfg.actions.update(
            {
                "muscles": myo.MyoMuscleActivationActionCfg(
                    entity_name=entity_name, actuator_names=model_names.tendon_names
                ),
            }
        )

        cfg.events.update(
            {
                "reset_joints": EventTermCfg(
                    func=event_fns.reset_joints_by_offset,
                    params={
                        "asset_cfg": entity_cfg,
                        "position_range": (-0.01, 0.01),
                        "velocity_range": (0.0, 0.0),
                    },
                    mode="reset",
                ),
                "sample_target_angle": EventTermCfg(
                    func=mdp.sample_target_wheel_angle,
                    params={"angle_range": (-1.0, 1.0)},
                    mode="reset",
                ),
            }
        )

        cfg.observations.update(
            {
                "agent_state": ObservationGroupCfg(
                    terms={
                        k: v
                        for k, v in _obs_terms_complete.items()
                        if k in self.cfg.agent_state_keys
                    }
                ),
                "task_state": ObservationGroupCfg(
                    terms={
                        k: v
                        for k, v in _obs_terms_complete.items()
                        if k in self.cfg.task_state_keys
                    }
                ),
            }
        )

        cfg.rewards.update(
            {
                "angle_error": RewardTermCfg(
                    func=mdp.angle_error_reward,
                    params={"asset_cfg": wheel_cfg},
                    weight=self.cfg.reward.weights.get("angle_error", 1.0),
                ),
                "dc_effort": RewardTermCfg(
                    func=myo.dc_effort,
                    params={"asset_cfg": entity_cfg},
                    weight=self.cfg.reward.weights.get("dc_effort", 0.1),
                ),
                "jac_effort": RewardTermCfg(
                    func=myo.jac_effort,
                    params={"asset_cfg": entity_cfg},
                    weight=self.cfg.reward.weights.get("jac_effort", 0.0),
                ),
            }
        )

        cfg.terminations.update(
            {
                "time_out": TerminationTermCfg(
                    func=mdp_terminations.time_out, time_out=True
                ),
            }
        )
