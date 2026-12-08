import mujoco
import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg

import myo_core.common as myo
from myo_core.task.steering.steering_task_config import SteeringTaskConfig
from myo_core.task.task_registry import myo_register_task


@myo_register_task("steering")
class SteeringTaskComponent(myo.MyoComponent):
    def __init__(self, cfg: SteeringTaskConfig) -> None:
        self.cfg = cfg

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
    ) -> tuple[mujoco.MjSpec, myo.MyoModelNames]:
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

        return spec, model_names

    def modify_env_cfg(self, cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
        pass
