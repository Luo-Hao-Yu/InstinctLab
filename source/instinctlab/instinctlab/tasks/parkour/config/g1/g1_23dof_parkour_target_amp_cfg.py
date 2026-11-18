"""标准 G1 23DoF Parkour 配置；训练和播放均使用官方模型的原始足部。"""

import copy
from pathlib import Path

from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass

from instinctlab.assets.unitree_g1_23dof import G1_23DOF_ACTION_SCALE, G1_23DOF_CFG, G1_23DOF_LINKS, g1_23dof_symmetry
from instinctlab.motion_reference import MotionReferenceManager
from instinctlab.sensors import get_link_prim_targets
from instinctlab.tasks.parkour import mdp

from .g1_parkour_target_amp_cfg import G1ParkourRoughEnvCfg, G1ParkourRoughEnvCfg_PLAY, motion_reference_cfg


class G1_23DofMotionReferenceManager(MotionReferenceManager):
    """按仿真中的实际关节顺序，为 23DoF 运动参考配置左右镜像映射。"""

    def _initialize_data(self):
        # 先初始化基础参考数据，再用 PhysX 关节顺序解析左右关节映射及反向符号。
        super()._initialize_data()
        mapping, signs = g1_23dof_symmetry(list(self.isaac_joint_names))
        self.cfg.symmetric_augmentation_joint_mapping = mapping
        self.cfg.symmetric_augmentation_joint_reverse_buf = signs


def _configure_robot(cfg):
    """将基础 Parkour 环境中的机器人、动作和运动参考适配为 23DoF。"""
    # 每个环境分别创建 Robot；动作缩放将策略输出转换为相应关节的位置目标。
    cfg.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.actions.joint_pos.scale = copy.deepcopy(G1_23DOF_ACTION_SCALE)
    # 深度射线检测地面以及 23DoF 机器人连杆的可视网格。
    cfg.scene.camera.mesh_prim_paths = ["/World/ground", *get_link_prim_targets(G1_23DOF_LINKS)]

    # 复制基础运动参考配置，避免修改其他任务共用的配置对象。
    reference = copy.deepcopy(motion_reference_cfg)
    reference.class_type = G1_23DofMotionReferenceManager
    # 运动参考与机器人的 pelvis 关联；reference_prim_path 用于参考机器人可视化。
    reference.prim_path = "{ENV_REGEX_NS}/Robot/pelvis"
    reference.reference_prim_path = "/World/envs/env_.*/RobotReference/pelvis"
    # 使用 23DoF URDF 建立运动学链，计算参考连杆位姿。
    reference.robot_model_path = G1_23DOF_CFG.spawn.asset_path
    # 不沿用基础配置中的映射：初始化时根据当前仿真关节顺序重新计算。
    reference.symmetric_augmentation_joint_mapping = None
    reference.symmetric_augmentation_joint_reverse_buf = None
    # 23DoF 没有 wrist_yaw_link，将参考的腕部连杆替换成对应的橡胶手部连杆。
    reference.link_of_interests = [
        name.replace("wrist_yaw_link", "wrist_roll_rubber_hand") for name in reference.link_of_interests
    ]
    # 使用已转换到 23DoF、pelvis 根坐标系的参考动作及其 YAML 文件清单。
    # parents[7] 指向项目根目录；更换数据时须保证关节名称及坐标约定匹配。
    motion = reference.motion_buffers["run_walk"]
    motion.path = str(Path(__file__).resolve().parents[7] / "datasets/parkour/g1_23dof_motion_reference")
    motion.filtered_motion_selection_filepath = str(Path(motion.path) / "parkour_motion_without_run.yaml")
    # 将参考关节位置限制在机器人关节限位内，并把配置写回场景。
    motion.clip_joint_ref_to_robot_limits = True
    cfg.scene.motion_reference = reference


@configclass
class G1Parkour23DofEnvCfg(G1ParkourRoughEnvCfg):
    """训练环境：继承 Parkour 配置，并启用 23DoF 机器人和参考动作。"""

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        # 默认并行环境数；启动训练时可通过 --num_envs 覆盖。
        self.scene.num_envs = 4096


@configclass
class G1Parkour23DofEnvCfg_PLAY(G1ParkourRoughEnvCfg_PLAY):
    """播放环境：继承基础播放配置，并与训练使用相同的回合时长和高度终止条件。"""

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        # 每个播放回合最长 60 秒；根部相对地形基准高度低于 0.5 米时终止。
        self.episode_length_s = 60.0
        self.terminations.root_height = TerminationTermCfg(
            func=mdp.root_height_below_env_origin_minimum, params={"minimum_height": 0.5}
        )
        # 使用 10 行地形，并允许初始地形等级覆盖 0～9。
        self.scene.terrain.terrain_generator.num_rows = 10
        self.scene.terrain.max_init_terrain_level = 9
