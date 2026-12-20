"""标准 G1 23DoF Parkour 配置；训练和播放均使用官方模型的原始足部。"""

import copy
from pathlib import Path

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinctlab.assets.unitree_g1_23dof import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_BASELINE_ACTUATORS,
    G1_23DOF_CFG,
    G1_23DOF_LINKS,
    g1_23dof_symmetry,
)
from instinctlab.motion_reference import MotionReferenceManager
from instinctlab.sensors import get_link_prim_targets
from instinctlab.tasks.parkour import mdp
from instinctlab.tasks.parkour.mdp.commands.gap_crossing_command import FootholdCrossingCommand
from instinctlab.tasks.parkour.mdp.foothold import FootholdCfg

from .g1_23dof_baseline_scene import BASELINE_TERRAINS_CFG, BASELINE_VELOCITY_CFG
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


def _configure_baseline_scene(cfg):
    """应用原 Parkour 混合地形、速度指令和隐式 PD 配置。"""
    cfg.scene.robot.actuators = copy.deepcopy(G1_23DOF_BASELINE_ACTUATORS)
    # Match the URDF import setting from the original 29DoF training run.
    cfg.scene.robot.spawn.self_collision = False
    cfg.scene.terrain.terrain_generator = copy.deepcopy(BASELINE_TERRAINS_CFG)
    cfg.scene.terrain.max_init_terrain_level = 5
    cfg.commands.base_velocity = copy.deepcopy(BASELINE_VELOCITY_CFG)
    cfg.events.reset_base.func = mdp.reset_root_state_uniform
    cfg.events.reset_base.params["pose_range"] = {
        "x": (-0.1, 0.1),
        "y": (-0.1, 0.1),
        "yaw": (-0.1, 0.1),
    }
    cfg.curriculum.terrain_levels = CurriculumTermCfg(
        func=mdp.tracking_exp_vel,
        params={"lin_vel_threshold": (0.3, 0.6), "ang_vel_threshold": (0.0, 0.0)},
    )
    cfg.terminations.crossing_out_bound = None


@configclass
class G1Parkour23DofEnvCfg(G1ParkourRoughEnvCfg):
    """训练环境：沿用原 29DoF 训练的混合地形和隐式 PD。"""

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        _configure_baseline_scene(self)
        self.episode_length_s = 20.0
        # 默认并行环境数；启动训练时可通过 --num_envs 覆盖。
        self.scene.num_envs = 4096


def _configure_footholds(cfg):
    # Virtual envelope only. The 20 cm sole length is measured. The ankle
    # offset and width are initial estimates from the left/right STL meshes.
    cfg.scene.leg_volume_points.points_generator = cfg.scene.leg_volume_points.points_generator.replace(
        x_min=cfg.foothold.sole_x[0], x_max=cfg.foothold.sole_x[1], x_num=10,
        y_min=cfg.foothold.sole_y[0], y_max=cfg.foothold.sole_y[1], y_num=5,
        z_min=-0.04, z_max=0.0, z_num=2,
    )
    cfg.commands.base_velocity = cfg.commands.base_velocity.replace(class_type=FootholdCrossingCommand)
    cfg.terminations.crossing_out_bound = TerminationTermCfg(func=mdp.foothold_course_out_of_bounds)
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.gap_crossing_levels, params={"strict": False})
    cfg.rewards.rewards = copy.deepcopy(cfg.rewards.rewards)
    cfg.rewards.rewards.foothold_margin = RewardTermCfg(func=mdp.foothold_margin, weight=-1.0)


@configclass
class G1Parkour23DofPlatformCourseEnvCfg(G1ParkourRoughEnvCfg):
    """Ten-platform training for the G1 23DoF robot."""

    foothold: FootholdCfg = FootholdCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        _configure_footholds(self)


@configclass
class G1Parkour23DofEnvCfg_PLAY(G1ParkourRoughEnvCfg_PLAY):
    """原 Parkour 混合地形的播放环境。"""

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        _configure_baseline_scene(self)
        # 沿用原项目播放时的地块数量与无墙设置。
        terrain = self.scene.terrain.terrain_generator
        terrain.num_rows = 4
        terrain.num_cols = 10
        for sub_terrain in terrain.sub_terrains.values():
            sub_terrain.wall_prob = [0.0, 0.0, 0.0, 0.0]
        self.commands.base_velocity.debug_vis = True


@configclass
class G1Parkour23DofPlatformCourseEnvCfg_PLAY(G1ParkourRoughEnvCfg_PLAY):
    """十平台专项模型的播放环境。"""

    foothold: FootholdCfg = FootholdCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        _configure_footholds(self)
        # 每个播放回合最长 60 秒；根部相对地形基准高度低于 0.5 米时终止。
        self.episode_length_s = 60.0
        self.terminations.root_height = TerminationTermCfg(
            func=mdp.root_height_below_env_origin_minimum, params={"minimum_height": 0.5}
        )
        # 使用 10 行地形，并允许初始地形等级覆盖 0～9。
        self.scene.terrain.terrain_generator.num_rows = 10
        self.scene.terrain.max_init_terrain_level = 9
