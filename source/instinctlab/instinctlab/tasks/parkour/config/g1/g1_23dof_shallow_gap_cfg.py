"""G1 23DoF 浅沟木板。训练和回放共用原始 5 cm 地形与相机链路。"""

import copy

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from instinctlab.tasks.parkour.mdp.max_plus import MaxPlusCfg, max_plus_timing
from instinctlab.tasks.parkour.mdp.shallow_gap import (
    ShallowGapCfg,
    ShallowGapCommand,
    gap_contact,
    safe_gap_progress,
    shallow_gap_levels,
)
from instinctlab.terrains import ShallowGapTerrainCfg

from .g1_23dof_parkour_target_amp_cfg import (
    G1Parkour23DofPlatformCourseEnvCfg,
    G1Parkour23DofPlatformCourseEnvCfg_PLAY,
)


def _configure_shallow(cfg):
    # 独立复制专项场景，原十平台及混合地形继续使用各自的网格。
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    gen.size = (20.0, 2.0)
    gen.sub_terrains["square_gaps"] = ShallowGapTerrainCfg(
        proportion=0.7,
        gap_depth=(cfg.foothold.depth, cfg.foothold.depth),
        wall_prob=[0.0] * 4,
        flat_patch_sampling=gen.sub_terrains["square_gaps"].flat_patch_sampling,
    )
    cfg.scene.terrain.terrain_generator = gen
    cfg.commands.base_velocity = cfg.commands.base_velocity.replace(class_type=ShallowGapCommand)
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=shallow_gap_levels)
    # 50 Hz 下每只脚每步 -0.2，每道安全跨越只奖励一次 +0.5。
    cfg.rewards.rewards.gap_contact = RewardTermCfg(func=gap_contact, weight=-10.0)
    cfg.rewards.rewards.safe_gap_progress = RewardTermCfg(func=safe_gap_progress, weight=25.0)
    # 50 Hz 下单步最多 +0.00012，设为 0 可保留同口径时序监测做基线。
    cfg.rewards.rewards.max_plus_timing = RewardTermCfg(func=max_plus_timing, weight=0.01)


@configclass
class G1ShallowGapEnvCfg(G1Parkour23DofPlatformCourseEnvCfg):
    foothold: ShallowGapCfg = ShallowGapCfg()
    max_plus: MaxPlusCfg = MaxPlusCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_shallow(self)


@configclass
class G1ShallowGapPlayCfg(G1Parkour23DofPlatformCourseEnvCfg_PLAY):
    foothold: ShallowGapCfg = ShallowGapCfg()
    max_plus: MaxPlusCfg = MaxPlusCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_shallow(self)
