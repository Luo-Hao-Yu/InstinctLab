"""23DoF 浅沟木板专用判据。逐点地面接触仅用于训练和统计。"""

from typing import NamedTuple

import torch
from isaaclab.utils import configclass
from isaacsim.core.simulation_manager import SimulationManager

from .commands.gap_crossing_command import FootholdCrossingCommand
from .foothold import FootholdCfg, FootholdTracker
from .max_plus import MaxPlusGait


@configclass
class ShallowGapCfg(FootholdCfg):
    """板面和沟底分别设高度带，单位 m。两者须互不重叠。"""

    top_tolerance: float = 0.015
    bottom_tolerance: float = 0.015
    depth: float = 0.05
    confirm_s: float = 0.04
    release_s: float = 0.04
    contact_threshold: float = 5.0  # 每脚分区内向上的合力，N
    points_per_foot: int = 16  # 4 个球，每球可能同时触碰多个网格三角形


class FootContacts(NamedTuple):
    net: torch.Tensor  # (N, 2, 3) 整脚合力
    points: torch.Tensor  # (N, 2, K, 3) 地块局部坐标
    forces: torch.Tensor  # 同上，各接触点法向力向量，空位填零


class ShallowGapTracker(FootholdTracker):
    """复用原足底投影、踩边事件和严格支撑判据，浅沟按每个实际接触点分区。"""

    def __init__(self, cfg, num_envs, device, dt, ordered_gaps, platform_count):
        super().__init__(cfg, num_envs, device, dt)
        if cfg.bottom_tolerance + cfg.top_tolerance >= cfg.depth:
            raise ValueError("Shallow-gap top and bottom height bands must be disjoint")
        self.dt = dt
        self.gap_support = torch.zeros_like(self.active)
        self.in_stance = torch.zeros_like(self.active)
        self.gap_violation = torch.zeros_like(self.violated)
        self.no_gap_hold = torch.zeros_like(self.hold)
        self.no_gap_success = torch.zeros_like(self.violated)
        self.progress_event = torch.zeros_like(self.penalty)
        self.gap_cost = torch.zeros_like(self.penalty)
        self.ordered_gaps = ordered_gaps
        self.visited = torch.zeros_like(self.violated)
        self.ordinary_success = torch.zeros_like(self.violated)
        self.started = torch.zeros_like(self.violated)
        self.bad_gaps = torch.zeros(num_envs, platform_count - 1, device=device, dtype=torch.bool)
        self.side_ticks = torch.zeros_like(self.off_ticks)
        self.side_violation = torch.zeros_like(self.violated)
        extra = {key: torch.zeros_like(self.penalty) for key in (
            "all_landings", "gap_seconds", "safe_gaps", "suspect_foot_frames", "side_foot_frames",
            "overflow_foot_frames",
        )}
        self.counts.update(extra)
        self.episode_buffers += (
            self.gap_support, self.in_stance, self.gap_violation, self.no_gap_hold, self.no_gap_success,
            self.progress_event, self.gap_cost, self.visited, self.bad_gaps, self.side_ticks,
            self.ordinary_success, self.started, self.ordered_gaps,
            self.side_violation, *extra.values(),
        )

    def reset(self, ids):
        super().reset(ids)
        if hasattr(self, "wall"):
            for buf in (self.wall, self.side, self.toe_mixed, self.heel_mixed, self.suspected, self.touching_gap):
                buf[ids] = False

    def geometry(self, position, orientation, forces, bounds, half_width):
        """向上接触力按板面、沟内和侧边低地分别求和，避免混合接触被整脚布尔值遮蔽。"""
        margin, area, platform, spheres, above = self._projection(position, orientation, bounds, half_width)
        cfg = self.cfg
        points = forces.points
        # 将每个 PhysX 接触点匹配到最近的碰撞球，并检查该球最低点与实际地面高度。
        relative = points.unsqueeze(-2) - spheres.unsqueeze(-3)
        distance_sq, index = relative.square().sum(-1).min(-1)
        near = distance_sq <= (cfg.sphere_radius + max(cfg.top_tolerance, cfg.bottom_tolerance)) ** 2
        z = spheres[..., 2] - cfg.sphere_radius
        z_contact = z.gather(2, index)
        fz = forces.forces[..., 2]
        lateral = forces.forces[..., :2].norm(dim=-1)
        up = near & (fz > 0) & (fz >= cfg.min_vertical_ratio * lateral)
        self.wall = ((lateral > fz.abs()) & (lateral >= cfg.contact_threshold)).any(-1)

        # 台面与沟底沿 X 交替。相邻平台之间的开区间才是沟，两侧低地单列。
        x, y, h = points.unbind(-1)
        inside = y.abs() <= half_width
        left = bounds[:, None, None, :-1, 1]
        right = bounds[:, None, None, 1:, 0]
        between = (x[..., None] > left) & (x[..., None] < right)
        in_gap = between.any(-1) & inside
        floor = up & ((h + cfg.depth).abs() <= cfg.bottom_tolerance)
        floor &= (z_contact + cfg.depth).abs() <= cfg.bottom_tolerance
        deck = bounds.gather(1, platform[..., None].expand(-1, -1, 2))
        on_board = inside & (x >= deck[..., 0:1]) & (x <= deck[..., 1:2])
        on_board &= up & (h.abs() <= cfg.top_tolerance) & (z_contact.abs() <= cfg.top_tolerance)

        def loaded_at(mask):
            return torch.where(mask, fz, 0.0).sum(-1) >= cfg.contact_threshold

        top = above & loaded_at(on_board)
        low = floor & in_gap
        bottom = loaded_at(low)
        self.side = loaded_at(floor & ~inside)
        self.toe_mixed = top & bottom & (low & (index >= 2)).any(-1)
        self.heel_mixed = top & bottom & (low & (index < 2)).any(-1)
        self.touching_gap = (between & low.unsqueeze(-1)).any(dim=2)
        loaded = forces.net[..., 2] >= cfg.contact_threshold
        # 仅有整脚受力和球底接近沟底时标疑似，不把悬空或侧壁摩擦当成踩沟。
        sx = spheres[..., 0:1]
        over_gap = ((sx > left) & (sx < right)).any(-1) & (spheres[..., 1].abs() <= half_width)
        self.suspected = loaded & ~bottom & (over_gap & ((z + cfg.depth).abs() <= cfg.bottom_tolerance)).any(-1)
        self.rear_x = spheres[..., 0].amin(dim=(1, 2)) - cfg.sphere_radius
        return margin, area, platform, top, loaded, bottom

    def _in_contact(self, top, bottom):
        # 在混合接触或由板面滚向沟底的过程中，脚尚未真正离开地形。
        return top | bottom

    def _gap_events(self, eligible, top, bottom):
        """一次连续落脚只计一次。板面转入沟底或混合支撑均不会产生第二次落脚。"""
        gap = bottom & eligible
        self.gap_ticks.copy_(torch.where(gap, self.gap_ticks + 1, 0))
        self.gap_support.copy_(self.gap_ticks >= self.confirm)
        self.gap_cost.copy_(self.gap_support.float().sum(1))
        self.gap_violation |= self.gap_support.any(1)
        self.bad_gaps |= (self.touching_gap & self.gap_support[..., None]).any(1)
        self.side_ticks.copy_(torch.where(self.side & eligible, self.side_ticks + 1, 0))
        self.side_violation |= (self.side_ticks >= self.confirm).any(1)
        self.violated |= self.gap_violation | self.side_violation
        released = self.off_ticks >= self.release
        self.in_stance &= ~released
        self.seen_gap &= ~released
        stance = (top & self.active) | self.gap_support
        self.counts["all_landings"] += (stance & ~self.in_stance).sum(1)
        self.in_stance |= stance
        first = self.gap_support & ~self.seen_gap
        self.seen_gap |= self.gap_support
        # 以脚秒累计，确认时补计前面的去抖帧。奖励仅从确认帧开始。
        ticks = self.gap_support.long() + (self.gap_ticks == self.confirm).long() * (self.confirm - 1)
        self.counts["gap_seconds"] += ticks.sum(1) * self.dt
        self.counts["suspect_foot_frames"] += (self.suspected & eligible).sum(1)
        self.counts["side_foot_frames"] += (self.side & eligible).sum(1)
        return first

    def _update_progress(self, valid, confirmed, platform, bounds, stable):
        """两脚越过沟沿才结算该沟。即使本沟失分，后续安全跨越仍能获得奖励。"""
        clean = ~self.gap_support & ~self.side
        valid = valid & clean
        last = bounds.shape[1] - 1
        target = (self.ordered_gaps + 1).clamp_max(last)
        target_x = bounds[..., 0].gather(1, target[:, None]).squeeze(1)
        spoiled = self.bad_gaps.gather(1, (target - 1)[:, None]).squeeze(1)
        # 短板上前脚可能先离板。记住目标板有过连续支撑，等后脚离开沟沿才计数。
        on_target = platform == target[:, None]
        self.visited |= (confirmed & on_target).any(1)
        passed = self.started & self.visited & (self.rear_x > target_x) & (self.ordered_gaps < last)
        landed = (valid & on_target).any(1) & (~confirmed | valid).all(1)
        self.progress_event.copy_(passed & landed & ~spoiled & ~self.side_violation)
        self.counts["safe_gaps"] += self.progress_event
        self.ordered_gaps += passed.long()
        self.visited &= ~passed

        stable = stable & (self.ordered_gaps == last)
        super()._update_progress(valid, confirmed, platform, bounds, stable)
        both = (confirmed & clean & (platform == last)).all(1)
        self.no_gap_hold.copy_(torch.where(stable & both, self.no_gap_hold + 1, 0))
        self.ordinary_success |= self.no_gap_hold >= self.hold_steps
        self.no_gap_success.copy_(self.ordinary_success & ~(self.gap_violation | self.side_violation))


class ShallowGapCommand(FootholdCrossingCommand):
    """每脚一个地面过滤视图。避免对多个刚体过滤或使用平均接触点。"""

    def _make_tracker(self, env):
        return ShallowGapTracker(
            env.cfg.foothold, self.num_envs, self.device, env.step_dt, self.gaps_crossed, self.platform_count
        )

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        course = self.terrain.cfg.terrain_generator.sub_terrains["square_gaps"]
        self.start_length = course.start_length
        self.finish_length = course.finish_length
        self.gait = MaxPlusGait(env.cfg.max_plus, self.num_envs, self.device)
        # 足底模块使用 PhysX 顺序，时序模型固定使用左、右顺序。
        names = [self.robot.body_names[i] for i in self.feet_ids]
        self.gait_order = torch.tensor(
            [names.index(f"{side}_ankle_roll_link") for side in ("left", "right")], device=self.device
        )
        if course.gap_depth != (env.cfg.foothold.depth, env.cfg.foothold.depth):
            raise ValueError("Shallow-gap contact height must match the physical depth")
        capacity = env.cfg.foothold.points_per_foot
        self.slots = torch.arange(capacity, device=self.device)
        sim = SimulationManager.get_physics_sim_view()
        mesh = self.terrain.terrain_prim_paths[0] + "/mesh"
        self.views = []
        for foot in self.feet_ids:
            view = sim.create_rigid_contact_view(
                f"/World/envs/env_*/Robot/{self.robot.body_names[foot]}",
                filter_patterns=[mesh], max_contact_data_count=self.num_envs * capacity,
            )
            if view.sensor_count != self.num_envs or view.filter_count != 1:
                raise RuntimeError(f"Invalid shallow-gap foot/terrain filter: {mesh}")
            self.views.append(view)
        for key in ("completed", "clean_routes", "gap_violations"):
            self.totals[key] = torch.zeros((), device=self.device)

    def sample_course(self):
        """终止检查时读当前帧。后续奖励复用同一结果，重置前结算。"""
        if self._sample_step == self._env.common_step_counter:
            return
        self._sample_step = self._env.common_step_counter
        ft = self.footholds
        data = self.robot.data
        bounds = self.course_bounds[self.terrain.terrain_levels, self.terrain.terrain_types]
        root = data.root_pos_w - self.terrain.env_origins
        feet = data.body_pos_w[:, self.feet_ids] - self.terrain.env_origins[:, None]
        start = root[:, 0] - bounds[:, 0, 0]
        ft.started |= (
            self.is_gap_env & (ft.age == 0) & (start >= 0) & (start <= self.start_length)
            & (root[:, 1].abs() < self.platform_half_width)
        )
        # 末板和终点台连通，但只有到达终点台目标且实际双脚支撑才允许完成。
        finish = bounds[:, -1, 1:2]
        stable = (
            self.is_gap_env
            & ((self.pos_command_w[:, :2] - data.root_pos_w[:, :2]).norm(dim=1) < self.cfg.target_dis_threshold)
            & (feet[..., 0] > finish - self.finish_length).all(1)
            & (feet[..., 0] < finish - 0.15).all(1)
            & (feet[..., 1].abs() < self.platform_half_width - 0.06).all(1)
            & (data.projected_gravity_b[:, 2] < -0.9)
            & (root[:, 2] > 0.5)
            & (data.root_lin_vel_w[:, :2].norm(dim=1) < 0.25)
        )
        ft.update(feet, data.body_quat_w[:, self.feet_ids], self._foot_contacts(),
                  bounds, self.platform_half_width, self.is_gap_env, stable)
        self.goal_hold_time.copy_(ft.no_gap_hold * self._env.step_dt)
        self.metrics["crossing_success"].copy_(ft.ordinary_success)
        self.metrics["gaps_crossed"].copy_(self.gaps_crossed)
        # 只在木板路线有前进意图时调度。踩沟、侧面接触或到达末板时解除同步。
        speed = self.vel_command_b[:, 0]
        enabled = (
            ft.started & (ft.age > ft.warmup) & (speed > self.gait.cfg.min_command)
            & (self.gaps_crossed < self.platform_count - 1)
            & ~(ft.gap_support | ft.side | ft.wall).any(1)
        )
        self.gait.update(
            now=ft.age * self._env.step_dt,
            on=ft.on_ticks.index_select(1, self.gait_order) >= ft.confirm,
            off=ft.off_ticks.index_select(1, self.gait_order) >= ft.release,
            enabled=enabled,
            speed=speed,
            plank=root[:, 0] >= bounds[:, 0, 1] - self.gait.cfg.approach_m,
            advancing=data.root_lin_vel_b[:, 0] > self.gait.cfg.min_forward_speed,
        )

    def _foot_contacts(self):
        """按每个传感器的起始索引/点数还原 GPU 缓冲，过滤空位及无效点。"""
        points, forces = [], []
        for view in self.views:
            force, point, normal, _, count, start = view.get_contact_data(dt=self._env.physics_dt)
            self.footholds.counts["overflow_foot_frames"] += (count[:, 0] > len(self.slots)) & self.is_gap_env
            ids = start.long() + self.slots
            valid = (self.slots < count) & (ids >= 0) & (ids < force.shape[0])
            ids = ids.clamp(0, force.shape[0] - 1)
            points.append(torch.where(valid[..., None], point[ids], 0.0))
            forces.append(torch.where(valid[..., None], normal[ids] * force[ids], 0.0))
        local = torch.stack(points, dim=1) - self.terrain.env_origins[:, None, None, :]
        return FootContacts(super()._foot_contacts(), local, torch.stack(forces, dim=1))

    @property
    def no_gap_contact_success(self):
        return self.footholds.no_gap_success & self.completed

    @property
    def completed(self):
        return (self.metrics["crossing_success"] > 0) & ~self._env.termination_manager.terminated

    @property
    def safe_crossing_success(self):
        return self.no_gap_contact_success & super().safe_crossing_success

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.gait.reset(ids)
        manager = self._env.termination_manager
        done = manager.dones[ids] & self.is_gap_env[ids] & (self.footholds.age[ids] > 0)
        self.totals["completed"] += (done & self.completed[ids]).sum()
        self.totals["clean_routes"] += (done & self.no_gap_contact_success[ids]).sum()
        self.totals["gap_violations"] += (done & self.footholds.gap_violation[ids]).sum()
        return super().reset(env_ids)

    def _format_stats(self, data, minimum):
        stats = super()._format_stats(data, minimum)
        routes = data["routes"].clamp_min(1)
        stats.update(
            crossing_success=data["completed"] / routes,
            no_gap_contact_success=data["clean_routes"] / routes,
            gap_violation=data["gap_violations"] / routes,
            safe_gaps_crossed=data["safe_gaps"] / routes,
            gap_contact_duration_s=data["gap_seconds"] / routes,
            gap_contact_rate=data["gap_contacts"] / data["all_landings"].clamp_min(1),
            all_landing_count=data["all_landings"],
            suspect_foot_frames=data["suspect_foot_frames"],
            side_foot_frames=data["side_foot_frames"],
            overflow_foot_frames=data["overflow_foot_frames"],
        )
        return stats


def gap_contact(env):
    """已确认的沟底支撑脚数，权重和 dt 由奖励管理器统一应用。"""
    command = env.command_manager.get_term("base_velocity")
    command.sample_course()
    return command.footholds.gap_cost


def safe_gap_progress(env):
    """每道沟最多一个有效脉冲。"""
    command = env.command_manager.get_term("base_velocity")
    command.sample_course()
    return command.footholds.progress_event


def shallow_gap_levels(env, env_ids):
    """固定高度；低等级允许部分沟失分，最高等级要求全程无踩沟。"""
    cmd = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    route = cmd.is_gap_env[env_ids]
    complete = env.episode_length_buf[env_ids] > 0
    tracking = cmd.metrics["tracking_exp_vel_xy"][env_ids]
    level = terrain.terrain_levels[env_ids]
    clean = cmd.no_gap_contact_success[env_ids]
    # 低等级按安全跨越数递增门槛，避免用全程 3 cm 余量硬卡早期训练。
    enough = cmd.footholds.counts["safe_gaps"][env_ids] >= level + 1
    passed = clean | (cmd.completed[env_ids] & enough & (level < terrain.max_terrain_level - 1))
    promote = torch.where(route, passed, tracking > 0.6)
    demote = torch.where(route, ~passed, tracking < 0.3)
    terrain.update_env_origins(env_ids, promote & complete, demote & complete)
    return terrain.terrain_levels.float().mean()
