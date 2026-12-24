"""Event-driven Max-Plus gait reference for the shallow plank course."""

from __future__ import annotations

import torch
from isaaclab.utils import configclass


@configclass
class MaxPlusCfg:
    """参考时间单位为秒，按 55000 轮浅沟策略的步态做初始标定。"""

    mode: str = "adaptive"  # fixed / speed / adaptive (速度 + 路段)
    swing_s: float = 0.44
    stance_s: float = 0.56
    double_support_s: float = 0.06
    speed_slope: float = 0.6  # 相对 0.5 m/s，速度每增 0.1 m/s，参考摆动和支撑缩短 60 ms
    plank_extra_s: float = 0.04
    approach_m: float = 0.25
    min_command: float = 0.15
    min_forward_speed: float = 0.10
    sigma_s: float = 0.08
    miss_grace_s: float = 0.16
    event_weight: float = 0.50
    contact_weight: float = 0.10
    violation_weight: float = 0.25
    miss_weight: float = 0.15


class MaxPlusGait:
    """按环境跟踪下一事件，0/1/2/3 分别为 LO/LC/RO/RC，-1 表示等待首次离地。"""

    def __init__(self, cfg: MaxPlusCfg, num_envs, device):
        if cfg.mode not in ("fixed", "speed", "adaptive"):
            raise ValueError(f"Unknown Max-Plus mode: {cfg.mode}")
        if min(cfg.swing_s, cfg.stance_s, cfg.sigma_s) <= 0 or min(cfg.double_support_s, cfg.miss_grace_s) < 0:
            raise ValueError("Invalid Max-Plus timing constants")
        self.cfg = cfg
        self.contact = torch.zeros(num_envs, 2, device=device, dtype=torch.bool)
        self.last_touch = torch.full((num_envs, 2), -torch.inf, device=device)
        self.expected = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        self.due = torch.zeros(num_envs, device=device)
        self.score = torch.zeros_like(self.due)
        self.totals = torch.zeros(11, device=device)

    def reset(self, ids):
        self.contact[ids] = False
        self.last_touch[ids] = -torch.inf
        self.expected[ids] = -1
        self.due[ids] = 0
        self.score[ids] = 0

    def durations(self, speed, plank):
        cfg = self.cfg
        shift = torch.zeros_like(speed)
        if cfg.mode != "fixed":
            shift = cfg.speed_slope * (0.5 - speed.clamp(0.35, 0.65))
        if cfg.mode == "adaptive":
            shift += cfg.plank_extra_s * plank
        return cfg.swing_s + shift, cfg.stance_s + shift

    def update(self, now, on, off, enabled, speed, plank, advancing):
        """输入为已去抖的板面接触与释放信号；未确认切换时维持上次状态。"""
        cfg = self.cfg
        contact = (on | (self.contact & ~off)) & enabled[:, None]
        touchdown = contact & ~self.contact
        liftoff = self.contact & ~contact & enabled[:, None]
        self.contact.copy_(contact)
        swing_s, stance_s = self.durations(speed, plank)

        # 预报先于反馈。根据待发生事件和截止时刻，预测双支撑或指定侧摆动。
        phase = self.expected
        active = (phase >= 0) & enabled
        swinging = (phase % 2) == 1
        expect_single = swinging ^ (now >= self.due)
        left_air = expect_single & (phase < 2)
        right_air = expect_single & (phase >= 2)
        matches = (contact[:, 0] == ~left_air) & (contact[:, 1] == ~right_air)

        # 双脚可任选一侧起步。同帧先处理落地，再处理离地，双支撑时长可为 0。
        down = touchdown.any(1)
        up = liftoff.any(1)
        down_id = touchdown[:, 1].long() * 2 + 1
        up_id = liftoff[:, 1].long() * 2
        hit_down = active & down & (down_id == phase) & ~touchdown.all(1)
        down_error = now - self.due
        self.last_touch.masked_fill_(~active[:, None], -torch.inf)
        self.last_touch.copy_(torch.where(hit_down[:, None] & touchdown, now[:, None], self.last_touch))

        # 对侧落地后下一脚最早离地时间 = max(对侧落地 + 双支撑, 同侧落地 + 支撑)。
        # 首次同步时尚未知的同侧落地用 Max-Plus 零元 -∞ 表示。
        previous = torch.where(touchdown[:, 0], self.last_touch[:, 1], self.last_touch[:, 0])
        lift_due = torch.maximum(now + cfg.double_support_s, previous + stance_s)
        next_due = torch.where(hit_down, lift_due, self.due)
        next_phase = torch.where(hit_down, (phase + 1) % 4, phase)
        hit_up = active & up & (up_id == next_phase) & contact.any(1)
        up_error = now - next_due

        # 匹配时刻的高斯分数、提前量、错序和超时。每个预期事件最多漏记一次。
        wrong = active & ((down & ~hit_down) | (up & ~hit_up))
        late = active & (down_error > cfg.miss_grace_s)
        missed = late | wrong
        hits = hit_down.float() + hit_up.float()
        event = (
            hit_down * torch.exp(-0.5 * (down_error / cfg.sigma_s).square())
            + hit_up * torch.exp(-0.5 * (up_error / cfg.sigma_s).square())
        ) / hits.clamp_min(1)
        early = hit_down * (-down_error).relu() + hit_up * (-up_error).relu()
        violation = torch.where(wrong, 1.0, (early / cfg.sigma_s).clamp_max(1))
        positive = active & advancing & ~missed
        event = event * positive
        consistent = matches & positive
        self.score.copy_(
            cfg.event_weight * event + cfg.contact_weight * consistent
            - cfg.violation_weight * violation - cfg.miss_weight * missed
        )

        # 实际离地重排本脚落地，实际落地重排对侧离地。漏事件后等下一次合法切换重新同步。
        start = up & contact.any(1)
        keep = active & ~missed
        self.expected.copy_(torch.where(start, up_id + 1, torch.where(keep, next_phase, -1)))
        self.due.copy_(torch.where(start, now + swing_s, torch.where(keep, next_due, 0.0)))
        self.last_touch.masked_fill_(missed[:, None], -torch.inf)
        error = hit_down * down_error.abs() + hit_up * up_error.abs()
        early_count = (hit_down & (down_error < -1e-5)).float() + (hit_up & (up_error < -1e-5)).float()
        self.totals += torch.stack((
            active.float(), hits, error, (matches & active).float(), early_count,
            missed.float(), wrong.float(), self.score, event, consistent.float(), violation,
        )).sum(1)

    def consume(self):
        """每个日志窗口先汇总计数，再按事件或有效帧归一化。"""
        totals = self.totals.clone()
        self.totals.zero_()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        frames, hits, error, matches, early, missed, wrong, score, event, consistent, violation = totals.unbind()
        steps = frames.clamp_min(1)
        return {
            "active_frames": frames,
            "matched_events": hits,
            "event_mae_s": error / hits.clamp_min(1),
            "contact_match": matches / steps,
            "early_events": early,
            "missed_events": missed,
            "order_errors": wrong,
            "mean_score": score / steps,
            "event": event / steps,
            "contact": consistent / steps,
            "violation": violation / steps,
            "miss": missed / steps,
        }


def max_plus_timing(env):
    """奖励管理器统一应用外部权重及 dt。"""
    command = env.command_manager.get_term("base_velocity")
    command.sample_course()
    return command.gait.score
