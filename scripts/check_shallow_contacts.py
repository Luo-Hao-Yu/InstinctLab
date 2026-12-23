"""浅沟专项的向量化接触、部分重置、奖励与成功判据测试。"""

import math
from types import SimpleNamespace

import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

from instinctlab.tasks.parkour.mdp.shallow_gap import FootContacts, ShallowGapCommand, ShallowGapTracker


def check_shallow_contacts(cfg, device):
    """构造与 URDF 一致的碰撞球和逐点力，覆盖双脚、俯仰混合接触及去抖。"""
    n = 4096
    progress = torch.zeros(n, device=device, dtype=torch.long)
    ft = ShallowGapTracker(cfg.foothold, n, device, 0.02, progress, 16)
    left = torch.arange(16, device=device) * 0.8 - 5.3
    bounds = torch.stack((left, left + 0.6), dim=1)
    bounds[0, 0], bounds[-1, 1] = -9.3, 9.3
    bounds = bounds.expand(n, -1, -1)
    pos = torch.tensor([-7.3, 0., .035], device=device).expand(n, 2, 3).clone()
    quat = torch.zeros(n, 2, 4, device=device)
    quat[..., 0] = 1
    route = torch.ones_like(progress, dtype=torch.bool)
    route[9] = False
    stable = torch.zeros_like(route)
    force = torch.zeros(n, 2, 4, 3, device=device)
    force[..., 2] = 30

    def tick(steps=1):
        # 使用四个碰撞球最低点产生接触，姿态绕 y 轴旋转时脚尖与脚跟可相差 5 cm。
        points = ft.spheres @ matrix_from_quat(quat).transpose(-1, -2) + pos.unsqueeze(2)
        points[..., 2] -= cfg.foothold.sphere_radius
        raw = FootContacts(force.sum(dim=2), points, force)
        for _ in range(steps):
            ft.update(pos, quat, raw, bounds, 0.45, route, stable)

    ft.started.copy_(route)
    tick(ft.warmup + 3)
    assert not ft.gap_cost.any() and not ft.counts["all_landings"].any()
    pos[1, 0] = torch.tensor([-4.635, 0, -.015], device=device)
    pos[2, 0, 0], pos[3, 0, 0] = -4.73, -4.49
    pitch = math.asin(.05 / .17)
    for idx, angle, high in ((2, pitch, -.05), (3, -pitch, .12)):
        angles = torch.tensor([0., angle, 0.], device=device)
        quat[idx, 0] = quat_from_euler_xyz(*angles.unbind())
        pos[idx, 0, 2] = .005 + .03 * math.cos(angle) + high * math.sin(angle)
    pos[4, 0, 0], pos[4, 0, 2] = -4.635, .15
    force[4, 0] = 0
    pos[5] = pos[1, 0].clone()
    pos[6, 0, 0], pos[6, 0, 2] = -4.635, -.015
    force[6, 0, :, 0] = 100
    pos[7, 0, 1], pos[7, 0, 2] = .6, -.015
    pos[8, 0] = pos[1, 0]
    force[8, 0] = 0
    pos[9] = pos[5]
    tick()
    assert not ft.gap_cost.any()
    tick()
    assert ft.gap_cost[:10].tolist() == [0, 1, 1, 1, 0, 2, 0, 0, 0, 0]
    assert ft.toe_mixed[2, 0] and ft.heel_mixed[3, 0]
    assert ft.wall[6, 0] and ft.side[7, 0] and not ft.gap_violation[7]
    assert ft.counts["gap_contacts"][5] == ft.counts["all_landings"][5] == 2
    assert ft.counts["all_landings"][2] == 1
    tick(4)
    assert ft.gap_cost[1] == 1 and ft.counts["gap_contacts"][1] == 1
    force[1, 0] = 0
    tick()
    force[1, 0, :, 2] = 30
    tick(2)
    assert ft.counts["gap_contacts"][1] == ft.counts["all_landings"][1] == 1
    assert ft.counts["gap_seconds"][1].isclose(torch.tensor(.16, device=device))
    ft.reset(torch.tensor([5], device=device))
    assert ft.gap_violation[1] and not ft.gap_violation[5] and ft.gap_cost[5] == 0

    # 已踩入第一道沟的环境即使恢复，也只能领取之后 14 道的奖励。
    pos[:] = torch.tensor([-7.3, 0, .035], device=device)
    quat.zero_()
    quat[..., 0] = 1
    force.zero_()
    tick(2)
    force[..., 2] = 30
    for deck in range(1, 16):
        pos[..., 0] = bounds[0, deck].mean()
        tick()
        assert not ft.progress_event.any()
        tick()
        assert progress[0] == deck
        assert ft.progress_event[0] == 1 and ft.progress_event[1] == int(deck > 1)
        tick(2)
        assert not ft.progress_event.any()
        if deck == 1:
            pos[..., 0] = -7.3
            tick(2)
            pos[..., 0] = bounds[0, deck].mean()
            tick(2)
            assert not ft.progress_event.any()
        if deck == 14:
            stable.copy_(route)
            tick(51)
            assert not ft.no_gap_success.any() and not ft.ordinary_success.any()
            stable.zero_()
    assert ft.counts["safe_gaps"][0] == 15 and ft.counts["safe_gaps"][1] == 14
    stable.copy_(route)
    tick(49)
    assert not ft.no_gap_success.any()
    tick(2)
    assert ft.no_gap_success[0] and ft.success[0] and not ft.no_gap_success[1]
    assert ft.gap_violation[1] and not ft.success[1]
    cmd = object.__new__(ShallowGapCommand)
    cmd._debug_vis_handle = None
    cmd._env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros_like(route)))
    cmd.footholds = ft
    cmd.metrics = {"crossing_success": stable.float()}
    assert cmd.completed[1] and not cmd.no_gap_contact_success[1] and cmd.safe_crossing_success[0]
    cmd._env.termination_manager.terminated[0] = True
    assert not cmd.no_gap_contact_success[0] and not cmd.safe_crossing_success[0]
    ft.reset(slice(None))
    assert not ft.gap_violation.any() and not ft.counts["all_landings"].any() and not ft.bad_gaps.any()
    print("SHALLOW_CONTACTS_OK", n, flush=True)
