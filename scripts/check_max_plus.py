"""浅沟任务 Max-Plus 时序与去抖后的双足接触边沿测试。"""

import torch

from instinctlab.tasks.parkour.mdp.max_plus import MaxPlusCfg, MaxPlusGait


def check_max_plus(device):
    # 两个对称组，前半左脚先抬，后半右脚先抬。
    n = 4096
    half = n // 2
    cfg = MaxPlusCfg(mode="fixed", swing_s=0.4, stance_s=0.6, double_support_s=0.06)
    gait = MaxPlusGait(cfg, n, device)
    all_envs = torch.ones(n, dtype=torch.bool, device=device)
    speed = torch.full((n,), 0.5, device=device)

    def tick(t, left, right, enabled=all_envs, advancing=all_envs):
        contact = torch.tensor([[left, right], [right, left]], device=device, dtype=torch.bool)
        contact = contact.repeat_interleave(half, dim=0)
        gait.update(torch.full_like(speed, t), contact, ~contact, enabled, speed, all_envs, advancing)
        torch.testing.assert_close(gait.score[:half], gait.score[half:])

    tick(0.0, True, True)
    assert not gait.score.any()
    tick(0.1, False, True)
    assert (gait.expected[:half] == 1).all() and (gait.expected[half:] == 3).all()
    torch.testing.assert_close(gait.due, torch.full_like(speed, 0.50))
    tick(0.50, True, True)
    exact = gait.score.clone()
    # 首次没有同侧落地历史，对侧落地 + 双支撑时间主导。
    torch.testing.assert_close(gait.due, torch.full_like(speed, 0.56))
    tick(0.56, True, False)
    tick(0.96, True, True)
    # max(0.96+0.06, 0.50+0.60) = 1.10，同侧支撑时间主导。
    torch.testing.assert_close(gait.due, torch.full_like(speed, 1.10))
    tick(1.10, False, True)
    tick(1.62, True, True)
    # 迟落地 120 ms，重排后 max(1.62+0.06, 0.96+0.60) = 1.68。
    assert (gait.score < exact).all()
    torch.testing.assert_close(gait.due, torch.full_like(speed, 1.68))
    tick(1.68, True, False)
    tick(1.76, True, False, advancing=~all_envs)
    assert not gait.score.any()
    tick(1.88, True, True)
    assert (gait.score < 0).all()
    previous = gait.consume()
    assert previous["early_events"] == n and previous["matched_events"] == 7 * n
    tick(2.50, True, True)
    assert (gait.score < 0).all()
    tick(2.52, True, True)
    assert not gait.score.any() and gait.consume()["missed_events"] == n

    tick(2.54, False, True)
    tick(2.94, True, False)  # 同帧换脚，双支撑时间不足
    stats = gait.consume()
    assert stats["matched_events"] == n * 2 and stats["early_events"] == n
    tick(3.34, True, True)
    tick(3.40, True, False)  # 同一脚重复抬起
    assert gait.consume()["order_errors"] == n
    gait.reset(slice(0, half))
    assert (gait.expected[:half] == -1).all() and (gait.expected[half:] >= 0).all()
    tick(3.42, True, True, enabled=~all_envs)
    assert not gait.score.any() and (gait.expected == -1).all()
    assert torch.isfinite(torch.stack(list(gait.consume().values()))).all()

    v = torch.tensor([0.35, 0.65, 0.65], device=device)
    plank = torch.tensor([False, False, True], device=device)
    for mode in ("fixed", "speed", "adaptive"):
        timing = MaxPlusGait(MaxPlusCfg(mode=mode), 3, device)
        swing, stance = timing.durations(v, plank)
        for duration in (swing, stance):
            assert (duration[0] > duration[1]) == (mode != "fixed")
            assert (duration[2] > duration[1]) == (mode == "adaptive")
    print("MAX_PLUS_OK", n, device, flush=True)
