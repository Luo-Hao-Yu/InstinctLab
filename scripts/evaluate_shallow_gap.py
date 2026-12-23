"""在同一批固定 5 cm 木板上评估首回合，提供给 check_shallow_gap.py 调用。"""

import json
from pathlib import Path

import torch


@torch.inference_mode()
def evaluate_shallow_gap(env, model, seed, output: Path):
    """保留训练随机化，按板面落脚、全部落脚和路线分别累计。"""
    base = env.unwrapped
    base.reset(seed=seed)
    obs, _ = env.get_observations()
    cmd = base.command_manager.get_term("base_velocity")
    ft = cmd.footholds
    robot = base.scene["robot"]
    live = cmd.is_gap_env.clone()
    total_time = torch.zeros_like(ft.penalty)
    goal_time = torch.zeros_like(total_time)
    max_x = torch.full_like(total_time, -torch.inf)
    target = (cmd.pos_command_w - base.scene.terrain.env_origins)[:, 0].clone()
    initial = (robot.data.root_pos_w - base.scene.terrain.env_origins)[:, 0].clone()
    speed = cmd.max_command_b[:, 0].clone()
    assert (initial[live] + 7.3).abs().max() < 0.026 and (target[live] - 8.3).abs().max() < 0.026
    end = {}
    original_reset = cmd.reset

    def capture(env_ids):
        # 已经结束的环境仍会自动重置，只截取首回合终止帧，先于指令历史清零。
        ids = env_ids[live[env_ids]]
        manager = base.termination_manager
        values = dict(
            ft.counts, gaps=cmd.gaps_crossed, minimum=ft.minimum, complete=cmd.completed,
            no_gap=cmd.no_gap_contact_success, strict=cmd.safe_crossing_success, gap_violation=ft.gap_violation,
            side_violation=ft.side_violation, violation=ft.violated, failed=manager.terminated,
        )
        for name in manager.active_terms:
            values[name] = manager.get_term(name)
        for name, value in values.items():
            if name not in end:
                end[name] = torch.zeros_like(value)
            end[name][ids] = value[ids]
        return original_reset(env_ids)

    cmd.reset = capture
    finite = torch.ones((), device=env.device, dtype=torch.bool)
    terms = ("gap_contact", "safe_gap_progress", "foothold_margin", "volume_points_penetration",
             "track_lin_vel_xy_exp", "is_alive", "action_rate_l2", "dont_wait")
    costs = {k: torch.zeros_like(total_time) for k in terms}
    try:
        for step in range(base.max_episode_length):
            action = model.act_inference(obs)
            obs, rew, done, _ = env.step(action)
            finite &= torch.isfinite(obs).all() & torch.isfinite(action).all() & torch.isfinite(rew).all()
            total_time += live * base.step_dt
            for key in terms:
                costs[key] += live * base.reward_manager._termwise_reward_buf["rewards"][key] * base.step_dt
            live &= ~done.bool()
            x = (robot.data.root_pos_w - base.scene.terrain.env_origins)[:, 0]
            max_x = torch.where(live, torch.maximum(max_x, x), max_x)
            reached = live & (goal_time == 0) & (cmd.metrics["crossing_success"] > 0)
            goal_time = torch.where(reached, total_time, goal_time)
            if step % 500 == 0:
                print("BASELINE", step, "active", int(live.sum()), "max x", float(max_x.max()), flush=True)
    finally:
        cmd.reset = original_reset
    assert finite and not live.any()
    mask = cmd.is_gap_env
    final = {k: v[mask] for k, v in end.items()}
    assert not (final["strict"] & ~final["no_gap"]).any() and not (final["no_gap"] & ~final["complete"]).any()
    assert (final["gap_contacts"] <= final["all_landings"]).all()
    assert (final["safe_gaps"] <= final["gaps"]).all()
    success = final["complete"]
    times = torch.where(goal_time > 0, goal_time, total_time)[mask]
    falls = final["root_height"] | final["bad_orientation"] | final["base_contact"]
    def ratio(key, denominator):
        return float(final[key].sum() / final[denominator].sum().clamp_min(1))

    result = dict(
        seed=seed, routes=int(mask.sum()), all_15=int((final["gaps"] == 15).sum()),
        complete=int(success.sum()), no_gap=int(final["no_gap"].sum()), strict=int(final["strict"].sum()),
        mean_gaps=float(final["gaps"].float().mean()), mean_safe_gaps=float(final["safe_gaps"].mean()),
        gap_contacts=int(final["gap_contacts"].sum()), all_landings=int(final["all_landings"].sum()),
        gap_contact_rate=ratio("gap_contacts", "all_landings"), gap_violation=int(final["gap_violation"].sum()),
        gap_seconds_per_route=float(final["gap_seconds"].mean()), top_landings=int(final["landings"].sum()),
        edge_rate=ratio("edge_steps", "landings"), partial_rate=ratio("partial_steps", "landings"),
        area_fraction=ratio("area_sum", "landings"), margin_m=ratio("margin_sum", "support_frames"),
        mean_time_s=float(times[success].mean()) if success.any() else None,
        falls=int(falls.sum()), out_of_bounds=int((final["terrain_out_bound"] | final["crossing_out_bound"]).sum()),
        failed=int(final["failed"].sum()), overflow=int(final["overflow_foot_frames"].sum()),
        suspect_frames=int(final["suspect_foot_frames"].sum()), side_frames=int(final["side_foot_frames"].sum()),
        weighted_step_mean={k: float(v[mask].sum() * base.step_dt / total_time[mask].sum()) for k, v in costs.items()},
    )
    final.update(speed=speed[mask], time=total_time[mask], goal_time=times, initial_x=initial[mask], max_x=max_x[mask])
    table = {k: v.tolist() for k, v in final.items()}
    rows = [dict(zip(table, row)) for row in zip(*table.values())]
    for row in rows:
        if not row["support_frames"]:
            row["minimum"] = None
        if not row["complete"]:
            row["goal_time"] = None
    (output / "episodes.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print("BASELINE_OK", json.dumps(result), flush=True)
    return result
