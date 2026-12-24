"""浅沟专项物理、深度和原策略基线检查。只运行首回合，禁止写入原检查点目录。"""

import argparse
import json
import os
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--output", type=Path, default=Path(".environment/shallow-gap-review"))
parser.add_argument("--num_envs", type=int, default=40)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--baseline", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

try:
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from instinct_rl.modules import build_actor_critic
    from instinct_rl.utils.utils import get_subobs_size

    import instinctlab.tasks  # noqa: F401
    from check_max_plus import check_max_plus
    from check_shallow_contacts import check_shallow_contacts
    from check_shallow_depth import check_shallow_depth
    from check_shallow_geometry import check_shallow_geometry
    from evaluate_shallow_gap import evaluate_shallow_gap

    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    task = "Instinct-Parkour-Target-Amp-G1-23dof-ShallowGap-v0"
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.sim.enable_scene_query_support = True
    cfg.curriculum.terrain_levels = None
    play = parse_env_cfg(task.replace("-v0", "-Play-v0"))
    for scene in (cfg, play):
        course = scene.scene.terrain.terrain_generator.sub_terrains["square_gaps"]
        assert course.platform_count == 16 and course.gap_depth == (0.05, 0.05)
        assert course.gap_distance_range == (0.2, 0.2) and course.perlin_cfg is None
        assert scene.foothold.confirm_s == 0.04 and scene.foothold.top_tolerance == 0.015
    check_max_plus(cfg.sim.device)
    check_shallow_contacts(cfg, cfg.sim.device)
    for suffix in ("", "-Play", "-23dof", "-23dof-Play", "-23dof-PlatformCourse", "-23dof-PlatformCourse-Play"):
        other = parse_env_cfg(f"Instinct-Parkour-Target-Amp-G1{suffix}-v0")
        assert not hasattr(other.rewards.rewards, "gap_contact")
        assert not hasattr(other.rewards.rewards, "safe_gap_progress")
        assert not hasattr(other.rewards.rewards, "max_plus_timing")
        assert other.scene.terrain.terrain_generator.sub_terrains["square_gaps"].layout != "shallow_gap"
        if "PlatformCourse" in suffix:
            assert other.foothold.top_tolerance == 0.06
            assert other.scene.terrain.terrain_generator.size == (14., 2.)
        elif "23dof" in suffix:
            assert other.scene.terrain.terrain_generator.size == (8., 8.)
    env = InstinctRlVecEnvWrapper(gym.make(task, cfg=cfg))
    base = env.unwrapped
    cmd = base.command_manager.get_term("base_velocity")
    fmt = env.get_obs_format()
    dims = {k: int(get_subobs_size(v)) for k, v in fmt.items()}
    assert dims["policy"] == 5232 and dims["amp_policy"] == dims["amp_reference"] == 550 and env.num_actions == 23
    pc = load_cfg_from_registry(task, "instinct_rl_cfg_entry_point").policy.to_dict()
    model = build_actor_critic(pc.pop("class_name"), pc, fmt, env.num_actions, env.num_rewards).to(env.device).eval()
    state = torch.load(args.checkpoint, map_location=env.device, weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    report = {"checkpoint": str(args.checkpoint), "dimensions": dims, "actions": env.num_actions}
    with torch.inference_mode():
        base.reset(seed=args.seed)
        report["geometry"] = check_shallow_geometry(base)
        print("GEOMETRY_OK", flush=True)
        report["depth"] = check_shallow_depth(env, model, args.output)
        print("DEPTH_OK", report["depth"], flush=True)
        base.reset(seed=args.seed)
        obs, _ = env.get_observations()
        timing_sum = torch.zeros_like(cmd.gait.score)
        for i in range(100):
            action = model.act_inference(obs)
            obs, rew, done, info = env.step(action)
            assert torch.isfinite(obs).all() and torch.isfinite(rew).all() and torch.isfinite(action).all()
            timing = base.reward_manager._termwise_reward_buf["rewards"]["max_plus_timing"]
            assert not timing[~cmd.is_gap_env].any()
            timing_sum += timing.abs()
        assert timing_sum.sum() > 0 and cmd.gait.consume()["matched_events"] > 0
        assert cmd.footholds.counts["landings"].sum() > 0
        print("LANDINGS", cmd.footholds.counts["landings"].sum().item(), flush=True)
        cmd.consume_foothold_stats()
        # 只让首个木板环境与末尾普通环境超时，核对终止帧和各自的缓存。
        age = cmd.footholds.age.clone()
        base.episode_length_buf[[0, -1]] = base.max_episode_length - 1
        _, _, ended, _ = env.step(model.act_inference(obs))
        assert ended[0] and ended[-1]
        assert not cmd.footholds.age[ended.bool()].any()
        mask = ~ended.bool()
        torch.testing.assert_close(cmd.footholds.age[mask], age[mask] + 1)
        stats = cmd.consume_foothold_stats()
        assert stats["route_count"] == (cmd.is_gap_env & ended.bool()).sum()
        assert torch.isfinite(torch.stack(list(stats.values()))).all()
        assert not cmd.footholds.gap_violation[ended.bool()].any()
        assert (cmd.gait.expected[ended.bool()] == -1).all()
        assert not cmd.gait.contact[ended.bool()].any()
        if args.baseline:
            report["baseline"] = evaluate_shallow_gap(env, model, args.seed, args.output)
    (args.output / "validation.json").write_text(json.dumps(report, indent=2))
    print("SHALLOW_OK", flush=True)
    env.close()
except Exception:
    traceback.print_exc()
    os._exit(1)
finally:
    app.close()
