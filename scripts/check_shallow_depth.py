"""Inspect the shallow-gap camera and the actual policy CNN input during a rollout."""

from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import quat_apply
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def _plot_depth(output, raw, cnn, heights, delay):
    """仅绘图时使用色标，训练传感器和网络输入均保持原值。"""
    fig = Figure(figsize=(12, 9), layout="constrained")
    grid = fig.add_gridspec(4, 4, height_ratios=[1.6, 1.6, 1, 1])
    ax = fig.add_subplot(grid[:2, :2])
    image = ax.imshow(raw, cmap="viridis", vmin=0, vmax=2.5, interpolation="nearest")
    ax.add_patch(Rectangle((15.5, 17.5), 32, 18, ec="white", fill=False, ls="--", lw=1.5))
    ax.set_title("Raw depth 64 × 36   |   dashed = policy crop")
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.78, label="Axial depth (m), display cap 2.5")
    ax = fig.add_subplot(grid[:2, 2:])
    image = ax.imshow(heights, cmap="cividis", vmin=-5, vmax=0, interpolation="nearest")
    ax.set_title("Reconstructed terrain height in the crop")
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.78, label="Height (cm) relative to board top")
    axes = []
    for i, frame in enumerate(cnn):
        ax = fig.add_subplot(grid[2 + i // 4, i % 4])
        axes.append(ax)
        image = ax.imshow(frame, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Input {i + 1}   |   {(7 - i) * 100 + delay * 20} ms ago")
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.6, label="CNN input 8 × 18 × 32, normalized")
    fig.savefig(output / "shallow_depth.png", dpi=160)


@torch.inference_mode()
def check_shallow_depth(env, model, output: Path) -> dict:
    """在标准 20 cm 浅沟路线自然行走，核对原始深度、真实地形高度及实际卷积输入。"""
    base = env.unwrapped
    camera = base.scene["camera"]
    command = base.command_manager.get_term("base_velocity")
    terrain = base.scene.terrain
    bounds = command.course_bounds[terrain.terrain_levels, terrain.terrain_types]
    left, right = bounds[:, 0, 1], bounds[:, 1, 0]
    routes = command.is_gap_env & ((right - left - 0.20).abs() < 1e-4)
    assert routes.any(), "Depth check requires a fixed 20 cm gap."
    assert abs(base.step_dt - 0.02) < 1e-6
    assert tuple(env.get_obs_format()["policy"]["depth_image"]) == (8, 18, 32)
    assert tuple(camera.cfg.noise_pipeline) == ("crop_and_resize", "gaussian_blur", "depth_normalization")
    obs, _ = env.get_observations()

    # 筛选第一道沟底和前后板面同时进入裁剪区的首个画面。绕开自动重置首帧。
    for step in range(1, 301):
        obs, _, _, _ = env.step(model.act_inference(obs))
        if step < 37 or camera.ray_hits_w.shape[0] != env.num_envs:
            continue
        crop_hits = camera.ray_hits_w.view(-1, 36, 64, 3)[:, 18:, 16:48] - terrain.env_origins[:, None, None, :]
        x, y, z = crop_hits.unbind(-1)
        center = (y.abs() < 0.4) & routes[:, None, None] & (base.episode_length_buf[:, None, None] >= 37)
        gap = center & (z < 0.02) & (x > left[:, None, None] + 0.005) & (x < right[:, None, None] - 0.005)
        deck = center & (z.abs() < 0.002)
        hits = (gap & ((z + 0.05).abs() < 0.002)).sum((1, 2))
        both_sides = (deck & (x < left[:, None, None])).any((1, 2)) & (deck & (x > right[:, None, None])).any((1, 2))
        scores = hits * both_sides
        if scores.max() >= 20:
            break
    else:
        raise AssertionError("No first gap with both adjacent decks in the CNN crop during the first 6 s.")

    i = int(scores.argmax())
    raw = camera.data.output["distance_to_image_plane"][i, ..., 0].clone()
    assert raw.shape == (36, 64) and torch.isfinite(raw).all()
    # 深度是沿相机前轴的距离，须用每条归一化射线的前轴分量还原斜距。
    rays = camera.ray_directions[i].reshape(36, 64, 3)
    relative = rays * (raw / rays[..., 0])[..., None]
    camera_local = camera.data.pos_w[i] - terrain.env_origins[i]
    orientation = camera.data.quat_w_world[i].expand(36, 64, 4)
    points = (quat_apply(orientation, relative) + camera_local)[18:, 16:48]
    mask = deck[i] | gap[i]
    torch.testing.assert_close(points[mask], crop_hits[i][mask], atol=1e-4, rtol=0)
    z = points[..., 2]
    torch.testing.assert_close(z[gap[i]], torch.full_like(z[gap[i]], -0.05), atol=0.002, rtol=0)
    torch.testing.assert_close(z[deck[i]], torch.zeros_like(z[deck[i]]), atol=0.002, rtol=0)
    heights = (100 * z).masked_fill(z.abs() > 0.06, torch.nan).cpu().numpy()

    # 从首层卷积直接截取输入。传感器有 0/1 帧延迟，按实际数据匹配原始帧。
    conv = next(layer for layer in model.encoders.modules() if isinstance(layer, torch.nn.Conv2d))
    captured = []
    hook = conv.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0][i].clone()))
    try:
        actions = model.act_inference(obs)
        processed = camera.data.output["distance_to_image_plane_noised"][i, ..., 0].clone()
        delay = int(not torch.equal(captured[-1][-1], processed))
        if delay:
            obs, _, done, _ = env.step(actions)
            assert not done[i]
            model.act_inference(obs)
        cnn = captured[-1]
    finally:
        hook.remove()
    history = camera.data.output["distance_to_image_plane_noised_history"][i, ..., 0]
    assert cnn.shape == (8, 18, 32) and history.shape == (37, 18, 32)
    assert torch.isfinite(cnn).all() and cnn.min() >= 0 and cnn.max() <= 1
    torch.testing.assert_close(cnn, history[1 - delay :: 5], atol=0, rtol=0)
    torch.testing.assert_close(cnn[-1], processed, atol=0, rtol=0)
    # 重放既有管线，验证原始 5 cm 画面经裁剪、模糊、归一化后进入网络。
    replay = camera.apply_noise_pipeline(raw[None, ..., None], env_ids=[i])
    torch.testing.assert_close(cnn[-1], replay[0, ..., 0], atol=1e-5, rtol=0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "shallow_depth.npz",
        raw_m=raw.cpu().numpy(),
        cnn=cnn.cpu().numpy(),
        crop_xyz_m=points.cpu().numpy(),
        first_gap_mask=gap[i].cpu().numpy(),
        delay_frames=delay,
    )
    _plot_depth(output, raw.cpu().numpy(), cnn.cpu().numpy(), heights, delay)
    return {
        "env": i,
        "camera_step": step,
        "delay_frames": delay,
        "raw_shape": list(raw.shape),
        "cnn_shape": list(cnn.shape),
        "first_gap_width_m": float(right[i] - left[i]),
        "bottom_pixels_in_crop": int(scores[i]),
        "deck_z_m": float(z[deck[i]].median()),
        "gap_z_m": float(z[gap[i]].median()),
        "cnn_replay_max_abs_error": float((cnn[-1] - replay[0, ..., 0]).abs().max()),
    }
