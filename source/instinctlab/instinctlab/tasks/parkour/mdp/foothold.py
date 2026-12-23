"""Geometric support and contact events for the 23DoF platform course only."""

from __future__ import annotations

import math

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat


@configclass
class FootholdCfg:
    # Measured length 0.20 m. Ankle offset (+38 mm) and width are initial STL
    # estimates; calibrate on the physical sole. These are NOT collision shapes.
    sole_x: tuple[float, float] = (-0.062, 0.138)
    sole_y: tuple[float, float] = (-0.038, 0.038)
    sole_z: float = -0.035  # URDF sphere bottom; STL minimum -0.03541 m
    # Physical sphere proxies are independent of the virtual sole envelope.
    sphere_centers: tuple = (
        (-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)
    )
    sphere_radius: float = 0.005
    area_grid: tuple[int, int] = (20, 10)
    safe_margin: float = 0.03
    min_area_fraction: float = 0.90
    contact_threshold: float = 5.0  # upward force in N
    top_tolerance: float = 0.06  # nominal deck height, including Perlin variation
    min_vertical_ratio: float = 1.0  # upward / horizontal contact force
    confirm_s: float = 0.06
    release_s: float = 0.04
    initial_settle_s: float = 0.20


class FootholdTracker:
    """All state is batched by environment, then foot. Lengths in meters."""

    def __init__(self, cfg: FootholdCfg, num_envs, device, dt):
        self.cfg = cfg
        self.confirm = max(1, math.ceil(cfg.confirm_s / dt))
        self.release = max(1, math.ceil(cfg.release_s / dt))
        self.warmup = math.ceil(cfg.initial_settle_s / dt)
        self.hold_steps = math.ceil(1.0 / dt)

        # Uniform cell centers estimate the projected fraction. For a rigid plane
        # the projection Jacobian is constant and cancels in the ratio.
        def centers(extent, count):
            start, end = extent
            return start + (torch.arange(count, device=device) + 0.5) * ((end - start) / count)

        x, y = cfg.sole_x, cfg.sole_y
        self.cells = torch.cartesian_prod(centers(x, cfg.area_grid[0]), centers(y, cfg.area_grid[1]))
        self.corners = torch.tensor([[i, j, cfg.sole_z] for i in x for j in y], device=device)
        # Centers of the four physical collision spheres in each ankle_roll_link.
        self.spheres = torch.tensor(cfg.sphere_centers, device=device)
        self.age = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.progress = torch.zeros_like(self.age)
        self.hold = torch.zeros_like(self.age)
        self.success = torch.zeros_like(self.age, dtype=torch.float)
        self.penalty = torch.zeros_like(self.success)
        self.minimum = torch.full_like(self.success, torch.inf)
        self.active = torch.zeros(num_envs, 2, device=device, dtype=torch.bool)
        self.armed = torch.zeros_like(self.active)
        self.off_ticks = torch.zeros_like(self.active, dtype=torch.long)
        self.on_ticks = torch.zeros_like(self.off_ticks)
        self.edge_ticks = torch.zeros_like(self.off_ticks)
        self.partial_ticks = torch.zeros_like(self.off_ticks)
        self.gap_ticks = torch.zeros_like(self.off_ticks)
        self.gap_off = torch.zeros_like(self.off_ticks)
        self.invalid_ticks = torch.zeros_like(self.off_ticks)
        self.stance_samples = torch.zeros_like(self.off_ticks)
        self.stance_area = torch.zeros_like(self.active, dtype=torch.float)
        self.seen_edge = torch.zeros_like(self.active)
        self.seen_partial = torch.zeros_like(self.active)
        self.seen_gap = torch.zeros_like(self.active)
        self.last_platform = torch.full_like(self.off_ticks, -1)
        self.counts = {key: torch.zeros_like(self.success) for key in (
            "landings", "edge_steps", "partial_steps", "gap_contacts", "support_frames", "margin_sum", "area_sum"
        )}
        self.violated = torch.zeros_like(self.age, dtype=torch.bool)
        self.episode_buffers = (
            self.age, self.progress, self.hold, self.success, self.penalty, self.active, self.off_ticks, self.on_ticks,
            self.edge_ticks, self.partial_ticks, self.gap_ticks, self.seen_edge, self.seen_partial, self.seen_gap,
            self.violated, self.armed, self.gap_off, self.invalid_ticks, self.stance_samples, self.stance_area,
            *self.counts.values(),
        )

    def reset(self, ids):
        for buf in self.episode_buffers:
            buf[ids] = 0
        self.minimum[ids] = torch.inf
        self.last_platform[ids] = -1

    def _projection(self, position, orientation, bounds, half_width):
        """Positions are tile-relative; orientations are world wxyz (tiles have parallel axes)."""
        rotation = matrix_from_quat(orientation)
        corners = self.corners @ rotation.transpose(-1, -2) + position.unsqueeze(2)
        spheres = self.spheres @ rotation.transpose(-1, -2) + position.unsqueeze(2)
        # Pick ONE deck per foot. Prefer the one under the low physical spheres.
        # This also handles a heel on one deck and a toe over a short gap.
        sphere_bottom = spheres[..., 2] - self.cfg.sphere_radius
        near_top = sphere_bottom.abs() <= self.cfg.top_tolerance
        inside_y = spheres[..., 1].abs() <= half_width
        x = spheres[..., 0, None]
        above = (x >= bounds[:, None, None, :, 0]) & (x <= bounds[:, None, None, :, 1])
        hits = (above & (near_top & inside_y).unsqueeze(-1)).sum(dim=2)
        center_x = corners[..., 0].mean(-1)
        distance = (center_x.unsqueeze(-1) - bounds.mean(-1).unsqueeze(1)).abs()
        platform = (hits * 2.0 - distance.clamp_max(1.0)).argmax(-1)
        left, right = bounds.gather(1, platform.unsqueeze(-1).expand(-1, -1, 2)).unbind(-1)
        xs = corners[..., 0]
        longitudinal = torch.minimum(xs.amin(-1) - left, right - xs.amax(-1))
        margin = torch.minimum(longitudinal, half_width - corners[..., 1].abs().amax(-1))
        # Use the same deck for every area sample, including on 10 cm gaps.
        xy = self.cells @ rotation[..., :2, :2].transpose(-1, -2)
        xy += (position[..., :2] + self.cfg.sole_z * rotation[..., :2, 2]).unsqueeze(2)
        inside = (xy[..., 0] >= left[..., None]) & (xy[..., 0] <= right[..., None])
        area = (inside & (xy[..., 1].abs() <= half_width)).float().mean(-1)
        return margin, area, platform, spheres, (rotation[..., 2, 2] > 0) & (hits.amax(-1) > 0)

    def geometry(self, position, orientation, forces, bounds, half_width):
        margin, area, platform, spheres, above_deck = self._projection(position, orientation, bounds, half_width)
        # Reject predominantly horizontal wall loads, inverted feet and bottom contacts.
        loaded = forces[..., 2] >= self.cfg.contact_threshold
        vertical = forces[..., 2] >= self.cfg.min_vertical_ratio * forces[..., :2].norm(dim=-1)
        top = loaded & vertical & above_deck
        sphere_bottom = spheres[..., 2] - self.cfg.sphere_radius
        bottom = loaded & vertical & (sphere_bottom.amin(-1) < -self.cfg.top_tolerance) & ~top
        return margin, area, platform, top, loaded, bottom

    def update(self, position, orientation, forces, bounds, half_width, is_gap, stable):
        margin, area, platform, top, loaded, bottom = self.geometry(position, orientation, forces, bounds, half_width)
        self.age += 1
        eligible = is_gap[:, None] & (self.age[:, None] > self.warmup)
        # Ignore spawn contacts on deck zero until the foot has lifted.
        self.off_ticks.copy_(torch.where(eligible & ~self._in_contact(top, bottom), self.off_ticks + 1, 0))
        self.armed |= eligible & ((self.off_ticks >= self.release) | (top & (platform > 0)))
        top &= eligible
        released = self.off_ticks >= self.release
        self.active &= ~released
        self.seen_edge &= ~released
        self.seen_partial &= ~released
        changed = platform != self.last_platform
        self.on_ticks.copy_(torch.where(top, torch.where(changed, 1, self.on_ticks + 1), 0))
        self.last_platform.copy_(torch.where(top, platform, self.last_platform))
        confirmed = top & self.armed & (self.on_ticks >= self.confirm)
        landing = confirmed & ~self.active
        self.active |= confirmed
        support = top & self.active
        # A brief heel strike/scrape has a small continuous cost, even before
        # touchdown is confirmed. A normal, unloaded swing has exactly zero cost.
        error = ((self.cfg.safe_margin - margin) / self.cfg.safe_margin).clamp(0, 2)
        ramp = (self.on_ticks.float() / self.confirm).clamp_max(1)
        self.penalty.copy_((error.square() * top * ramp).sum(dim=1))

        edge = margin < self.cfg.safe_margin
        partial = area < self.cfg.min_area_fraction
        self.edge_ticks.copy_(torch.where(top & edge, self.edge_ticks + 1, 0))
        self.partial_ticks.copy_(torch.where(top & partial, self.partial_ticks + 1, 0))
        new_edge = (self.edge_ticks >= self.confirm) & self.active & ~self.seen_edge
        new_partial = (self.partial_ticks >= self.confirm) & self.active & ~self.seen_partial
        self.seen_edge |= new_edge
        self.seen_partial |= new_partial
        new_gap = self._gap_events(eligible, top, bottom)
        self.invalid_ticks.copy_(torch.where(eligible & loaded & ~top, self.invalid_ticks + 1, 0))
        self.violated |= (new_edge | new_partial | (self.invalid_ticks >= self.confirm)).any(dim=1)

        self.counts["landings"] += landing.sum(dim=1)
        self.counts["edge_steps"] += new_edge.sum(dim=1)
        self.counts["partial_steps"] += new_partial.sum(dim=1)
        self.counts["gap_contacts"] += new_gap.sum(dim=1)
        self.counts["support_frames"] += support.sum(dim=1)
        self.counts["margin_sum"] += (margin * support).sum(dim=1)
        # Each landing contributes its mean fraction once, regardless of stance length.
        self.stance_samples.masked_fill_(released, 0)
        self.stance_area.masked_fill_(released, 0)
        self.stance_samples += support.long()
        delta = (area - self.stance_area) * support / self.stance_samples.clamp_min(1)
        self.stance_area += delta
        self.counts["area_sum"] += delta.sum(dim=1)
        self.minimum.copy_(torch.minimum(self.minimum, margin.masked_fill(~support, torch.inf).amin(dim=1)))

        # Only one confirmed supporting foot is needed on intermediate decks.
        valid = confirmed & ~edge & ~partial
        self._update_progress(valid, confirmed, platform, bounds, stable)

    def _in_contact(self, top, bottom):
        return top

    def _gap_events(self, eligible, top, bottom):
        gap = eligible & bottom
        self.gap_ticks.copy_(torch.where(gap, self.gap_ticks + 1, 0))
        self.gap_off.copy_(torch.where(gap, 0, self.gap_off + 1))
        new_gap = (self.gap_ticks >= self.confirm) & ~self.seen_gap
        self.seen_gap |= new_gap
        self.seen_gap &= self.gap_off < self.release
        return new_gap

    def _update_progress(self, valid, confirmed, platform, bounds, stable):
        self.progress += (valid & (platform == self.progress[:, None] + 1)).any(dim=1).long()
        final = bounds.shape[1] - 1
        both = (valid & (platform == final)).all(dim=1)
        holding = stable & both & (self.progress == final)
        self.hold.copy_(torch.where(holding, self.hold + 1, 0))
        self.success.copy_(((self.success > 0) | (self.hold >= self.hold_steps)) & ~self.violated)
