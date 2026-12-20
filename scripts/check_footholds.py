"""Deterministic checks called from check_parkour_gaps.py after Isaac startup."""

import math
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import torch
from isaaclab.utils.math import quat_from_euler_xyz

from instinctlab.tasks.parkour.mdp.commands.gap_crossing_command import FootholdCrossingCommand
from instinctlab.tasks.parkour.mdp.foothold import FootholdTracker


def check_footholds(cfg, device="cuda"):
    urdf = ET.parse(cfg.scene.robot.spawn.asset_path)
    for side in ("left", "right"):
        collisions = urdf.findall(f"link[@name='{side}_ankle_roll_link']/collision")
        centers = [tuple(map(float, c.find("origin").get("xyz").split())) for c in collisions]
        assert sorted(centers) == sorted(cfg.foothold.sphere_centers)
        assert all(float(c.find("geometry/sphere").get("radius")) == cfg.foothold.sphere_radius for c in collisions)
    # Four thousand environments exercise the same batched code as the trainer.
    n = 4096
    tracker = FootholdTracker(cfg.foothold, n, device, 0.02)
    bounds = torch.arange(10, device=device)[:, None] + torch.tensor([0.0, 0.9], device=device)
    bounds = bounds.expand(n, -1, -1)
    pos = torch.tensor([1.4, 0.0, 0.035], device=device).expand(n, 2, -1).clone()
    quat = torch.zeros(n, 2, 4, device=device)
    quat[..., 0] = 1
    forces = torch.zeros_like(pos)
    forces[..., 2] = 80
    route = torch.ones(n, device=device, dtype=torch.bool)
    route[8] = False
    stable = torch.zeros_like(route)

    def tick(count):
        for _ in range(count):
            tracker.update(pos, quat, forces, bounds, 0.3, route, stable)

    # One foot remains centered. Both feet of row 6 stand on different decks.
    pos[1, 0, 0] = 1.81  # ankle still 9 cm inside; toe overhangs 4.8 cm
    pos[2, 0, 0] = 1.02
    pos[3, 0, 1] = 0.28
    pos[4, 0, 1] = -0.28
    pos[5, 0] = torch.tensor([1.925, 0., .20], device=device)
    forces[5, 0] = 0
    pos[6, 1, 0] = 2.4
    pos[7, 0, 2] = -.45
    pos[8, 0, 0] = 1.81
    pos[9, 0, 0] = 1.91  # straddling two decks
    pos[10, 0, 0] = 1.747  # 15 mm of toe margin
    pos[11, 0, 0] = 1.762  # zero margin
    forces[12, 0, 0] = 180  # wall-dominated
    pos[13, :, 0] = .4  # initial support excluded
    tick(tracker.warmup + 5)
    assert torch.isfinite(tracker.penalty).all()
    assert tracker.penalty[0] == tracker.penalty[5] == tracker.penalty[6] == tracker.penalty[8] == 0
    assert (tracker.penalty[1:5] > 1).all()
    torch.testing.assert_close(tracker.penalty[10:12], torch.tensor([.25, 1.], device=device), atol=2e-5, rtol=0)
    assert tracker.counts["landings"][13] == tracker.counts["landings"][8] == 0
    assert tracker.counts["gap_contacts"][7] == 1 and tracker.violated[7]
    assert tracker.counts["edge_steps"][1] == tracker.counts["partial_steps"][1] == 1
    margin, area, platform, top, _, _ = tracker.geometry(pos, quat, forces, bounds, .3)
    assert platform[6].tolist() == [1, 2] and area[6].min() == 1
    assert 0 < area[9, 0] < .5
    assert not top[7, 0] and not top[12, 0]
    # Compare the GPU corners to an independent Rx/Ry/Rz construction.
    angles = (.19, -.23, .67)
    quat[:4, 0] = quat_from_euler_xyz(*(torch.tensor([a], device=device) for a in angles))
    pos[:4, 0, :2] = torch.tensor([[1.05, 0], [1.84, 0], [1.4, .26], [1.4, -.26]], device=device)
    margin = tracker.geometry(pos, quat, forces, bounds, .3)[0]
    r, p, h = angles
    c, s = math.cos, math.sin
    rx = torch.tensor([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]])
    ry = torch.tensor([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]])
    rz = torch.tensor([[c(h), -s(h), 0], [s(h), c(h), 0], [0, 0, 1]])
    world = tracker.corners.cpu() @ (rz @ ry @ rx).T + pos[:4, 0, None].cpu()
    expected = torch.stack((world[..., 0]-1, 1.9-world[..., 0], .3-world[..., 1], .3+world[..., 1]))
    torch.testing.assert_close(margin[:4, 0].cpu(), expected.amin(dim=(0, 2)), atol=2e-5, rtol=0)
    # Chatter, then a real lift and a second touchdown.
    forces[4, 0] = 0
    tick(1)
    forces[4, 0, 2] = 80
    tick(4)
    assert tracker.counts["edge_steps"][4] == 1
    forces[4, 0] = 0
    tick(2)
    forces[4, 0, 2] = 80
    tick(3)
    assert tracker.counts["edge_steps"][4] == 2
    assert tracker.counts["gap_contacts"][7] == 1
    tracker.reset(torch.tensor([4], device=device))
    assert not tracker.violated[4] and tracker.violated[7]
    assert tracker.counts["edge_steps"][4] == 0 and tracker.counts["edge_steps"][3] == 1

    # Build a clean and a previously unsafe route. Three frames on each deck
    # count even if only one foot is in stance. Two unsafe frames are tolerated.
    tracker.reset(slice(None))
    quat.zero_()
    quat[..., 0] = 1
    pos[:] = torch.tensor([.4, 0, .035], device=device)
    forces.zero_()
    tick(tracker.warmup + 2)
    forces[:, 0, 2] = 80
    for deck in range(1, 10):
        pos[..., 0] = deck + .4
        if deck == 2:
            pos[:2, 0, 0] = deck + .81
            tick(2)
            pos[0, 0, 0] = deck + .4
            tick(1)
            pos[1, 0, 0] = deck + .4
        tick(4)
    forces[:, 1, 2] = 80
    tick(3)
    stable[:] = True
    tick(49)
    assert not tracker.success.any()
    tick(1)
    assert tracker.success[0] and not tracker.success[1] and not tracker.success[8]
    assert tracker.progress[1] == tracker.progress[0] == 9
    command = object.__new__(FootholdCrossingCommand)
    command._debug_vis_handle = None
    command.footholds = tracker
    command.metrics = {"crossing_success": stable.float()}
    command._env = SimpleNamespace(termination_manager=SimpleNamespace(terminated=torch.zeros_like(stable)))
    assert command.safe_crossing_success[0] and not command.safe_crossing_success[1]
    command._env.termination_manager.terminated[0] = True
    assert not command.safe_crossing_success[0]
    # Pool uneven reset groups with 1/1 and 0/9 violations. Mean of rates would be 50%.
    command.totals = {k: torch.tensor(0.) for k in (*tracker.counts, "routes", "safe_routes")}
    command.totals["landings"] += 1
    command.totals["edge_steps"] += 1
    command.totals["landings"] += 9
    command.min_margin = torch.tensor(torch.inf)
    stats = command.consume_foothold_stats()
    torch.testing.assert_close(stats["edge_step_rate"], torch.tensor(.1))
    assert torch.isfinite(torch.stack(list(stats.values()))).all()
    tracker.reset(slice(None))
    assert not tracker.success.any() and not tracker.violated.any() and not tracker.active.any()
    print("FOOTHOLD_GEOMETRY_EVENTS_PASS", n, device, flush=True)
