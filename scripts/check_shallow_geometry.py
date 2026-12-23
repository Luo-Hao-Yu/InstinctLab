"""检查浅沟木板网格、实际 PhysX 碰撞面、虚拟边缘和采样位置。"""

import numpy as np


def _check_mesh(mesh, origin, bounds):
    """独立核对高度场转换后真实三角网格中的顶边及垂直侧壁。"""
    np.testing.assert_allclose(origin, [10, 1, 0], atol=1e-6)
    np.testing.assert_allclose(mesh.bounds, [[0, 0, -0.05], [20, 2, 0]], atol=1e-6)
    normals = mesh.face_normals
    np.testing.assert_allclose(abs(normals).max(axis=1), 1, atol=1e-6)
    assert normals[:, 2].min() >= 0
    np.testing.assert_allclose(mesh.area_faces[normals[:, 2] > 0].sum(), 40.0, atol=1e-5)
    on_deck = (np.abs(mesh.triangles[:, :, 2]) < 1e-6).all(axis=1)
    np.testing.assert_allclose(mesh.area_faces[on_deck].sum(), (4.0 + 16 * 0.6 + 2.0) * 0.9, atol=1e-5)
    sharp = mesh.face_adjacency_edges[mesh.face_adjacency_angles > np.deg2rad(70)]
    edges = mesh.vertices[sharp] - origin
    top = edges[(np.abs(edges[:, :, 2]) < 1e-6).all(axis=1)]
    x_edges = top[np.ptp(top[:, :, 0], axis=1) < 1e-6]
    y_edges = top[np.ptp(top[:, :, 1], axis=1) < 1e-6]
    np.testing.assert_allclose(np.unique(x_edges[:, 0, 0]), bounds.ravel(), atol=1e-5)
    np.testing.assert_allclose(np.unique(y_edges[:, 0, 1]), [-0.45, 0.45], atol=1e-5)


def check_shallow_geometry(base):
    """在已启用场景查询的 ShallowGap 环境内，对照部署坐标实测 16 板、15 沟。"""
    import omni.physx

    terrain = base.scene.terrain
    generator = terrain.cfg.terrain_generator
    gap = generator.sub_terrains["square_gaps"].copy()
    for key in ("size", "horizontal_scale", "vertical_scale", "slope_threshold"):
        setattr(gap, key, getattr(generator, key))
    # planks.xml 的坐标沿 X 平移 −7.30 m。初末支撑区含与木板相接的平台。
    starts = 2.0 + np.arange(16) * 0.8 - 7.3
    boards = np.column_stack((starts, starts + 0.6))
    bounds = boards.copy()
    bounds[0, 0], bounds[-1, 1] = -9.3, 9.3
    for difficulty in (0.0, 1.0):
        (mesh,), origin = gap.function(difficulty, gap)
        _check_mesh(mesh, origin, bounds)

    origins = terrain.terrain_origins.cpu().numpy()
    command = base.command_manager.get_term("base_velocity")
    actual = command.course_bounds.cpu().numpy()
    columns = actual[:, :, 0, 0] < -9.0
    expected = (np.arange(generator.num_cols) / generator.num_cols + 0.001) < gap.proportion
    np.testing.assert_array_equal(columns, np.broadcast_to(expected, columns.shape))
    np.testing.assert_allclose(origins[columns, 2], 0.0, atol=1e-6)
    np.testing.assert_allclose(actual[columns], np.broadcast_to(bounds, actual[columns].shape), atol=2e-5)
    for name, center in (("init_pos", -7.3), ("target", 8.3)):
        patches = terrain.flat_patches[name].cpu().numpy() - origins[:, :, None]
        assert np.all(np.abs(patches[columns, :, 0] - center) < 0.026)
        assert np.all(np.abs(patches[columns, :, 1]) < 0.026)
        np.testing.assert_allclose(patches[columns, :, 2], 0.0, atol=1e-4)

    # 检查导入后的虚拟圆柱确实覆盖 30 条沟顶边，首尾拼接处无虚构横边。
    origin = origins[0, 0]
    edges = terrain.virtual_obstacles["edges"].edges_pyt.cpu().numpy().reshape(-1, 2, 3) - origin
    across = (np.abs(edges[:, :, 2]) < 1e-5).all(axis=1) & (np.ptp(edges[:, :, 0], axis=1) < 1e-5)
    crosses = (edges[:, :, 1].min(axis=1) <= 0) & (edges[:, :, 1].max(axis=1) >= 0)
    edge_x = edges[across & crosses, 0, 0]
    edge_x = edge_x[np.abs(edge_x) < 9.4]
    np.testing.assert_allclose(np.unique(np.round(edge_x, 4)), bounds.ravel(), atol=1e-4)

    query = omni.physx.get_physx_scene_query_interface()
    checks = 0

    def ray(x, y, z=0.1, direction=(0.0, 0.0, -1.0)):
        nonlocal checks
        hit = query.raycast_closest(tuple((origin + [x, y, z]).tolist()), direction, 0.3)
        assert hit["hit"] and "/World/ground/" in str(hit["collision"]), hit
        checks += 1
        return np.asarray(hit["position"]) - origin

    for x in boards.mean(axis=1):
        for y in (-0.46, -0.44, 0.0, 0.44, 0.46):
            expected = 0.0 if abs(y) < 0.45 else -0.05
            np.testing.assert_allclose(ray(x, y)[2], expected, atol=1e-4)
    for left, right in zip(boards[:-1, 1], boards[1:, 0]):
        center = (left + right) / 2
        np.testing.assert_allclose(ray(center, 0.1)[2], -0.05, atol=1e-4)
        # 沿沟底上方的水平方向发射射线，直接量测 5 cm 直壁的 X 坐标。
        for sign, edge in ((-1.0, left), (1.0, right)):
            hit = ray(center, 0.1, -0.025, (sign, 0.0, 0.0))
            np.testing.assert_allclose(hit[0], edge, atol=1e-4)
    for seam in (boards[0, 0], boards[-1, 1]):
        for offset in (-0.02, 0.02):
            np.testing.assert_allclose(ray(seam + offset, 0.1)[2], 0.0, atol=1e-4)
    return {
        "physx_rays": checks,
        "plank_count": len(boards),
        "gap_count": len(boards) - 1,
        "virtual_gap_edges": len(np.unique(np.round(edge_x, 4))) - 2,
        "tile_local_bounds_m": bounds.tolist(),
    }
