"""Standard G1 23-DoF model, with native pelvis root and SDK joint signs."""

import copy
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .unitree_g1 import (
    G1_29DOF_TORSOBASE_POPSICLE_CFG,
    beyondmimic_action_scale,
    beyondmimic_g1_29dof_actuators,
    beyondmimic_g1_29dof_delayed_actuators,
)

G1_23DOF_URDF = Path(__file__).parent / "resources/unitree_g1/g1_23dof.urdf"
_model = ET.parse(G1_23DOF_URDF).getroot()
_joints = [joint for joint in _model.findall("joint") if joint.get("type") == "revolute"]
# Official URDF declaration order is SDK order with the six absent slots omitted.
G1_23DOF_JOINT_NAMES = [joint.get("name") for joint in _joints]
G1_23DOF_SDK_INDICES = [*range(13), *range(15, 20), *range(22, 27)]
G1_23DOF_LINKS = ["pelvis", *(joint.find("child").get("link") for joint in _joints)]
assert len(G1_23DOF_JOINT_NAMES) == len(set(G1_23DOF_JOINT_NAMES)) == 23


def g1_23dof_symmetry(joint_names):
    """Resolve the mirror permutation in the actual PhysX order, never SDK order."""
    if len(joint_names) != 23 or set(joint_names) != set(G1_23DOF_JOINT_NAMES):
        raise ValueError(f"Unexpected G1 23-DoF articulation joints: {joint_names}")
    mapping, signs = [], []
    for name in joint_names:
        mirror = name.replace("left_", "right_", 1) if name.startswith("left_") else name.replace("right_", "left_", 1)
        mapping.append(joint_names.index(mirror))
        signs.append(-1 if "_roll_" in name or "_yaw_" in name else 1)
    return mapping, signs


def _actuators(reference_actuators, *, cap_to_reference=False):
    """Adapt the reference PD settings to the joints and limits in the 23DoF URDF."""
    actuators = {}
    for name, original in reference_actuators.items():
        cfg = copy.deepcopy(original)
        cfg.joint_names_expr = [
            expr for expr in cfg.joint_names_expr if any(re.fullmatch(expr, joint) for joint in G1_23DOF_JOINT_NAMES)
        ]
        if not cfg.joint_names_expr:
            continue
        for field in ("stiffness", "damping", "armature"):
            value = getattr(cfg, field)
            if isinstance(value, dict):
                setattr(
                    cfg,
                    field,
                    {
                        expr: v
                        for expr, v in value.items()
                        if any(re.fullmatch(expr, joint) for joint in G1_23DOF_JOINT_NAMES)
                    },
                )
        selected = [
            joint for joint in _joints if any(re.fullmatch(expr, joint.get("name")) for expr in cfg.joint_names_expr)
        ]
        for field, attribute in (("effort_limit_sim", "effort"), ("velocity_limit_sim", "velocity")):
            reference_limit = getattr(original, field)
            limits = {}
            for joint in selected:
                joint_name = joint.get("name")
                limit = float(joint.find("limit").get(attribute))
                if cap_to_reference:
                    cap = (
                        next(value for expr, value in reference_limit.items() if re.fullmatch(expr, joint_name))
                        if isinstance(reference_limit, dict)
                        else reference_limit
                    )
                    limit = min(limit, cap)
                limits[joint_name] = limit
            setattr(cfg, field, limits)
        actuators[name] = cfg
    return actuators


G1_23DOF_CFG = copy.deepcopy(G1_29DOF_TORSOBASE_POPSICLE_CFG)
G1_23DOF_CFG.spawn.asset_path = str(G1_23DOF_URDF)
G1_23DOF_CFG.spawn.root_link_name = "pelvis"
G1_23DOF_CFG.spawn.merge_fixed_joints = True
G1_23DOF_CFG.spawn.self_collision = True
G1_23DOF_CFG.init_state.pos = (0.0, 0.0, 0.8)
G1_23DOF_CFG.actuators = _actuators(beyondmimic_g1_29dof_delayed_actuators)
G1_23DOF_BASELINE_ACTUATORS = _actuators(beyondmimic_g1_29dof_actuators, cap_to_reference=True)
G1_23DOF_ACTION_SCALE = {
    expr: value
    for expr, value in beyondmimic_action_scale.items()
    if any(re.fullmatch(expr, joint) for joint in G1_23DOF_JOINT_NAMES)
}
