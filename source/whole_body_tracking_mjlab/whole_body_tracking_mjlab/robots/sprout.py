"""Sprout humanoid for mjlab.

The model files (``robot.xml`` from ``fauna-lab`` — or legacy ``sprout.xml`` — and ``meshes/``) are not distributed
with this repository. They are read from ``SPROUT_MODEL_DIR`` if set, else ``whole_body_tracking_mjlab/assets/sprout``
if it exists, else ``~/sprout-model-v0.1.4``.

The MJCF's actuators are replaced by the vendor's DC motor models (``sprout_motors.py``); joint damping comes from the
MJCF (zero passive damping in ``fauna-lab/assets/robots/sprout/robot.xml``). The standing pose is the vendor's default.
"""

import mujoco
import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np

from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg

from whole_body_tracking_mjlab.robots.sprout_motors import SPROUT_ACTUATORS

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"  # Gitignored.
# SPROUT_MODEL_DIR if set, else the asset folder if the model was unzipped there, else the vendor zip unpacked in ~.
if "SPROUT_MODEL_DIR" in os.environ:
    SPROUT_MODEL_DIR = Path(os.environ["SPROUT_MODEL_DIR"]).expanduser()
elif (ASSET_DIR / "sprout").exists():
    SPROUT_MODEL_DIR = ASSET_DIR / "sprout"
else:
    SPROUT_MODEL_DIR = Path.home() / "sprout-model-v0.1.4"


def get_sprout_xml_path(model_dir: Path = SPROUT_MODEL_DIR) -> Path:
    """Return ``robot.xml`` (fauna-lab) if present, else legacy ``sprout.xml``."""
    for filename in ("robot.xml", "sprout.xml"):
        xml = model_dir / filename
        if xml.exists():
            return xml
    raise FileNotFoundError(
        f"Sprout model (robot.xml or sprout.xml) not found in {model_dir}. Unzip it there or set SPROUT_MODEL_DIR."
    )

# Joint order of the vendor MJCF; also the ``dof_pos`` column order of GMR-retargeted motions.
SPROUT_JOINT_NAMES = (
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_joint",
    "neck_yaw_joint",
    "neck_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_gripper_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_gripper_joint",
)

SPROUT_ARTICULATION = EntityArticulationInfoCfg(
    actuators=SPROUT_ACTUATORS,
    soft_joint_pos_limit_factor=0.9,
)

# BeyondMimic's per-joint 0.25 * effort_limit / stiffness would give the 3.5 Nm 3536 joints (neck pitch, wrist pitch,
# grippers) only 0.027 rad, so the scale is a fixed constant instead.
SPROUT_ACTION_SCALE = 0.25

# Vendor default standing pose, offset from the zero (T-pose).
STANDING_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.7),
    joint_pos={
        ".*_hip_pitch_joint": -0.06981317,
        ".*_knee_joint": 0.122173048,
        ".*_ankle_joint": -0.034906585,
        ".*_shoulder_pitch_joint": 0.073303829,
        "left_shoulder_roll_joint": -1.420698011,
        "right_shoulder_roll_joint": 1.420698011,
        ".*_shoulder_yaw_joint": 0.212930169,
        "left_elbow_joint": -0.174532925,
        "right_elbow_joint": 0.174532925,
        ".*": 0.0,
    },
    joint_vel={".*": 0.0},
)


def _use_g1_foot_colliders(spec: mujoco.MjSpec) -> None:
    """Fit G1's seven sole capsules to each Sprout shoe's bounds in the foot frame."""
    # G1 left-foot capsule endpoints (radius 1 cm), excluding their common height.
    endpoints = np.array([
        [0.100, -0.026, 0.050, -0.027],
        [-0.044, -0.018, 0.123, -0.018],
        [-0.052, -0.010, 0.130, -0.010],
        [-0.054, 0.000, 0.132, 0.000],
        [-0.052, 0.010, 0.130, 0.010],
        [-0.044, 0.018, 0.123, 0.018],
        [0.100, 0.026, 0.050, 0.026],
    ]).reshape(7, 2, 2)
    radius = 0.01
    model = spec.compile()
    original_geoms = {geom.name: geom for geom in spec.geoms}
    for side in ("left", "right"):
        shoe_id = model.geom(f"{side}_foot_link_collision_1").id
        mesh_id = model.geom_dataid[shoe_id]
        start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[shoe_id])
        vertices = model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + model.geom_pos[shoe_id]
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        # Preserve the shoe's footprint and ground height; do not change robot inertias.
        if np.any(upper[:2] - lower[:2] <= 2 * radius):
            raise ValueError(f"{side} shoe is too small for 1 cm foot capsules.")
        layout = endpoints.copy()
        if side == "right":
            layout[..., 1] *= -1
        lo, hi = layout.min(axis=(0, 1)), layout.max(axis=(0, 1))
        layout = lower[:2] + radius + (layout - lo) / (hi - lo) * (upper[:2] - lower[:2] - 2 * radius)
        prefix = f"{side}_foot_link_collision_"
        for geom_name, geom in original_geoms.items():
            if geom_name.startswith(prefix):
                spec.delete(geom)
        foot = spec.body(f"{side}_foot_link")
        for index, points in enumerate(layout):
            fromto = np.column_stack((points, np.full(2, lower[2] + radius))).ravel()
            foot.add_geom(
                name=f"{side}_foot{index + 1}_collision",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[radius, 0.0, 0.0],
                fromto=fromto,
                contype=1,
                conaffinity=1,
                condim=3,
                priority=1,
                friction=[0.6, 0.005, 0.0001],
                solref=[0.02, 1.0],
                solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
                group=1,
                rgba=[1.0, 0.28, 0.1, 0.9],
            )


def get_spec(foot_contact_model: Literal["mesh", "g1"] = "mesh") -> mujoco.MjSpec:
    xml = get_sprout_xml_path(SPROUT_MODEL_DIR)
    spec = mujoco.MjSpec.from_file(str(xml))
    if foot_contact_model == "g1":
        _use_g1_foot_colliders(spec)
    elif foot_contact_model != "mesh":
        raise ValueError(f"Unknown Sprout foot contact model: {foot_contact_model}")

    # mjlab adds actuators from SPROUT_ARTICULATION.
    for actuator in list(spec.actuators):
        spec.delete(actuator)

    # fauna-lab's robot.xml defines imu_link rather than imu_site; attach imu_site there if missing.
    if "imu_site" not in {site.name for site in spec.sites}:
        spec.body("imu_link").add_site(name="imu_site", pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])

    # The vendor frame sensors are in the world frame. Replace them with body-frame IMU readings, named like the
    # G1 sensors so the shared observation config applies.
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_site")
    spec.add_sensor(
        name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_site"
    )
    return spec


@dataclass
class SproutEntityCfg(EntityCfg):
    foot_contact_model: Literal["mesh", "g1"] = "mesh"
    """Foot colliders: vendor meshes, or G1-style capsules fitted to Sprout's shoes."""

    def build(self) -> Entity:
        return Entity(replace(self, spec_fn=partial(get_spec, foot_contact_model=self.foot_contact_model)))


def get_sprout_robot_cfg() -> SproutEntityCfg:
    return SproutEntityCfg(init_state=STANDING_KEYFRAME, spec_fn=get_spec, articulation=SPROUT_ARTICULATION)
