"""Moving rigid free-body entity acting as a human proxy for safety collision evaluation."""

from __future__ import annotations

from functools import partial

import mujoco

from mjlab.entity import EntityCfg

HUMAN_PROXY_HALF_EXTENTS = (0.12, 0.20, 0.38)
HUMAN_PROXY_MASS = 60.0
HUMAN_PROXY_RGBA = (0.92, 0.35, 0.18, 0.85)


def get_human_proxy_spec(
    half_extents: tuple[float, float, float] = HUMAN_PROXY_HALF_EXTENTS,
    mass: float = HUMAN_PROXY_MASS,
    rgba: tuple[float, float, float, float] = HUMAN_PROXY_RGBA,
    translation_only: bool = False,
) -> mujoco.MjSpec:
    """Create a gravity-compensated rigid torso proxy with contact geometry (6-DOF free or 3-DOF slide)."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="human_proxy", gravcomp=1.0)
    if translation_only:
        body.add_joint(name="human_proxy_slide_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1.0, 0.0, 0.0))
        body.add_joint(name="human_proxy_slide_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0.0, 1.0, 0.0))
        body.add_joint(name="human_proxy_slide_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0.0, 0.0, 1.0))
    else:
        body.add_freejoint(name="human_proxy_joint")
    body.add_geom(
        name="human_proxy_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half_extents,
        mass=mass,
        rgba=rgba,
        contype=1,
        conaffinity=1,
        condim=3,
        friction=(0.5, 0.005, 0.0001),
    )
    return spec


def get_human_proxy_cfg(
    mass: float = HUMAN_PROXY_MASS,
    half_extents: tuple[float, float, float] = HUMAN_PROXY_HALF_EXTENTS,
    init_pos: tuple[float, float, float] = (0.0, -2.0, 0.88),
    translation_only: bool = False,
) -> EntityCfg:
    """EntityCfg for the moving rigid human proxy."""
    spec_fn = (
        get_human_proxy_spec
        if (mass == HUMAN_PROXY_MASS and half_extents == HUMAN_PROXY_HALF_EXTENTS and not translation_only)
        else partial(
            get_human_proxy_spec,
            half_extents=half_extents,
            mass=mass,
            translation_only=translation_only,
        )
    )
    if translation_only:
        init_state = EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                "human_proxy_slide_x": init_pos[0],
                "human_proxy_slide_y": init_pos[1],
                "human_proxy_slide_z": init_pos[2],
            },
        )
    else:
        init_state = EntityCfg.InitialStateCfg(
            pos=init_pos,
            rot=(1.0, 0.0, 0.0, 0.0),
        )
    return EntityCfg(
        init_state=init_state,
        spec_fn=spec_fn,
    )
