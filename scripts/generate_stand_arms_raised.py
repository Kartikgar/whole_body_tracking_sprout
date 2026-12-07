"""Generate a 50 Hz Sprout motion clip standing upright with both arms raised in front.

Outputs ``motions/sprout_stand_arms_raised.npz`` together with ``.mp4`` and ``.jpg`` previews
rendered on the ``fauna-lab`` ``robot.xml`` model.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg

from whole_body_tracking_mjlab.robots.sprout import (
    SPROUT_JOINT_NAMES,
    SPROUT_MODEL_DIR,
    STANDING_KEYFRAME,
    get_sprout_xml_path,
)
from whole_body_tracking_mjlab.tasks.tracking.config.sprout.flat_env_cfg import sprout_flat_env_cfg

FPS = 50.0
STAND_DURATION_S = 1.5
RAISE_DURATION_S = 1.5
HOLD_DURATION_S = 7.0
TOTAL_DURATION_S = STAND_DURATION_S + RAISE_DURATION_S + HOLD_DURATION_S

TARGET_KNEE_HOLD = 0.20
TARGET_TORSO_PITCH_HOLD = float(np.radians(-2.5))
TARGET_COM_X_HOLD = -0.015


def _set_symmetric_legs(
    q_base: np.ndarray,
    idx: dict[str, int],
    hp: float,
    hr: float,
    hy: float,
    kn: float,
    an: float,
) -> np.ndarray:
    """Return a copy of ``q_base`` with mirrored left/right leg joint angles."""
    q = q_base.copy()
    q[idx["left_hip_pitch_joint"]] = hp
    q[idx["right_hip_pitch_joint"]] = hp
    q[idx["left_hip_roll_joint"]] = hr
    q[idx["right_hip_roll_joint"]] = -hr
    q[idx["left_hip_yaw_joint"]] = hy
    q[idx["right_hip_yaw_joint"]] = -hy
    q[idx["left_knee_joint"]] = kn
    q[idx["right_knee_joint"]] = kn
    q[idx["left_ankle_joint"]] = an
    q[idx["right_ankle_joint"]] = an
    return q


def _solve_flat_stand(mj_model: mujoco.MjModel, q_stand_raw: np.ndarray, idx: dict[str, int]) -> np.ndarray:
    """Solve (hip_roll, hip_yaw, ankle) so the feet are level (R == I_3) at standing hip_pitch/knee."""
    mj_data = mujoco.MjData(mj_model)
    foot_l = mj_model.body("robot/left_foot_link").id
    hp0 = float(q_stand_raw[idx["left_hip_pitch_joint"]])
    kn0 = float(q_stand_raw[idx["left_knee_joint"]])

    def residual(x: np.ndarray) -> np.ndarray:
        hr, hy, an = x
        q = _set_symmetric_legs(q_stand_raw, idx, hp0, hr, hy, kn0, an)
        mj_data.qpos[:] = 0.0
        mj_data.qpos[2] = 0.7
        mj_data.qpos[3] = 1.0
        mj_data.qpos[7:] = q
        mujoco.mj_forward(mj_model, mj_data)
        rot = mj_data.xmat[foot_l].reshape(3, 3)
        return 0.5 * np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])

    sol = least_squares(residual, [0.0, 0.0, -(hp0 + kn0)], ftol=1e-13, xtol=1e-13)
    return _set_symmetric_legs(q_stand_raw, idx, hp0, float(sol.x[0]), float(sol.x[1]), kn0, float(sol.x[2]))


def _build_joint_poses(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return (q_stand, q_raised_arms, idx) in ``SPROUT_JOINT_NAMES`` order."""
    idx = {name: i for i, name in enumerate(SPROUT_JOINT_NAMES)}
    q_stand_raw = np.zeros(len(SPROUT_JOINT_NAMES), dtype=np.float64)
    for i, name in enumerate(SPROUT_JOINT_NAMES):
        for pattern, value in STANDING_KEYFRAME.joint_pos.items():
            if re.fullmatch(pattern, name):
                q_stand_raw[i] = value
                break

    q_stand = _solve_flat_stand(mj_model, q_stand_raw, idx)

    q_raised_arms = q_stand.copy()
    q_raised_arms[idx["left_shoulder_pitch_joint"]] = -1.51
    q_raised_arms[idx["right_shoulder_pitch_joint"]] = -1.51
    q_raised_arms[idx["left_shoulder_roll_joint"]] = -1.45
    q_raised_arms[idx["right_shoulder_roll_joint"]] = 1.45
    q_raised_arms[idx["left_shoulder_yaw_joint"]] = 0.0
    q_raised_arms[idx["right_shoulder_yaw_joint"]] = 0.0
    q_raised_arms[idx["left_elbow_joint"]] = -0.15
    q_raised_arms[idx["right_elbow_joint"]] = 0.15
    return q_stand, q_raised_arms, idx


def _evaluate_trajectory(
    mj_model: mujoco.MjModel,
    q_stand: np.ndarray,
    q_raised_arms: np.ndarray,
    idx: dict[str, int],
    torso_z0: float,
    foot_pos0: np.ndarray,
    com_x0: float,
    fps: float = FPS,
    stand_s: float = STAND_DURATION_S,
    raise_s: float = RAISE_DURATION_S,
    hold_s: float = HOLD_DURATION_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute CoM-balanced, flat-foot, zero-slip trajectory and finite-difference velocities."""
    num_frames = round((stand_s + raise_s + hold_s) * fps)
    dt = 1.0 / fps
    times = np.arange(num_frames, dtype=np.float64) * dt

    mj_data = mujoco.MjData(mj_model)
    foot_l = mj_model.body("robot/left_foot_link").id
    root_b = mj_model.body("robot/torso_link").id

    kn0 = float(q_stand[idx["left_knee_joint"]])
    x_init = np.array(
        [
            q_stand[idx["left_hip_pitch_joint"]],
            q_stand[idx["left_hip_roll_joint"]],
            q_stand[idx["left_hip_yaw_joint"]],
            q_stand[idx["left_ankle_joint"]],
            0.0,
            torso_z0,
        ],
        dtype=np.float64,
    )

    def solve_frame(q_arm: np.ndarray, kn_val: float, tp_val: float, target_cx: float, x_guess: np.ndarray) -> np.ndarray:
        half_tp = 0.5 * tp_val
        qw, qy = float(np.cos(half_tp)), float(np.sin(half_tp))

        def residual(x: np.ndarray) -> np.ndarray:
            hp, hr, hy, an, tx, tz = x
            q = _set_symmetric_legs(q_arm, idx, hp, hr, hy, kn_val, an)
            mj_data.qpos[:] = 0.0
            mj_data.qpos[0] = tx
            mj_data.qpos[2] = tz
            mj_data.qpos[3] = qw
            mj_data.qpos[5] = qy
            mj_data.qpos[7:] = q
            mujoco.mj_forward(mj_model, mj_data)
            rot = mj_data.xmat[foot_l].reshape(3, 3)
            rot_err = 0.5 * np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
            pos_err = mj_data.xpos[foot_l] - foot_pos0
            com_err = mj_data.subtree_com[root_b, 0] - target_cx
            return np.array([pos_err[0], 0.5 * pos_err[1], pos_err[2], rot_err[0], rot_err[1], rot_err[2], com_err])

        sol = least_squares(residual, x_guess, ftol=1e-13, xtol=1e-13)
        return sol.x

    s_vals = np.empty(num_frames, dtype=np.float64)
    q_pos = np.empty((num_frames, len(q_stand)), dtype=np.float64)
    root_pos = np.empty((num_frames, 3), dtype=np.float64)
    root_quat = np.empty((num_frames, 4), dtype=np.float64)
    tp_traj = np.empty(num_frames, dtype=np.float64)

    x_prev = x_init.copy()
    hold_cached: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None

    for t_idx, t in enumerate(times):
        if t <= stand_s:
            s = 0.0
        elif t < stand_s + raise_s:
            u = (t - stand_s) / raise_s
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        else:
            s = 1.0
        s_vals[t_idx] = s

        if s == 0.0:
            q_pos[t_idx] = q_stand
            root_pos[t_idx] = [0.0, 0.0, torso_z0]
            root_quat[t_idx] = [1.0, 0.0, 0.0, 0.0]
            tp_traj[t_idx] = 0.0
            continue

        if s == 1.0 and hold_cached is not None:
            q_pos[t_idx], root_pos[t_idx], root_quat[t_idx], tp_traj[t_idx] = hold_cached
            continue

        q_arm = q_stand + s * (q_raised_arms - q_stand)
        kn_t = kn0 + s * (TARGET_KNEE_HOLD - kn0)
        tp_t = s * TARGET_TORSO_PITCH_HOLD
        cx_t = com_x0 + s * (TARGET_COM_X_HOLD - com_x0)

        sol_x = solve_frame(q_arm, kn_t, tp_t, cx_t, x_prev)
        x_prev = sol_x
        hp, hr, hy, an, tx, tz = sol_x

        q_frame = _set_symmetric_legs(q_arm, idx, hp, hr, hy, kn_t, an)
        rpos_frame = np.array([tx, 0.0, tz], dtype=np.float64)
        rquat_frame = np.array([np.cos(0.5 * tp_t), 0.0, np.sin(0.5 * tp_t), 0.0], dtype=np.float64)

        q_pos[t_idx] = q_frame
        root_pos[t_idx] = rpos_frame
        root_quat[t_idx] = rquat_frame
        tp_traj[t_idx] = tp_t

        if s == 1.0:
            hold_cached = (q_frame, rpos_frame, rquat_frame, tp_t)

    q_vel = np.gradient(q_pos, dt, axis=0)
    root_lin_vel = np.gradient(root_pos, dt, axis=0)
    tp_dot = np.gradient(tp_traj, dt)
    zeros = np.zeros_like(tp_dot)
    root_ang_vel = np.column_stack([zeros, tp_dot, zeros])

    stationary = (s_vals == 0.0) | (s_vals == 1.0)
    q_vel[stationary] = 0.0
    root_lin_vel[stationary] = 0.0
    root_ang_vel[stationary] = 0.0

    return times, q_pos, q_vel, root_pos, root_quat, root_lin_vel, root_ang_vel


def _compute_grounded_torso_z(
    mj_model: mujoco.MjModel, q_joints: np.ndarray
) -> tuple[float, dict[str, dict[str, float]], np.ndarray, float]:
    """Solve torso_link Z so the lowest shoe mesh vertex touches z=0, returning grounding reference state."""
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = 0.0
    mj_data.qpos[2] = 0.7
    mj_data.qpos[3] = 1.0
    mj_data.qpos[7:] = q_joints
    mujoco.mj_kinematics(mj_model, mj_data)

    shoe_stats: dict[str, dict[str, float]] = {}
    z_mins = []
    for side in ("left", "right"):
        gid = mj_model.geom(f"robot/{side}_foot_link_collision_1").id
        mid = mj_model.geom_dataid[gid]
        start, count = mj_model.mesh_vertadr[mid], mj_model.mesh_vertnum[mid]
        verts = mj_model.mesh_vert[start : start + count] @ mj_data.geom_xmat[gid].reshape(3, 3).T + mj_data.geom_xpos[gid]
        z_mins.append(float(verts[:, 2].min()))
        shoe_stats[side] = {
            "x_min": float(verts[:, 0].min()),
            "x_max": float(verts[:, 0].max()),
            "y_min": float(verts[:, 1].min()),
            "y_max": float(verts[:, 1].max()),
            "z_min": float(verts[:, 2].min()),
        }

    z_offset = min(z_mins)
    torso_z = 0.7 - z_offset
    for side in shoe_stats:
        shoe_stats[side]["z_min"] -= z_offset

    mj_data.qpos[2] = torso_z
    mujoco.mj_forward(mj_model, mj_data)
    foot_pos0 = mj_data.xpos[mj_model.body("robot/left_foot_link").id].copy()
    com_x0 = float(mj_data.subtree_com[mj_model.body("robot/torso_link").id, 0])
    return torso_z, shoe_stats, foot_pos0, com_x0


def _build_preview_model(xml_path: Path) -> mujoco.MjModel:
    """Create a MuJoCo model from robot.xml with a checker ground plane for rendering."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    tex = spec.add_texture(
        name="preview_checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.22, 0.27, 0.33],
        rgb2=[0.14, 0.18, 0.23],
        width=256,
        height=256,
    )
    mat = spec.add_material(name="preview_floor", textures=["", ""], texrepeat=[4.0, 4.0], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.worldbody.add_light(
        pos=[1.5, 1.5, 3.0],
        dir=[-0.4, -0.4, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.8, 0.8, 0.8],
    )
    spec.worldbody.add_light(
        pos=[-1.5, -1.0, 2.5],
        dir=[0.4, 0.3, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.4, 0.4, 0.4],
    )
    spec.worldbody.add_geom(
        name="preview_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="preview_floor",
        group=2,
        contype=0,
        conaffinity=0,
    )
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    return spec.compile()


def _create_renderer(model: mujoco.MjModel, width: int, height: int) -> mujoco.Renderer:
    try:
        return mujoco.Renderer(model, height=height, width=width)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        return mujoco.Renderer(model, height=height, width=width)


def _render_previews(
    xml_path: Path,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    fps: float,
    mp4_path: Path,
    jpg_path: Path,
) -> None:
    model = _build_preview_model(xml_path)
    data = mujoco.MjData(model)
    width, height = 640, 480
    renderer = _create_renderer(model, width=width, height=height)

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]  # Visual meshes on group 2; hide group 1 collision hulls.

    cam_3q = mujoco.MjvCamera()
    cam_3q.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_3q.lookat[:] = [0.12, 0.0, 0.56]
    cam_3q.distance = 1.75
    cam_3q.azimuth = 135.0
    cam_3q.elevation = -12.0

    cam_side = mujoco.MjvCamera()
    cam_side.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_side.lookat[:] = [0.15, 0.0, 0.56]
    cam_side.distance = 1.65
    cam_side.azimuth = 90.0
    cam_side.elevation = -5.0

    key_frames = [0, 100, 125, 250]  # t = 0.0s, 2.0s, 2.5s, 5.0s
    key_tiles_3q: dict[int, Image.Image] = {}
    key_tiles_side: dict[int, Image.Image] = {}

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(str(mp4_path), fps=fps, codec="libx264", macro_block_size=1) as writer:
            for t in range(len(joint_pos)):
                data.qpos[:] = 0.0
                data.qpos[:3] = root_pos[t]
                data.qpos[3:7] = root_quat[t]
                data.qpos[7:] = joint_pos[t]
                mujoco.mj_forward(model, data)

                renderer.update_scene(data, camera=cam_3q, scene_option=opt)
                img_3q = renderer.render()
                renderer.update_scene(data, camera=cam_side, scene_option=opt)
                img_side = renderer.render()

                combined = np.concatenate([img_3q, img_side], axis=1)
                writer.append_data(combined)

                if t in key_frames:
                    key_tiles_3q[t] = Image.fromarray(img_3q)
                    key_tiles_side[t] = Image.fromarray(img_side)
    finally:
        renderer.close()

    sheet = Image.new("RGB", (width * len(key_frames), height * 2))
    draw = ImageDraw.Draw(sheet)
    for col, frame_idx in enumerate(key_frames):
        x0 = col * width
        sheet.paste(key_tiles_3q[frame_idx], (x0, 0))
        sheet.paste(key_tiles_side[frame_idx], (x0, height))
        draw.text((x0 + 16, 14), f"t={frame_idx / fps:.2f}s (3/4 front)", fill=(255, 255, 255))
        draw.text((x0 + 16, height + 14), f"t={frame_idx / fps:.2f}s (side profile)", fill=(255, 255, 255))
    sheet.save(jpg_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-npz", type=Path, default=Path("motions/sprout_stand_arms_raised.npz"))
    parser.add_argument("--output-mp4", type=Path, default=Path("motions/sprout_stand_arms_raised.mp4"))
    parser.add_argument("--output-jpg", type=Path, default=Path("motions/sprout_stand_arms_raised.jpg"))
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    xml_path = get_sprout_xml_path(SPROUT_MODEL_DIR)
    if xml_path.name != "robot.xml":
        raise RuntimeError(f"Expected fauna-lab robot.xml, got {xml_path}")
    print(f"[INFO] Using Sprout XML: {xml_path}")

    dt = 1.0 / FPS
    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = dt
    scene = Scene(sprout_flat_env_cfg().scene, device="cpu")
    model = scene.compile()
    sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device="cpu")
    scene.initialize(sim.mj_model, sim.model, sim.data)

    robot_entity = scene["robot"]
    assert list(robot_entity.joint_names) == list(SPROUT_JOINT_NAMES)
    joint_ids = robot_entity.find_joints(SPROUT_JOINT_NAMES, preserve_order=True)[0]
    scene.reset()

    q_stand, q_raised_arms, idx = _build_joint_poses(sim.mj_model)
    torso_z0, shoe_stats, foot_pos0, com_x0 = _compute_grounded_torso_z(sim.mj_model, q_stand)
    times, q_pos, q_vel, root_pos_traj, root_quat_traj, root_lin_vel, root_ang_vel = _evaluate_trajectory(
        sim.mj_model, q_stand, q_raised_arms, idx, torso_z0, foot_pos0, com_x0
    )
    num_frames = len(times)

    log: dict[str, list[np.ndarray]] = {
        k: [] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    }
    com_traj = []

    mj_data_check = mujoco.MjData(sim.mj_model)
    for t in range(num_frames):
        root_state = robot_entity.data.default_root_state.clone()
        root_state[:, 0:3] = torch.from_numpy(root_pos_traj[t]).to(torch.float32)
        root_state[:, 3:7] = torch.from_numpy(root_quat_traj[t]).to(torch.float32)
        root_state[:, 7:10] = torch.from_numpy(root_lin_vel[t]).to(torch.float32)
        root_state[:, 10:13] = torch.from_numpy(root_ang_vel[t]).to(torch.float32)
        robot_entity.write_root_state_to_sim(root_state)

        jpos_t = robot_entity.data.default_joint_pos.clone()
        jvel_t = robot_entity.data.default_joint_vel.clone()
        jpos_t[:, joint_ids] = torch.from_numpy(q_pos[t]).to(torch.float32)
        jvel_t[:, joint_ids] = torch.from_numpy(q_vel[t]).to(torch.float32)
        robot_entity.write_joint_state_to_sim(jpos_t, jvel_t)

        sim.forward()
        scene.update(dt)

        data = robot_entity.data
        log["joint_pos"].append(data.joint_pos[0].cpu().numpy().copy())
        log["joint_vel"].append(data.joint_vel[0].cpu().numpy().copy())
        log["body_pos_w"].append(data.body_link_pos_w[0].cpu().numpy().copy())
        log["body_quat_w"].append(data.body_link_quat_w[0].cpu().numpy().copy())
        log["body_lin_vel_w"].append(data.body_link_lin_vel_w[0].cpu().numpy().copy())
        log["body_ang_vel_w"].append(data.body_link_ang_vel_w[0].cpu().numpy().copy())

        mj_data_check.qpos[:] = sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(sim.mj_model, mj_data_check)
        com_traj.append(mj_data_check.subtree_com[sim.mj_model.body("robot/torso_link").id].copy())

    out_arrays = {k: np.stack(v) for k, v in log.items()}
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_npz, fps=np.array([FPS], dtype=np.float64), **out_arrays)
    print(f"[INFO] Saved {num_frames} frames at {FPS} Hz to {args.output_npz}")

    # Validation summary.
    jlimits = sim.mj_model.jnt_range[[sim.mj_model.joint(f"robot/{n}").id for n in SPROUT_JOINT_NAMES]]
    hard_margins = np.minimum(q_pos - jlimits[:, 0], jlimits[:, 1] - q_pos)
    mid = 0.5 * (jlimits[:, 0] + jlimits[:, 1])
    half = 0.5 * (jlimits[:, 1] - jlimits[:, 0]) * 0.9
    soft_margins = np.minimum(q_pos - (mid - half), (mid + half) - q_pos)

    body_idx = {name: i for i, name in enumerate(robot_entity.body_names)}
    toe_z = [float(out_arrays["body_pos_w"][0, body_idx[f"{s}_toe_link"], 2]) for s in ("left", "right")]
    heel_z = [float(out_arrays["body_pos_w"][0, body_idx[f"{s}_heel_link"], 2]) for s in ("left", "right")]

    max_foot_slip_mm = 0.0
    max_foot_rot_deg = 0.0
    for side in ("left", "right"):
        b_i = body_idx[f"{side}_foot_link"]
        f_pos = out_arrays["body_pos_w"][:, b_i]
        f_quat = out_arrays["body_quat_w"][:, b_i]
        max_foot_slip_mm = max(max_foot_slip_mm, float(np.linalg.norm(f_pos - f_pos[0:1], axis=-1).max() * 1000.0))
        dots = np.clip(np.abs(np.sum(f_quat * f_quat[0:1], axis=-1)), 0.0, 1.0)
        max_foot_rot_deg = max(max_foot_rot_deg, float(np.degrees(2.0 * np.arccos(dots)).max()))

    # Finite-difference consistency check during raise transition (frame 112 = 2.24s).
    fd_v_112 = (out_arrays["body_pos_w"][113] - out_arrays["body_pos_w"][111]) / (2.0 * dt)
    lin_vel_fd_err = float(np.abs(out_arrays["body_lin_vel_w"][112] - fd_v_112).max())

    # Left/right symmetry check in hold phase (mirrored Y coordinate).
    lh = out_arrays["body_pos_w"][-1, body_idx["left_gripper_lower_link"]]
    rh = out_arrays["body_pos_w"][-1, body_idx["right_gripper_lower_link"]]
    sym_err = float(np.linalg.norm(lh - np.array([rh[0], -rh[1], rh[2]])))

    com_arr = np.array(com_traj)
    print("=== Validation Summary ===")
    print(f"  shapes: joint_pos={out_arrays['joint_pos'].shape}, body_pos_w={out_arrays['body_pos_w'].shape}")
    print(f"  torso_z0={torso_z0:.5f} m, hold_torso_xz=({root_pos_traj[-1, 0]:+.4f}, {root_pos_traj[-1, 2]:.5f}) m, "
          f"min_hard_limit_margin={hard_margins.min():.4f} rad, min_soft_limit_margin={soft_margins.min():.4f} rad")
    print(f"  max_abs_joint_vel={np.abs(q_vel).max():.4f} rad/s, lin_vel_fd_err@112={lin_vel_fd_err:.2e} m/s")
    print(f"  shoe_z_min={ {s: round(v['z_min'], 6) for s, v in shoe_stats.items()} }")
    print(f"  max_foot_slip_mm={max_foot_slip_mm:.3f} mm, max_foot_rot_deg={max_foot_rot_deg:.4f} deg")
    print(f"  support_poly_x=[{shoe_stats['left']['x_min']:.4f}, {shoe_stats['left']['x_max']:.4f}], "
          f"y_outer=[{shoe_stats['right']['y_min']:.4f}, {shoe_stats['left']['y_max']:.4f}]")
    print(f"  toe_z={np.round(toe_z, 5)}, heel_z={np.round(heel_z, 5)}")
    print(f"  CoM XY stand={np.round(com_arr[0, :2], 4)}, hold={np.round(com_arr[-1, :2], 4)}, "
          f"CoM_x range=[{com_arr[:, 0].min():+.4f}, {com_arr[:, 0].max():+.4f}] m")
    print(f"  hold gripper pos: left={np.round(lh, 4)}, right={np.round(rh, 4)}, symmetry_err={sym_err:.2e} m")

    if not args.no_render:
        _render_previews(xml_path, root_pos_traj, root_quat_traj, q_pos, FPS, args.output_mp4, args.output_jpg)
        print(f"[INFO] Rendered previews: {args.output_mp4} and {args.output_jpg}")


if __name__ == "__main__":
    main()
