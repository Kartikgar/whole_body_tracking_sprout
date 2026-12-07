"""Retarget the ACCAD right cross by anatomical segment directions.

Uses world joint positions rather than assuming ACCAD and LAFAN bone axes match.
Run in the GMR environment. Outputs GMR PKL, generalized-coordinate CSV, and report.
"""
import json
import pickle
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from general_motion_retargeting.utils.lafan_vendor.utils import quat_fk


def unit(x):
    return x / np.linalg.norm(x)


def body_frame(left, right, up):
    z = unit(up)
    y = unit(left - right)
    x = unit(np.cross(y, z))
    y = unit(np.cross(z, x))
    return R.from_matrix(np.column_stack([x, y, z]))


def main():
    anim = read_bvh("motions/source/accad_punches/Male2_E4_CrossRight.bvh")
    quaternions, positions = quat_fk(anim.quats, anim.pos, anim.parents)
    axes = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    positions = positions @ axes.T / 100
    positions[:, :, :2] -= positions[0, 0, :2].copy()
    rotations = axes @ R.from_quat(quaternions.reshape(-1, 4), scalar_first=True).as_matrix().reshape(*quaternions.shape[:2], 3, 3)
    source_names = list(anim.bones)
    source_names[source_names.index("Spine1")] = "Spine2"
    np.savez("motions/source/accad_punches/cross_right_world.npz", names=source_names,
             positions=positions, rotations=rotations, parents=anim.parents, fps=30.)
    source = np.load("motions/source/accad_punches/cross_right_world.npz")
    names = list(source["names"])
    p = {n: source["positions"][:, i] for i, n in enumerate(names)}
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["sprout"]))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = {model.body(i).name: i for i in range(model.nbody)}
    rest = data.xpos.copy()
    root = rest[ids["torso_link"]].copy()
    configuration = mink.Configuration(model)
    tasks = {}

    def task(body, pos, rot):
        tasks[body] = mink.FrameTask(body, "body", position_cost=pos, orientation_cost=rot, lm_damping=1.)

    task("torso_link", 200., 50.)
    task("pelvis_link", 0., 30.)
    for side in ("left", "right"):
        for body, weight in [("humerus_upper", 30), ("radius", 100), ("gripper_lower", 200),
                             ("hip", 20), ("tibia", 80)]:
            task(f"{side}_{body}_link", weight, 0.)
        task(f"{side}_foot_link", 300., 15.)
    posture = mink.PostureTask(model, cost=0.1)
    initial = model.qpos0.copy()
    for side, sign in (("left", -1), ("right", 1)):
        for suffix, value in [("shoulder_roll", sign * 1.2), ("shoulder_pitch", -0.4), ("elbow", sign * 1.5), ("gripper", -sign * 0.6)]:
            initial[model.joint(f"{side}_{suffix}_joint").qposadr[0]] = value
    configuration.update(initial)
    limits = [mink.ConfigurationLimit(model)]
    frames = []
    for frame in range(len(source["positions"])):
        hips_rotation = body_frame(p["LeftUpLeg"][frame], p["RightUpLeg"][frame], p["Spine2"][frame] - p["Hips"][frame])
        torso_rotation = body_frame(p["LeftArm"][frame], p["RightArm"][frame], p["Neck"][frame] - p["Hips"][frame])
        base = p["Hips"][frame] * 0.65
        targets = {"torso_link": (base, torso_rotation), "pelvis_link": (base, hips_rotation)}
        for side, human in (("left", "Left"), ("right", "Right")):
            hip = f"{side}_hip_link"
            knee = f"{side}_tibia_link"
            ankle = f"{side}_foot_link"
            shoulder = f"{side}_humerus_upper_link"
            elbow = f"{side}_radius_link"
            wrist = f"{side}_gripper_lower_link"
            hip_position = base + hips_rotation.apply(rest[ids[hip]] - root)
            knee_position = hip_position + np.linalg.norm(rest[ids[knee]] - rest[ids[hip]]) * unit(p[human + "Leg"][frame] - p[human + "UpLeg"][frame])
            ankle_position = knee_position + np.linalg.norm(rest[ids[ankle]] - rest[ids[knee]]) * unit(p[human + "Foot"][frame] - p[human + "Leg"][frame])
            shoulder_position = base + torso_rotation.apply(rest[ids[shoulder]] - root)
            elbow_position = shoulder_position + np.linalg.norm(rest[ids[elbow]] - rest[ids[shoulder]]) * unit(p[human + "ForeArm"][frame] - p[human + "Arm"][frame])
            wrist_position = elbow_position + np.linalg.norm(rest[ids[wrist]] - rest[ids[elbow]]) * unit(p[human + "Hand"][frame] - p[human + "ForeArm"][frame])
            foot_index = names.index(human + "Foot")
            delta_rotation = R.from_matrix(source["rotations"][frame, foot_index]) * R.from_matrix(source["rotations"][0, foot_index]).inv()
            foot_rotation = delta_rotation * R.from_euler("z", np.arctan2((p[human + "ToeBase"][0] - p[human + "Foot"][0])[1], (p[human + "ToeBase"][0] - p[human + "Foot"][0])[0]))
            for body, pos in ((hip, hip_position), (knee, knee_position), (shoulder, shoulder_position), (elbow, elbow_position), (wrist, wrist_position)):
                targets[body] = (pos, R.identity())
            targets[ankle] = (ankle_position, foot_rotation)
        for body, (pos, rot) in targets.items():
            tasks[body].set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot.as_quat(scalar_first=True)), pos))
        posture.set_target(configuration.data.qpos.copy())
        for _ in range(40 if frame == 0 else 12):
            velocity = mink.solve_ik(configuration, list(tasks.values()) + [posture], 1 / 30, "daqp", 0.05, limits)
            configuration.integrate_inplace(velocity, 1 / 30)
        frames.append(configuration.data.qpos.copy())
    qpos = np.array(frames)
    # Refine both foot heights while retaining each foot's source toe lift.
    shoes = []
    for side in ("left", "right"):
        g = model.geom(f"{side}_foot_link_collision_1").id
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        shoes.append((g, model.mesh_vert[start:start + count].copy()))
    from scipy.optimize import least_squares
    # Root height and the leg joints can adjust without changing the punch.
    leg_indices = np.array([2] + list(range(8, 18)))
    lower = np.r_[-np.inf, model.jnt_range[2:12, 0]]
    upper = np.r_[np.inf, model.jnt_range[2:12, 1]]
    def heights(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return np.array([(vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2].min() for g, vertices in shoes])
    foot_z = np.column_stack([p[side + "ToeBase"][:, 2] for side in ("Left", "Right")])
    lift = np.maximum(0, (foot_z - np.quantile(foot_z, 0.1, axis=0)) * 0.65)
    for f in range(len(qpos)):
        q = qpos[f].copy()
        target = lift[f]
        reference = q[leg_indices].copy()
        def residual(x):
            q[leg_indices] = x
            return np.r_[100 * (heights(q) - target), (x - reference) * np.r_[1., np.full(10, 0.3)]]
        result = least_squares(residual, np.clip(reference, lower + 1e-8, upper - 1e-8), bounds=(lower, upper), max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        qpos[f, leg_indices] = result.x
        # Remove tiny residual penetration without altering limb articulation.
        qpos[f, 2] += max(0, -heights(qpos[f]).min())
    motion = dict(fps=30., root_pos=qpos[:, :3], root_rot=qpos[:, [4, 5, 6, 3]], dof_pos=qpos[:, 7:], local_body_pos=None, body_names=None)
    output = Path("motions/sprout_cross_right")
    with output.with_suffix(".pkl").open("wb") as stream:
        pickle.dump(motion, stream)
    np.savetxt(output.with_suffix(".csv"), np.column_stack([motion["root_pos"], motion["root_rot"], motion["dof_pos"]]), delimiter=",")
    floor = np.array([heights(q) for q in qpos])
    violation = np.maximum(model.jnt_range[1:, 0] - qpos[:, 7:], qpos[:, 7:] - model.jnt_range[1:, 1])
    report = dict(frames=len(qpos), fps=30, duration_seconds=(len(qpos)-1)/30, finite=bool(np.isfinite(qpos).all()),
                  minimum_shoe_clearance_m=float(floor.min()), maximum_foot_height_error_m=float(abs(floor-lift).max()),
                  max_joint_limit_violation_rad=float(max(0, violation.max())), method="Anatomical segment directions and foot contact refinement",
                  playback="Kinematic reference; dynamic feasibility not validated")
    output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
