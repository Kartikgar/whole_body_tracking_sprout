"""Extract a Mixamo FBX, then retarget its calibrated world poses with local GMR.

Run extract with Python + ufbx; retarget/render with the GMR Python environment.
The render is kinematic reference playback, not a simulated tracking policy.
"""

import argparse
import json
import os
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial.transform import Rotation


def extract(args):
    import ufbx

    scene = ufbx.load_file(str(args.input))
    # Keep node wrappers alive: ufbx's Python wrapper shares native node owners.
    source_nodes = list(scene.nodes)
    names = [n.name for n in source_nodes if n.name.startswith("mixamorig:")]
    # Mixamo: X left, Y up, Z forward. Robot: X forward, Y left, Z up.
    axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])

    def poses(nodes):
        lookup = {n.name: n for n in nodes}
        positions, rotations = [], []
        for name in names:
            mat = np.array(lookup[name].node_to_world).T
            positions.append(axes @ mat[:, 3] * scene.settings.unit_meters)
            rotations.append(axes @ mat[:, :3])
        return np.array(positions), np.array(rotations)

    rest_pos, rest_rot = poses(source_nodes)
    fps = scene.settings.frames_per_second
    times = np.arange(round((scene.anim.time_end - scene.anim.time_begin) * fps) + 1) / fps
    positions, rotations = [], []
    evaluated_scenes = []
    evaluated_nodes = []
    for time in times:
        evaluated = ufbx.evaluate_scene(scene, scene.anim, scene.anim.time_begin + time)
        nodes = list(evaluated.nodes)
        evaluated_scenes.append(evaluated)
        evaluated_nodes.append(nodes)
        pos, rot = poses(nodes)
        positions.append(pos)
        rotations.append(rot)
    np.savez(args.output, names=[n.split(":", 1)[1] for n in names],
             positions=positions, rotations=rotations, rest_pos=rest_pos,
             rest_rot=rest_rot, fps=fps)
    print(f"Extracted {len(times)} frames at {fps} Hz to {args.output}")


def retarget(args):
    import mujoco
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = np.load(args.input)
    names = list(data["names"])
    lookup = {n: i for i, n in enumerate(names)}
    source_config = IK_CONFIG_DICT["bvh_lafan1"]["sprout"]
    config = json.loads(Path(source_config).read_text())
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["sprout"]))
    rest = mujoco.MjData(model)
    mujoco.mj_forward(model, rest)
    # Put Sprout's sole frames on the floor for calibration.
    sole_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in ("left_sole_link", "right_sole_link")]
    rest.qpos[2] -= min(rest.xpos[i, 2] for i in sole_ids)
    mujoco.mj_forward(model, rest)
    root_source = data["rest_pos"][lookup["Hips"]]

    # Calibrate each world orientation and local position offset against the
    # FBX bind pose, preserving the existing Sprout IK task weights/scales.
    aliases = {"LeftFootMod": "LeftFoot", "RightFootMod": "RightFoot"}
    for table in (config["ik_match_table1"], config["ik_match_table2"]):
        for body, entry in table.items():
            human = entry[0]
            index = lookup[aliases.get(human, human)]
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            robot_rotation = Rotation.from_quat(rest.xquat[body_id], scalar_first=True)
            bind_rotation = Rotation.from_matrix(data["rest_rot"][index])
            entry[4] = (bind_rotation.inv() * robot_rotation).as_quat(scalar_first=True).tolist()
            scaled_pos = (root_source * config["human_scale_table"]["Hips"]
                          + (data["rest_pos"][index] - root_source)
                          * config["human_scale_table"][human])
            entry[3] = robot_rotation.inv().apply(rest.xpos[body_id] - scaled_pos).tolist()
    config_path = output.with_suffix(".mapping.json")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    IK_CONFIG_DICT["mixamo_calibrated"] = {"sprout": config_path}
    solver = GeneralMotionRetargeting("mixamo_calibrated", "sprout", verbose=False)
    solver.configuration.update(rest.qpos)
    frames = []
    for frame in range(len(data["positions"])):
        human_data = {}
        for human in config["human_scale_table"]:
            index = lookup[aliases.get(human, human)]
            human_data[human] = [data["positions"][frame, index].copy(),
                                Rotation.from_matrix(data["rotations"][frame, index]).as_quat(scalar_first=True)]
        # Converge the initial stance before advancing through time.
        for _ in range(15 if frame == 0 else 1):
            qpos = solver.retarget(human_data)
        frames.append(qpos)
    qpos = np.array(frames)
    # Measure the actual shoe surfaces, not the sole body origins. A global
    # minimum over the whole clip lifted every standing pose when a single
    # landing frame was lower. Anchor source contact frames individually and
    # interpolate their corrections through flight to preserve the jump.
    shoe_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                f"{side}_foot_link_collision_1")
                for side in ("left", "right")]
    shoe_vertices = []
    for geom_id in shoe_ids:
        mesh = model.geom_dataid[geom_id]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        shoe_vertices.append(model.mesh_vert[start:start + count].copy())
    floor_heights = []
    for q in qpos:
        rest.qpos[:] = q
        mujoco.mj_forward(model, rest)
        floor_heights.append([float((vertices @ rest.geom_xmat[g].reshape(3, 3).T
                                     + rest.geom_xpos[g])[:, 2].min())
                              for g, vertices in zip(shoe_ids, shoe_vertices)])
    floor_heights = np.array(floor_heights)
    source_toes = data["positions"][:, [lookup["LeftToeBase"], lookup["RightToeBase"]], 2]
    source_ground = np.quantile(source_toes, 0.1, axis=0)
    source_contacts = source_toes - source_ground < 0.015
    contacts = source_contacts.any(axis=1)
    support_height = floor_heights.min(axis=1)
    contact_indices = np.flatnonzero(contacts)
    correction = np.interp(np.arange(len(qpos)), contact_indices,
                           -support_height[contacts])
    # Keep the shoes above the plane during transitional frames, too.
    correction = np.maximum(correction, -support_height)
    qpos[:, 2] += correction
    motion = dict(fps=float(data["fps"]), root_pos=qpos[:, :3],
                  root_rot=qpos[:, [4, 5, 6, 3]], dof_pos=qpos[:, 7:],
                  local_body_pos=None, body_names=None)
    with output.open("wb") as stream:
        pickle.dump(motion, stream)
    # Generalized coordinates in the same xyzw convention as the GMR pickle.
    np.savetxt(output.with_suffix(".csv"), np.column_stack([motion["root_pos"], motion["root_rot"], motion["dof_pos"]]), delimiter=",")
    limited = model.jnt_limited[1:].astype(bool)
    ranges = model.jnt_range[1:]
    violation = np.maximum(ranges[:, 0] - qpos[:, 7:], qpos[:, 7:] - ranges[:, 1])[:, limited]
    report = dict(frames=len(qpos), fps=motion["fps"], duration_seconds=(len(qpos)-1)/motion["fps"],
                  finite=bool(np.isfinite(qpos).all()),
                  max_joint_limit_violation_rad=float(max(0, violation.max())),
                  contact_frames=int(contacts.sum()),
                  max_support_clearance_on_contact_m=float(np.abs(support_height[contacts] + correction[contacts]).max()),
                  min_shoe_clearance_m=float((floor_heights + correction[:, None]).min()),
                  max_other_foot_clearance_on_double_contact_m=float((floor_heights + correction[:, None])[source_contacts.all(axis=1)].max()),
                  floor_correction_min_m=float(correction.min()), floor_correction_max_m=float(correction.max()),
                  root_height_min_m=float(qpos[:, 2].min()), root_height_max_m=float(qpos[:, 2].max()),
                  playback="kinematic reference; dynamic feasibility not validated")
    output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def render(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import imageio.v2 as imageio
    from general_motion_retargeting.params import ROBOT_XML_DICT

    with open(args.input, "rb") as stream:
        motion = pickle.load(stream)
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["sprout"]))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    renderer = mujoco.Renderer(model, height=720, width=960)
    option = mujoco.MjvOption()
    option.geomgroup[1] = 0  # Hide collision hulls; render the textured visual mesh.
    camera = mujoco.MjvCamera()
    camera.lookat[:] = np.mean(motion["root_pos"], axis=0)
    camera.lookat[2] = 0.85
    camera.distance = 3.1
    camera.azimuth = 135
    camera.elevation = -12
    human = None
    if args.human:
        import cv2
        human = np.load(args.human)
        human_names = list(human["names"])
        if len(human["positions"]) != len(motion["root_pos"]) or abs(float(human["fps"]) - motion["fps"]) > 1e-6:
            raise ValueError("Human and robot frame counts and frame rates must match.")
        chains = [["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End"]]
        for side in ("Left", "Right"):
            chains.extend([["Hips", side + "UpLeg", side + "Leg", side + "Foot", side + "ToeBase", side + "Toe_End"],
                           ["Spine2", side + "Shoulder", side + "Arm", side + "ForeArm", side + "Hand"]])
        edges = [(human_names.index(a), human_names.index(b)) for chain in chains
                 for a, b in zip(chain[:-1], chain[1:]) if a in human_names and b in human_names]
        if "parents" in human:
            edges = [(int(parent), child) for child, parent in enumerate(human["parents"]) if parent >= 0]
        human_camera = mujoco.MjvCamera()
        human_camera.lookat[:] = np.mean(human["positions"][:, human_names.index("Hips")], axis=0)
        human_camera.lookat[2] = 1.15
        human_camera.distance = 4.7
        human_camera.azimuth = camera.azimuth
        human_camera.elevation = camera.elevation
        human_option = mujoco.MjvOption()
        human_option.geomgroup[1:] = 0

    snapshots = []
    with imageio.get_writer(args.output, fps=motion["fps"], codec="libx264", quality=8, macro_block_size=1) as writer:
        for i in range(len(motion["root_pos"])):
            data.qpos[:] = np.r_[motion["root_pos"][i], motion["root_rot"][i][[3, 0, 1, 2]], motion["dof_pos"][i]]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            rgb = renderer.render()
            if human is not None:
                renderer.update_scene(data, camera=human_camera, scene_option=human_option)
                scene = renderer.scene
                points = human["positions"][i]
                for a, b in edges:
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                       np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                       np.array([0.15, 0.75, 0.95, 1.0]))
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.025, points[a], points[b])
                    scene.ngeom += 1
                for index in set(v for edge in edges for v in edge):
                    geom = scene.geoms[scene.ngeom]
                    radius = 0.075 if human_names[index] == "Head" else 0.032
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                                       np.full(3, radius), points[index], np.eye(3).ravel(),
                                       np.array([0.85, 0.95, 1.0, 1.0]))
                    scene.ngeom += 1
                human_rgb = renderer.render()
                rgb = np.concatenate([human_rgb, rgb], axis=1)
                cv2.putText(rgb, args.human_label, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(rgb, "Sprout: corrected retarget", (985, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(rgb, f"{i / motion['fps']:.2f} s | kinematic playback", (25, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.append_data(rgb)
            if i in np.linspace(0, len(motion["root_pos"])-1, 8, dtype=int):
                snapshots.append(rgb.copy())
    imageio.imwrite(str(Path(args.output).with_suffix(".jpg")), np.concatenate([np.concatenate(snapshots[:4], axis=1), np.concatenate(snapshots[4:], axis=1)], axis=0))
    renderer.close()
    print(f"Saved preview to {args.output}")


def clearance(args):
    """Constrain gripper mesh clearance by changing arm joints only."""
    import mujoco
    from scipy.optimize import minimize
    from scipy.ndimage import gaussian_filter1d
    from general_motion_retargeting.params import ROBOT_XML_DICT

    with open(args.input, "rb") as stream:
        motion = pickle.load(stream)
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["sprout"]))
    data = mujoco.MjData(model)
    original = np.column_stack([motion["root_pos"], motion["root_rot"][:, [3, 0, 1, 2]], motion["dof_pos"]])
    corrected = original.copy()
    report = {}
    for side in ("left", "right"):
        joints = [f"{side}_{name}_joint" for name in
                  ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch")]
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joints]
        indices = model.jnt_qposadr[joint_ids]
        bounds = model.jnt_range[joint_ids]
        geoms = []
        for g in range(model.ngeom):
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
            if body.startswith(side + "_gripper") and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                geoms.append((g, model.mesh_vert[start:start + count].copy()))

        def height(q):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            return min(float((v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2].min())
                       for g, v in geoms)

        before = np.array([height(q) for q in original])
        weights = np.array([10.0, 10.0, 10.0, 0.2, 10.0, 10.0])

        def project(frame, desired):
            q = corrected[frame].copy()
            reference = original[frame, indices]

            def constraint(x):
                q[indices] = x
                return height(q) - 0.012

            initial = desired.copy()
            # Seed a folded elbow, choosing the same anatomical branch across
            # frames rather than switching between shoulder/elbow solutions.
            initial[3] += -0.7 if side == "left" else 0.7
            result = minimize(lambda x: np.sum(weights * (x - desired)**2),
                              np.clip(initial, bounds[:, 0], bounds[:, 1]),
                              method="SLSQP", bounds=bounds,
                              constraints={"type": "ineq", "fun": constraint},
                              options={"ftol": 1e-10, "maxiter": 120})
            if not result.success or constraint(result.x) < -1e-6:
                raise RuntimeError(f"{side} frame {frame}: clearance solve failed: {result.message}")
            corrected[frame, indices] = result.x

        for frame in np.flatnonzero(before < 0.025):
            project(frame, original[frame, indices])
        # Spread corrections around the landing so the change enters/exits
        # smoothly, then project again to enforce the surface constraint.
        delta = gaussian_filter1d(corrected[:, indices] - original[:, indices], 1.5, axis=0)
        corrected[:, indices] = original[:, indices] + delta
        for frame in range(len(corrected)):
            if height(corrected[frame]) < 0.012:
                project(frame, corrected[frame, indices])
        after = np.array([height(q) for q in corrected])
        report[side] = dict(minimum_before_m=float(before.min()), minimum_after_m=float(after.min()),
                            max_joint_adjustment_rad=float(np.abs(corrected[:, indices] - original[:, indices]).max()))
    assert np.array_equal(corrected[:, :20], original[:, :20])  # Root, legs, neck unchanged.
    motion["dof_pos"] = corrected[:, 7:]
    with open(args.output, "wb") as stream:
        pickle.dump(motion, stream)
    np.savetxt(Path(args.output).with_suffix(".csv"),
               np.column_stack([motion["root_pos"], motion["root_rot"], motion["dof_pos"]]), delimiter=",")
    Path(args.output).with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "retarget", "clearance", "render"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--human", help="Extracted human world-pose NPZ for synchronized comparison rendering.")
    parser.add_argument("--human-label", default="Human: source Mixamo skeleton")
    args = parser.parse_args()
    globals()[args.mode](args)
