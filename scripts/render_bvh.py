"""Render a BVH human skeleton with a timestamp for selecting motion segments.

Run using the local GMR environment; supports its LAFAN1 BVH layout.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from general_motion_retargeting.utils.lafan_vendor.utils import quat_fk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    header = source.read_text().split("Frame Time:", 1)[1].splitlines()[0]
    fps = round(1.0 / float(header.strip()))
    anim = read_bvh(str(source))
    _, positions = quat_fk(anim.quats, anim.pos, anim.parents)
    # Same world-coordinate conversion as GMR's LAFAN1 loader, in meters.
    axes = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    positions = positions @ axes.T / 100
    camera_path = gaussian_filter1d(positions[:, 0], sigma=fps / 2, axis=0)
    model = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.7 0.7 0.7"/>
        <global offwidth="640" offheight="480"/></visual>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="0.18 0.23 0.29"
                 rgb2="0.12 0.16 0.21" width="128" height="128"/>
        <material name="floor" texture="checker" texrepeat="2 2" texuniform="true"/>
      </asset>
      <worldbody><light pos="0 0 4"/>
        <geom type="plane" size="0 0 0.1" material="floor"/>
      </worldbody>
    </mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.distance = 3.7
    camera.azimuth = 135
    camera.elevation = -12
    edges = [(int(parent), i) for i, parent in enumerate(anim.parents) if parent >= 0]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshots = []
    snapshot_ids = set(np.linspace(0, len(positions) - 1, 12, dtype=int))
    with imageio.get_writer(output, fps=fps, codec="libx264", quality=7, macro_block_size=1) as writer:
        for frame, points in enumerate(positions):
            camera.lookat[:] = camera_path[frame]
            camera.lookat[2] = 0.95
            renderer.update_scene(data, camera=camera)
            scene = renderer.scene
            for parent, child in edges:
                geom = scene.geoms[scene.ngeom]
                color = [0.2, 0.8, 1.0, 1.0] if anim.bones[child].startswith("Left") else [1.0, 0.65, 0.25, 1.0]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                   np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.025, points[parent], points[child])
                scene.ngeom += 1
            for i, point in enumerate(points):
                geom = scene.geoms[scene.ngeom]
                radius = 0.085 if anim.bones[i] == "Head" else 0.033
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.full(3, radius), point, np.eye(3).ravel(), np.array([0.9, 0.95, 1.0, 1.0]))
                scene.ngeom += 1
            rgb = renderer.render()
            cv2.putText(rgb, source.stem + " | Human mocap", (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            seconds = frame / fps
            cv2.putText(rgb, f"{int(seconds // 60):02d}:{seconds % 60:05.2f} | frame {frame} | {fps} fps", (15, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            writer.append_data(rgb)
            if frame in snapshot_ids:
                snapshots.append(rgb.copy())
            if frame % (fps * 30) == 0:
                print(f"Rendered {seconds:.0f}/{len(positions) / fps:.0f} seconds", flush=True)
    renderer.close()
    sheet = np.concatenate([np.concatenate(snapshots[i:i + 4], axis=1) for i in range(0, 12, 4)], axis=0)
    imageio.imwrite(output.with_suffix(".jpg"), sheet)
    print(f"Saved {len(positions)} frames to {output}")


if __name__ == "__main__":
    main()
