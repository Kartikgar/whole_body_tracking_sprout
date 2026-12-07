"""Checks for the opt-in Sprout capsule foot model (requires the vendor assets)."""

import re
import unittest

import mujoco
import numpy as np

from mjlab.scene import Scene
from whole_body_tracking_mjlab.robots.sprout import SPROUT_MODEL_DIR, get_sprout_xml_path
from whole_body_tracking_mjlab.tasks.tracking.config.sprout.flat_env_cfg import sprout_flat_env_cfg


def _has_sprout_assets() -> bool:
    try:
        get_sprout_xml_path(SPROUT_MODEL_DIR)
        return True
    except FileNotFoundError:
        return False


@unittest.skipUnless(_has_sprout_assets(), "Sprout model assets are not installed")
class SproutFootContactModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {}
        cls.foot_ids = {}
        for mode in ("mesh", "g1"):
            cfg = sprout_flat_env_cfg()
            cfg.scene.num_envs = 1
            if mode == "mesh":
                assert cfg.scene.entities["robot"].foot_contact_model == "mesh"
            cfg.scene.entities["robot"].foot_contact_model = mode
            model = Scene(cfg.scene, device="cpu").compile()
            pattern = cfg.events["physics_material"].params["asset_cfg"].geom_names
            cls.models[mode] = model
            cls.foot_ids[mode] = [
                i for i in range(model.ngeom)
                if re.fullmatch(pattern, model.geom(i).name.removeprefix("robot/"))
            ]

    def test_default_meshes_and_opt_in_capsules(self):
        expected_mesh_geoms = 6 if get_sprout_xml_path(SPROUT_MODEL_DIR).name == "robot.xml" else 4
        for mode, count, geom_type in (("mesh", expected_mesh_geoms, mujoco.mjtGeom.mjGEOM_MESH),
                                       ("g1", 14, mujoco.mjtGeom.mjGEOM_CAPSULE)):
            model, ids = self.models[mode], self.foot_ids[mode]
            self.assertEqual(len(ids), count)
            self.assertTrue(np.all(model.geom_type[ids] == geom_type))
        model, ids = self.models["g1"], self.foot_ids["g1"]
        np.testing.assert_allclose(model.geom_size[ids, 0], 0.01)
        np.testing.assert_allclose(model.geom_friction[ids, 0], 0.6)
        np.testing.assert_allclose(model.geom_solref[ids, 0], 0.02)
        self.assertTrue(np.all(model.geom_condim[ids] == 3))

    def test_robot_dynamics_and_body_order_are_preserved(self):
        mesh, capsules = self.models["mesh"], self.models["g1"]
        for field in ("body_mass", "body_inertia", "body_ipos", "jnt_range", "actuator_gear"):
            np.testing.assert_allclose(getattr(mesh, field), getattr(capsules, field))
        self.assertEqual((mesh.nq, mesh.nv, mesh.nu), (capsules.nq, capsules.nv, capsules.nu))
        self.assertEqual([mesh.body(i).name for i in range(mesh.nbody)],
                         [capsules.body(i).name for i in range(capsules.nbody)])

    def test_capsules_fit_shoe_footprint_and_sole_height(self):
        mesh, capsules = self.models["mesh"], self.models["g1"]
        for side in ("left", "right"):
            gid = mesh.geom(f"robot/{side}_foot_link_collision_1").id
            mid = mesh.geom_dataid[gid]
            start, count = mesh.mesh_vertadr[mid], mesh.mesh_vertnum[mid]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, mesh.geom_quat[gid])
            vertices = mesh.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + mesh.geom_pos[gid]
            lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            lows, highs = [], []
            for index in range(1, 8):
                gid = capsules.geom(f"robot/{side}_foot{index}_collision").id
                mujoco.mju_quat2Mat(rotation, capsules.geom_quat[gid])
                axis = rotation.reshape(3, 3)[:, 2]
                radius, half_length = capsules.geom_size[gid, :2]
                extent = np.abs(axis) * half_length + radius
                lows.append(capsules.geom_pos[gid] - extent)
                highs.append(capsules.geom_pos[gid] + extent)
            np.testing.assert_allclose(np.min(lows, axis=0), lower, atol=1e-6)
            np.testing.assert_allclose(np.max(highs, axis=0)[:2], upper[:2], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
