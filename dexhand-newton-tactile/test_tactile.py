"""Analytic checks for signs, temporal state and moving coordinate frames."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from tactile import Layout, SurfaceTaxels

wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", str(Path(__file__).resolve().parent / ".cache/warp"))


class TestReadout(unittest.TestCase):
    def setUp(self):
        layout = Layout(["pad"], ["link"], np.array([[.002, 0, 0]]), np.array([[0, 0, 1]]),
                        np.array([0]), np.array([0]))
        self.sensor = SurfaceTaxels(layout, "cpu", sphere_radius=.01)

    def read(self, depth, hand_rot=None, translation=(0, 0, 0), velocity=(0, 0, 0), spin=(0, 0, 0),
             hand_spin=(0, 0, 0), back=False):
        rot = Rotation.identity() if hand_rot is None else hand_rot
        translation = np.asarray(translation)
        point = translation + rot.apply([.002, 0, 0])
        center = point + rot.apply([0, 0, (.01 - depth) * (-1 if back else 1)])
        def array(value, dtype):
            return wp.array([value], dtype=dtype, device="cpu")
        zero = np.zeros(3)
        state = SimpleNamespace(body_q=array([*translation, *rot.as_quat()], wp.transform),
                                body_qd=array([*zero, *rot.apply(hand_spin)], wp.spatial_vector))
        self.sensor.read(state, array(zero, wp.vec3), array([*center, *rot.as_quat()], wp.transform),
                         array([*rot.apply(velocity), *rot.apply(spin)], wp.spatial_vector), 0)
        return self.sensor.snapshot()

    def test_hysteresis_reset_and_back_face(self):
        for d, expected in [(.00015, False), (.00025, True), (.00015, True), (.00005, False)]:
            self.assertEqual(bool(self.read(d)["contact"][0]), expected)
        self.read(.0003)
        self.sensor.reset()
        self.assertFalse(self.read(.00015)["contact"][0])
        rear = self.read(.001, back=True)
        self.assertLess(rear["gap_m"][0], 0)
        self.assertEqual(rear["depth_m"][0], 0)
        np.testing.assert_array_equal(rear["force_local_N"], 0)

    def test_force_sign_cone_and_world_transform(self):
        motion = dict(velocity=(2, 0, -.1))
        sample = self.read(.001, **motion)
        rotated = self.read(.001, hand_rot=Rotation.from_euler("xyz", [48, -29, 81], degrees=True),
                            translation=(.12, -.05, .3), **motion)
        load = 180 * .001 + .12 * .1
        np.testing.assert_allclose(sample["force_local_N"][0], [.7 * load, 0, -load], atol=1e-6)
        np.testing.assert_allclose(sample["force_local_N"], rotated["force_local_N"], atol=1e-5)
        self.assertAlmostEqual(float(self.read(-.005)["gap_m"][0]), .005, places=6)

    def test_relative_velocity_includes_both_angular_terms(self):
        # At p=(2,0,0) mm, hand spin around +Z moves the site toward +Y.
        self.assertAlmostEqual(float(self.read(.001, hand_spin=(0, 0, 1))["force_local_N"][0, 1]),
                               -.8 * .002, places=6)
        # The bottom of a sphere spinning around +Y moves toward -X.
        self.assertAlmostEqual(float(self.read(.001, spin=(0, 1, 0))["force_local_N"][0, 0]),
                               -.8 * .009, places=6)


if __name__ == "__main__":
    unittest.main()
