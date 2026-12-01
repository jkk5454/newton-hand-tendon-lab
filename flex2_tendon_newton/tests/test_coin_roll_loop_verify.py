"""State-machine regression fixtures only; these constructed samples are not physical demonstrations."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coin_roll_loop_verify import evaluate, mask_telemetry


class Fixture:
    substeps = 8

    def __init__(self):
        self.rows = []
        self.y = 20.0

    def add(self, y, axis, loads, *, faces=None, under=0.0, samples=1):
        for _ in range(samples):
            k = len(self.rows) + 1
            f = np.zeros(7)
            f[list(loads)] = 0.1
            neg = np.zeros(7)
            pos = np.zeros(7)
            if faces:
                minus, plus = faces
                neg[minus] = 0.1
                pos[plus] = 0.1
            dy = (y - self.y) / self.substeps
            self.y = y
            obs = {
                "first_solver_step": (k - 1) * self.substeps + 1,
                "last_solver_step": k * self.substeps,
                "time_s": k / 30,
                "max_position_integrator_error_mm": 0.0,
                "max_rotation_integrator_error_rad": 0.0,
                "max_boundary_position_jump_mm": 0.0,
                "max_boundary_rotation_jump_rad": 0.0,
                "indexward_step_delta_mm": [dy] * self.substeps,
                "indexward_lane": (y + 30) / 60,
                "palmar_depth_mm": under,
                "mcp_width_mm": 60.0,
                **mask_telemetry(np.repeat(f[None, :], self.substeps, axis=0)),
            }
            self.rows.append(
                {
                    "frame": k,
                    "center_palm_mm": [145.0, y, 12.0],
                    "axis_palm": axis,
                    "peak_window_N": f.tolist(),
                    "loads": f.tolist(),
                    "negative_N": neg.tolist(),
                    "positive_N": pos.tolist(),
                    "max_overlap_mm": 0.01,
                    "min_height_mm": 12.0,
                    "loop_measurement": obs,
                }
            )

    def initialize(self):
        self.add(20.0, [0.0, -1.0, 0.0], (0, 1), faces=(0, 1), samples=3)

    def roll(self, polarity):
        self.add(4.0, [0.0, 0.0, -polarity], (1,))
        self.add(-4.0, [0.0, polarity, 0.0], (1, 2), faces=(2, 1) if polarity == 1 else (1, 2), samples=7)
        self.add(-13.0, [0.0, 0.0, polarity], (2,))
        self.add(-24.0, [0.0, -polarity, 0.0], (2, 3), faces=(2, 3) if polarity == 1 else (3, 2), samples=7)

    def return_thumb(self, new_polarity):
        self.add(-24.0, [0.0, 1.0, 0.0], (3, 4))
        self.add(-22.0, [0.0, 1.0, 0.0], (4,), under=1.0, samples=2)
        self.add(-4.0, [0.0, 0.0, 1.0], (4,), under=4.0, samples=2)
        self.add(14.0, [0.0, -1.0, 0.0], (0, 4), under=3.0)
        self.add(
            20.0, [0.0, -new_polarity, 0.0], (0, 1), faces=(0, 1) if new_polarity == 1 else (1, 0), samples=7
        )

    def score(self):
        return evaluate(self.rows, [145.0, 20.0, 12.0], [0.0, -1.0, 0.0], self.substeps)


class LoopVerification(unittest.TestCase):
    def test_thumb_handoff_time_is_independent_of_physics_substeps(self):
        for substeps in (32,64,128):
            for overlap in (substeps//8-1,substeps//8):
                with self.subTest(substeps=substeps,overlap=overlap):
                    f=Fixture()
                    f.substeps=substeps
                    f.initialize()
                    f.roll(1)
                    f.add(-24.,[0.,1.,0.],(3,4))
                    force=np.zeros((substeps,7))
                    force[:,3]=.1
                    force[:overlap,4]=.1
                    f.rows[-1]['loop_measurement'].update(mask_telemetry(force))
                    out=f.score()
                    self.assertEqual(len(out['events']),3+int(overlap==substeps//8))

    def test_outward_exclusion_identifies_multiple_contact_groups_and_duration(self):
        for beat in (1, 2):
            with self.subTest(beat=beat):
                f = Fixture()
                f.initialize()
                if beat == 2:
                    f.roll(1)
                    f.rows = f.rows[:-8]
                outer, name = (3, "LF") if beat == 1 else (0, "FF")
                f.add(f.y, [0., 1., 0.], (outer, 5))
                row = f.rows[-1]
                row["peak_window_N"][4] = .003
                row["loads"][4] = .003
                row["loads"][outer] *= 7 / 8
                row["loop_measurement"]["contact_bits"][0] &= ~(1 << outer)
                out = f.score()
                self.assertEqual(out["failure"], dict(frame=row["frame"], reason="outward_excluded_contact"))
                details = out["outward_excluded_contact"]
                self.assertEqual(details["phase"], ("out_MF_RF", "out_RF_LF")[beat - 1])
                self.assertEqual(details["peak_window_N"], {name: .1, "palm": .1})
                self.assertEqual(details["contact_ticks"], {name: 7, "palm": 8})

    def test_two_ordered_loops_with_changed_coin_face_parity(self):
        f = Fixture()
        f.initialize()
        f.roll(1)
        f.return_thumb(-1)
        f.roll(-1)
        f.return_thumb(1)
        out = f.score()
        self.assertTrue(out["meets_target"])
        self.assertEqual(out["certified_loops"], 2)
        self.assertEqual(out["outward_two_beat_count"], 2)
        self.assertEqual(out["longest_qualified_outward_streak"], [7,7])
        self.assertEqual(out["next_required"], "out_MF_RF")

    def test_dorsal_replay_and_unloaded_thumb_cannot_close_loop(self):
        f = Fixture()
        f.initialize()
        f.roll(1)
        f.return_thumb(1)
        for mutate, expected in (("no_palmar", "palmar_carry"), ("thumb_taps_only", "index_receives")):
            with self.subTest(mutate=mutate):
                g = copy.deepcopy(f)
                for row in g.rows:
                    obs = row["loop_measurement"]
                    if mutate == "no_palmar":
                        obs["palmar_depth_mm"] = -8.0
                    elif row["frame"] == 25:
                        # The FF and thumb touch while stationary. All travel on this frame happens after the thumb releases.
                        n = g.substeps // 2
                        dy = sum(obs["indexward_step_delta_mm"])
                        obs["indexward_step_delta_mm"] = [0.0] * n + [dy / n] * n
                        obs["contact_bits"][n:] = [1] * n
                        obs["loaded_bits"][n:] = [1] * n
                        row["loads"][4] = 0.05
                result = g.score()
                self.assertEqual(result["certified_loops"], 0)
                self.assertEqual(result["next_required"], expected)

    def test_reset_inside_episode_rejected(self):
        f = Fixture()
        f.initialize()
        f.roll(1)
        f.return_thumb(1)
        f.rows[19]["loop_measurement"]["max_boundary_position_jump_mm"] = 40.0
        out = f.score()
        self.assertEqual(out["certified_loops"], 0)
        self.assertEqual(out["failure"]["reason"], "discontinuous_live_coin_state")

    def test_flight_without_hand_support_ends_return(self):
        f = Fixture()
        f.initialize()
        f.roll(1)
        f.add(-24.0, [0.0, 1.0, 0.0], (), samples=3)
        out = f.score()
        self.assertEqual(out["failure"]["reason"], "unsupported_coin_during_return")


if __name__ == "__main__":
    unittest.main()
