"""Live batched MuJoCo stepping for the Newton CPU Flex2 model used by the palmar-loop benchmark."""

import ctypes
import hashlib
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import sys

import mujoco as mj
import numpy as np

from coin_roll_loop_verify import ANATOMY, orientation_error

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/coin_validation/continuous_two_cycles/native"
PACK = ROOT / "references/coin_roll_palmar_cycle.npz"
STATE = mj.mjtState.mjSTATE_INTEGRATION
STEPS = 32


def prepare_reference(source, commands):
    required = (
        "solver_model.mjb",
        "executed.npz",
        "report.json",
        "loop_audit.json",
        "frames.json",
        "initial_solver_state.npy",
    )
    if all((source / name).is_file() for name in required):
        return

    source.parent.mkdir(parents=True, exist_ok=True)
    with (source.parent / (source.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not all((source / name).is_file() for name in required):
            # Torch may be supplied by a separate environment that also contains a different MuJoCo Warp.
            # Isolate model compilation in the ordinary Newton runner environment.
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "coin_roll_newton_mj.py"),
                    "--commands",
                    str(commands),
                    "--output",
                    str(source),
                ],
                check=True,
            )


class Physics:
    def __init__(self, count, workers=8):
        prepare_reference(SOURCE, PACK)
        self.m = m = mj.MjModel.from_binary_path(str(SOURCE / "solver_model.mjb"))
        m.opt.timestep = 1 / 960
        self.data = [mj.MjData(m) for _ in range(count)]
        self.workers = workers
        code = ROOT / "coin_palmar_batch.cc"
        path = (
            ROOT
            / ".runtime"
            / (
                "coin_ppo_"
                + hashlib.sha256(code.read_bytes() + mj.__version__.encode()).hexdigest()[:14]
                + ".so"
            )
        )
        if not path.exists():
            lib = Path(mj.__file__).parent
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                out = Path(tmp) / path.name
                subprocess.run(
                    [
                        "g++",
                        "-std=c++17",
                        "-O3",
                        "-fopenmp",
                        "-fPIC",
                        "-shared",
                        str(code),
                        "-I" + str(lib / "include"),
                        str(next(lib.glob("libmujoco.so.*"))),
                        "-Wl,-rpath," + str(lib),
                        "-o",
                        str(out),
                    ],
                    check=True,
                )
                os.replace(out, path)
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.lib = ctypes.CDLL(str(path))
        self.call = self.lib.advance
        self.call.argtypes = [
            ptr,
            ptr,
            integer,
            integer,
            ptr,
            integer,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            integer,ptr,
        ]
        self.call.restype = None

        def body(name):
            return next(i for i in range(m.nbody) if m.body(i).name.endswith("_" + name))

        palm, coin = body("WR2_Link"), body("training_coin")
        geom = int(np.flatnonzero(m.geom_bodyid == coin).item())
        joint = m.body_jntadr[coin]
        self.ids = np.array(
            [palm, coin, geom, m.jnt_qposadr[joint], m.jnt_dofadr[joint], *map(body, ANATOMY)], np.int32
        )
        digits = ("FF", "MF", "RF", "LF", "TH", "WR2")
        self.groups = np.array(
            [
                next((k for k, t in enumerate(digits) if m.body(b).name.split("_Link_")[-1].startswith(t)), 6)
                for b in m.geom_bodyid
            ],
            np.int32,
        )
        self.count = count
        self.feedback = None
        self.pointers = np.array([d._address for d in self.data], np.uintp)

    def step(self, controls, indices=None, phases=None, multipliers=None):
        u = np.ascontiguousarray(controls, np.float32)
        n, h, k, nu = u.shape
        pointers = self.pointers if indices is None else self.pointers[indices]
        if n != len(pointers) or k != STEPS or nu != (38 if getattr(self,"winches",None) is not None else self.m.nu):
            raise ValueError("Expected one 32-substep command per frame and world")
        s = np.empty((n, h, 63))
        bits = np.empty((n, h, k, 2), np.uint8)
        delta = np.empty((n, h, k))
        extra = [None] * 5 + [8]
        if getattr(self,"winches",None) is not None and self.feedback is not None:
            raise ValueError("Joint-target corrections cannot be combined with tendon commands")
        if self.feedback is not None and phases is not None:
            g, q, v, stride = self.feedback
            phase = np.ascontiguousarray(phases, np.int32)
            gain = np.ascontiguousarray(multipliers, float)
            if (
                phase.shape != (n, h * k)
                or gain.shape != (n,)
                or phase.min() < 0
                or phase.max() >= len(q) * stride
            ):
                raise ValueError("Invalid reference feedback indices")
            extra = [g.ctypes.data, q.ctypes.data, v.ctypes.data, phase.ctypes.data, gain.ctypes.data, stride]
        self.call(
            self.m._address,
            pointers.ctypes.data,
            n,
            min(n, self.workers),
            u.ctypes.data,
            h,
            self.ids.ctypes.data,
            self.groups.ctypes.data,
            s.ctypes.data,
            bits.ctypes.data,
            delta.ctypes.data,
            *extra,
            self.winch_pointer(indices) if getattr(self,"winches",None) is not None else None,
        )
        return s, bits, delta

    def get(self, i=0):
        y = np.empty(mj.mj_stateSize(self.m, STATE))
        mj.mj_getState(self.m, self.data[i], y, STATE)
        return y

    def set(self, i, state):
        mj.mj_setState(self.m, self.data[i], state, STATE)
        mj.mj_kinematics(self.m, self.data[i])

    def initial_state(self):
        return np.load(SOURCE / "initial_solver_state.npy", allow_pickle=False)

    def reference(self, pack_path=PACK, source=SOURCE):
        pack = np.load(pack_path)
        u = pack["ctrl"].reshape(-1, STEPS, self.m.nu)
        # The actual reset includes the Newton-authored floating-point mocap orientation and solver warm start.
        start = self.initial_state()
        self.set(0, start)
        states = [start.copy()]
        ref = np.load(source / "executed.npz")["state"]
        for i, frame in enumerate(u):
            d = self.data[0]
            for cmd in frame:
                d.ctrl[:] = cmd
                mj.mj_step(self.m, d)
            if not np.array_equal(d.qpos, ref[i, 1 : 1 + self.m.nq]):
                raise ValueError(f"Training and public Newton trajectory diverge at frame {i + 1}")
            states.append(self.get())
        return u, np.asarray(states)


def audit_row(s, bits, dx, i, last):
    return dict(
        frame=i,
        center_palm_mm=s[:3],
        axis_palm=s[3:6],
        loads=s[6:13],
        negative_N=s[13:20],
        positive_N=s[20:27],
        peak_window_N=s[27:34],
        max_overlap_mm=s[34],
        min_height_mm=s[35],
        loop_measurement=dict(
            indexward_lane=s[38],
            palmar_depth_mm=s[39],
            mcp_width_mm=s[40],
            loaded_bits=bits[:, 0],
            contact_bits=bits[:, 1],
            first_solver_step=(i - 1) * STEPS + 1,
            last_solver_step=i * STEPS,
            time_s=s[55],
            max_position_integrator_error_mm=s[36],
            max_rotation_integrator_error_rad=s[37],
            max_boundary_position_jump_mm=1000 * np.linalg.norm(last[:3] - s[41:44]),
            max_boundary_rotation_jump_rad=orientation_error(last[3:], s[44:48]),
            indexward_step_delta_mm=dx,
        ),
    )
