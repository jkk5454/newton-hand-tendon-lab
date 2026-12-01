"""Newton-exported reduced-coordinate contact model stepped with the actual Warp Bowden kernel on CPU."""

import ctypes as C
import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import warp as wp

from common import FINGERS, PASSIVE
from coin_palmar_physics import Physics, audit_row, STEPS
from coin_winch_drive import effective_radii, pull_cables
from coin_winch_task import Task, ROOT
from transmission import Parameters


class Tick(C.Structure):
    _fields_ = [
        (k, C.c_void_p) for k in ("forward", "bounds", "args", "q", "qd", "stroke", "torque", "tension")
    ]


class CpuWorld:
    def __init__(self, dofs, geometry, radii, params):
        self.q = wp.zeros(23)
        self.qd = wp.zeros(23)
        self.tau = wp.zeros(23)
        self.strokes = wp.zeros((1, 38))
        self.history = wp.zeros((1, 38, 3))
        self.tension = wp.zeros((1, 38))
        self.passive = wp.zeros((1, 8))
        self.moment = wp.zeros((1, 38, 2))
        self.launch = wp.launch(
            pull_cables,
            dim=(1, 19),
            inputs=[
                self.q,
                self.qd,
                dofs,
                dofs,
                params,
                geometry,
                radii,
                self.strokes,
                self.history,
                self.tension,
                self.passive,
                self.moment,
                self.tau,
            ],
            record_cmd=True,
            device="cpu",
        )
        # Warp CPU invoke() packs launch bounds and a by-value argument struct with exactly these ctypes.
        par = self.launch.params
        fields = [(arg.label, type(param)) for arg, param in zip(pull_cables.adj.args, par[1:], strict=True)]
        self.args = type("WarpArgs", (C.Structure,), {"_fields_": fields})(*par[1:])
        self.tick = Tick(
            C.cast(self.launch.hooks.forward, C.c_void_p),
            C.addressof(par[0]),
            C.addressof(self.args),
            self.q.ptr,
            self.qd.ptr,
            self.strokes.ptr,
            self.tau.ptr,
            self.tension.ptr,
        )


class CPUEnv:
    def __init__(self, args):
        self.p = p = Physics(args.worlds, min(8, args.worlds))
        self.n = args.worlds
        self.m = m = p.m
        if args.substeps != STEPS:
            raise ValueError("CPU contact audit uses 32 physical steps per frame")
        self.substeps = STEPS
        self.nb = m.nbody
        m.actuator_gainprm[:] = 0.0
        m.actuator_biasprm[:] = 0.0
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
        self.palm, self.coin = map(int, p.ids[:2])
        self.names = [m.joint(i).name.rsplit("_", 1)[-1] for i in range(23)]
        if list(m.jnt_dofadr[:23]) != list(range(23)) or list(m.jnt_qposadr[:23]) != list(range(23)):
            raise ValueError("Unexpected Flex2 joint coordinate layout")
        self.pairs = [(d + "2", d + "1") for d in FINGERS] + [
            (a, None) for a in self.names if a not in PASSIVE
        ]
        self.radii = effective_radii(self.pairs, getattr(args, "wrist_purchase", 1))
        self.geometry = np.array(
            [
                [np.linalg.norm(m.body_pos[m.jnt_bodyid[self.names.index(f + j)]]) * 0.5 for j in ("2", "1")]
                + [0.020 if f == "LF" else 0.015]
                for f in FINGERS
            ],
            np.float32,
        )
        self.params = Parameters(**json.loads((ROOT / "bowden_params.json").read_text())["actual"])
        self.dof_map = np.array(
            [[[self.names.index(k) if k else -1 for k in pair] for pair in self.pairs]], np.int32
        )
        self.labels = [m.body(i).name for i in range(m.nbody)]
        self.cable_labels = [f"{a}_{b or 'single'}_{s}" for a, b in self.pairs for s in ("flex", "extend")]
        self.drive = SimpleNamespace(
            params=self.params,
            geometry=self.geometry,
            radii=self.radii,
            pairs=self.pairs,
            labels=self.cable_labels,
            dof_map=self.dof_map,
        )
        # The host integrator dereferences these Warp arrays through ctypes.
        with wp.ScopedDevice("cpu"):
            self.constants = [
                wp.array(self.dof_map, dtype=int),
                wp.array(self.geometry),
                wp.array(self.radii),
                wp.array(self.params.array()),
            ]
            self.drive.config = self.constants[3]
            self.worlds = [CpuWorld(*self.constants) for _ in p.data]
        p.winches = (Tick * self.n)(*[w.tick for w in self.worlds])
        p.winch_pointer = self.winch_pointer
        self.winch_samples = self if args.trace_substeps else None
        self.load = np.zeros((self.n, 7))
        self.negative = self.load.copy()
        self.positive = self.load.copy()
        self.servo_force_peak = 0.0
        self.coin_input_peak = 0.0
        self.max_t = 0.0
        self.max_tau = 0.0

    def winch_pointer(self, indices):
        if indices is None:
            return C.addressof(self.p.winches)
        # The cast retains this packed array for the lifetime of the synchronous native call.
        packed = (Tick * len(indices))(*(self.p.winches[i] for i in indices))
        return C.cast(packed, C.c_void_p)

    def set_gravity_m_s2(self, g):
        self.m.opt.gravity[:] = [0.0, 0.0, -g]

    def refresh(self):
        self.q = np.stack([np.column_stack((d.xpos, np.roll(d.xquat, -1, axis=1))) for d in self.p.data])

    def advance(self, cmd, *, indices=None):
        if indices is not None:
            indices = np.asarray(indices)
            if (indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= self.n or np.unique(indices).size != indices.size):
                raise ValueError("Forecast worlds must be distinct valid integer indices")
        active_cmd = cmd if indices is None else cmd[indices]
        u = np.repeat(active_cmd[:, None, None, :], STEPS, axis=2).astype(np.float32)
        s, bits, dx = self.p.step(u, indices)
        if indices is None:
            self.s, self.bits, self.dx = s, bits, dx
            self.refresh()
        else:
            if not hasattr(self, 's'):
                self.s = np.zeros((self.n,*s.shape[1:]), s.dtype)
                self.bits = np.zeros((self.n,*bits.shape[1:]), bits.dtype)
                self.dx = np.zeros((self.n,*dx.shape[1:]), dx.dtype)
            self.s[indices], self.bits[indices], self.dx[indices] = s, bits, dx
            for i in indices:
                d = self.p.data[i]
                self.q[i] = np.column_stack((d.xpos,np.roll(d.xquat,-1,axis=1)))
        self.load = self.s[:, 0, 6:13]
        self.negative = self.s[:, 0, 13:20]
        self.positive = self.s[:, 0, 20:27]
        self.servo_force_peak = max(self.servo_force_peak, self.s[:, :, 59].max())
        self.coin_input_peak = max(self.coin_input_peak, self.s[:, :, 60].max())
        self.max_t = max(self.max_t, self.s[:, :, 57].max())
        self.max_tau = max(self.max_tau, self.s[:, :, 58].max())
        if self.servo_force_peak != 0.0 or self.coin_input_peak != 0.0:
            raise RuntimeError("Direct assistance detected")

    def rows(self, frame, ids, last, last_local, *, indices=None):
        rows = []
        for i in (range(self.n) if indices is None else indices):
            prev = np.r_[last[i, :3], np.roll(last[i, 3:], 1)]
            r = audit_row(self.s[i, 0], self.bits[i, 0], self.dx[i, 0], frame, prev)
            rows.append(
                {
                    k: (
                        {z: (x.tolist() if isinstance(x, np.ndarray) else x) for z, x in v.items()}
                        if isinstance(v, dict)
                        else v.tolist()
                        if isinstance(v, np.ndarray)
                        else v
                    )
                    for k, v in r.items()
                }
            )
        return rows


class CPUTask(Task):
    def __init__(self, args):
        self.env = e = CPUEnv(args)
        self.names = e.names
        bodies = self.load_reference(args.reference)
        self.pairs = e.dof_map[0]
        self.radius = e.radii
        self.base = self.ref[0].copy()
        self.ids = {n: i for n in bodies for i in range(e.nb) if e.m.body(i).name.endswith("_" + n)}
        self.kp = np.array([1.8 if n.startswith("WR") else 0.16 for n in self.names])
        self.kd = np.array([0.045 if n.startswith("WR") else 0.006 for n in self.names])

    def capture_rollin(self, world=0):
        """Cache the full MuJoCo integration state and the extra Bowden/observation state."""
        e = self.env
        return (
            e.p.get(world),
            e.worlds[world].history.numpy().copy(),
            self.prev[world].copy(),
            *(getattr(e, name)[world].copy() for name in ("load", "positive", "negative")),
            {name: getattr(e, name)[world].copy() for name in ("s", "bits", "dx") if hasattr(e, name)},
        )

    def restore_rollin(self, frame, snapshot):
        e = self.env
        state, cable, cmd, load, positive, negative, *extra = snapshot
        for i, world in enumerate(e.worlds):
            e.p.set(i, state)
            if getattr(self, "rebuild_contact_geometry", True):
                # The integration snapshot omits derived contacts and Jacobian data.
                # A candidate can query either before its first new integration step.
                mj.mj_fwdPosition(e.m, e.p.data[i])
            world.history.assign(cable)
        self.prev[:] = cmd
        for name, values in zip(("load", "positive", "negative"), (load, positive, negative), strict=True):
            setattr(e, name, np.repeat(values[None], e.n, axis=0))
        trace = extra[0] if extra else {}
        for name in ("s", "bits", "dx"):
            if name in trace:
                setattr(e, name, np.repeat(trace[name][None], e.n, axis=0))
            elif hasattr(e, name):
                delattr(e, name)
        self.frame = frame
        e.refresh()
        return self.observation()

    def reset(self, seed, noise_mm=0.0, *, sample_offset=0, center_mm=None):
        e = self.env
        p = e.p
        rng = np.random.default_rng(seed)
        if sample_offset:
            rng.random((sample_offset, 3))
        centers = None if center_mm is None else np.broadcast_to(center_mm, (e.n, 3))
        st = p.initial_state()
        for i, d in enumerate(p.data):
            p.set(i, st)
            radius = np.broadcast_to(noise_mm, (e.n,))[i]
            off = rng.uniform(-radius, radius, 3)
            off[2] *= 0.25
            if centers is not None:
                off += centers[i]
            d.qpos[p.ids[3] : p.ids[3] + 3] += d.xmat[e.palm].reshape(3, 3) @ (off * 0.001)
            d.ctrl[:] = 0.0
            d.qfrc_applied[:] = 0.0
            d.xfrc_applied[:] = 0.0
            d.time = 0.0
            mj.mj_kinematics(e.m, d)
            e.worlds[i].history.zero_()
        e.refresh()
        self.initial_poses = e.q.copy()
        for name in ("s", "bits", "dx"):
            if hasattr(e, name):
                delattr(e, name)
        e.load.fill(0.0)
        e.negative.fill(0.0)
        e.positive.fill(0.0)
        self.prev = np.zeros((e.n, 38), np.float32)
        self.frame = 0
        self.policy_frame = None
        return self.observation()

    def angles(self):
        return np.stack([d.qpos[:23] for d in self.env.p.data]), np.stack(
            [d.qvel[:23] for d in self.env.p.data]
        )

    def forces(self):
        return np.vstack([w.tension.numpy()[0] for w in self.env.worlds]), np.stack(
            [w.tau.numpy() for w in self.env.worlds]
        )

    def recorded_drive(self, world=0):
        w = self.env.worlds[world]
        return w.passive.numpy()[0].copy(), w.moment.numpy()[0].copy()

    def gains(self):
        return float(abs(self.env.m.actuator_gainprm).max()), float(abs(self.env.m.actuator_biasprm).max())
