"""Identify local tendon stroke feedback by perturbing the full Bowden/contact simulation."""

import argparse
import hashlib
from pathlib import Path

import mujoco as mj
import numpy as np

# One unit of model error for each position and velocity coordinate.
SCALES = np.r_[[0.1] * 23, [0.004] * 3, [0.2] * 3, [2.5] * 23, [0.15] * 3, [5.0] * 3]
ACTION_SCALE = 0.15


def difference(model, q0, v0, data):
    dq = np.empty(model.nv)
    mj.mj_differentiatePos(model, dq, 1.0, q0, data.qpos)
    return np.r_[dq, data.qvel - v0] / SCALES


def identify(guide, out, frames):
    from coin_first_handoff_ppo import load_torch
    from coin_winch_cycle import task_for
    from coin_winch_task import ROOT

    torch = load_torch(ROOT.parents[1] / "newton_f/.venv/lib/python3.12/site-packages")
    with np.load(guide) as z:
        logits = z["logits"].astype(np.float32)
        actions = (
            z["actions"].astype(np.float32) if "posture" in z else torch.from_numpy(logits).tanh().numpy()
        )
        posture = z["posture"].copy() if "posture" in z else None
        seed = int(z.get("reset_seed", 0))
        jitter = float(z.get("start_jitter_mm", 0))
        offset = int(z.get("sample_offset", 0))
    nominal = task_for(1)
    nominal.reset(seed, jitter, sample_offset=offset)
    m = nominal.env.m
    nv, nx, nu = m.nv, 2 * m.nv, logits.shape[1]
    if nx != len(SCALES) or nu != 19:
        raise ValueError("Unexpected actuator or configuration layout")
    ncol = nx + nu
    sign = np.r_[np.ones(ncol), -np.ones(ncol)]
    t = task_for(len(sign))
    t.reset(0)
    n = min(len(logits), frames)
    q, v = np.empty((n, m.nq)), np.empty((n, nv))
    A, B = np.empty((n, nx, nx)), np.empty((n, nx, nu))
    epsilon = 0.018
    for k in range(n):
        d0 = nominal.env.p.data[0]
        q[k], v[k] = d0.qpos, d0.qvel
        t.policy_frame = None
        t.restore_rollin(k, nominal.capture_rollin())
        perturb = np.zeros((len(sign), nu), dtype=np.float32)
        for i, d in enumerate(t.env.p.data):
            col = i % ncol
            dx = epsilon * sign[i]
            if col < nv:
                basis = np.zeros(nv)
                basis[col] = dx * SCALES[col]
                mj.mj_integratePos(t.env.m, d.qpos, basis, 1.0)
            elif col < nx:
                d.qvel[col - nv] += dx * SCALES[col]
            else:
                perturb[i, col - nx] = dx * ACTION_SCALE
        t.live_q, t.velocity = t.angles()
        if posture is not None:
            nominal.policy_frame = np.array([posture[k]])
            t.policy_frame = np.full(len(sign), posture[k])
        nominal.step(actions[k : k + 1])
        ordinary = torch.from_numpy(logits[k]).tanh().numpy()
        delta_action = torch.from_numpy(logits[k] + perturb).tanh().numpy() - ordinary
        t.step(np.clip(actions[k] + delta_action, -1, 1))
        delta = np.stack([difference(m, d0.qpos, d0.qvel, d) for d in t.env.p.data])
        J = ((delta[:ncol] - delta[ncol:]) / (2 * epsilon)).T
        A[k], B[k] = J[:, :nx], J[:, nx:]
        if (k + 1) % 200 == 0:
            print(f"Identified {k + 1}/{n} physical transitions", flush=True)
    Q = np.diag(np.r_[[0.35] * 23, [8.0] * 3, [1.5] * 3, [0.025] * 23, [0.7] * 3, [0.06] * 3])
    R = np.eye(nu) * 0.55
    P = Q.copy()
    gains = np.empty((n, nu, nx), np.float32)
    for i in reversed(range(n)):
        a, b = np.clip(A[i], -6, 6), np.clip(B[i], -6, 6)
        w, V = np.linalg.eigh(P)
        P = (V * np.clip(w, 0.003, 120.0)) @ V.T
        g = np.linalg.solve(R + b.T @ P @ b, b.T @ P @ a)
        gains[i] = -ACTION_SCALE * g
        closed = a - b @ g
        P = Q + 0.97 * (closed.T @ P @ closed + g.T @ R @ g)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        gain=gains,
        q=q,
        v=v,
        logits=logits[:n],
        guide_sha256=hashlib.sha256(guide.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guide", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frames", type=int, default=100000)
    args = p.parse_args()
    identify(args.guide, args.output, args.frames)
