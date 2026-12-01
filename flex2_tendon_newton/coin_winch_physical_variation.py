"""Episode-constant physical variations for the native Flex2 XPBD coin environment."""
import numpy as np


def scale_factors(n, span, seed):
    if not np.isfinite(span) or not 0. <= span < 1.:
        raise ValueError('Fractional material and bearing variation must be in [0, 1)')
    # Keep world zero as a nominal control; each other world has independent physical parameters.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 513258]))
    factors = rng.uniform(1. - span, 1. + span, (n, 2))
    factors[0] = 1.
    return factors


class CoinPhysicalVariation:
    def __init__(self, env):
        if not env.rotor_drag or env.physics_info['solver'] != 'SolverXPBD':
            raise ValueError('Physical variation uses the native constrained rotors and XPBD contacts')
        self.env = env
        self.nominal_mu = env.model.shape_material_mu.numpy().copy()
        ids = env.model.shape_body.numpy()
        self.coins = np.array([np.flatnonzero(ids == w*env.nb + env.coin).item() for w in range(env.n)])
        self.base_damping = np.asarray(env.bearings.source) * env.bearings.scale[:, None]
        self.base_gain = env.bearings.gain.numpy().copy()

    def set_episode(self, span, seed, *, nominal_worlds=()):
        e = self.env
        factors = scale_factors(e.n, span, seed)
        nominal_worlds = np.asarray(nominal_worlds, dtype=int)
        factors[nominal_worlds] = 1.
        mu = self.nominal_mu.copy()
        mu[self.coins] *= factors[:, 0].astype(mu.dtype)
        e.model.shape_material_mu.assign(mu)
        damping = self.base_damping * factors[:, 1, None]
        gain = (damping / (1. + e.dt*damping / np.asarray(e.rotor_inertias))).astype(np.float32)
        # Keep the original simulation buffers numerically identical at the nominal setting.
        gain[factors[:, 1] == 1.] = self.base_gain[factors[:, 1] == 1.]
        e.bearings.gain.assign(gain)
        report = dict(seed=int(seed), fractional_half_range=float(span), world_zero_nominal=True,
                    coin_sliding_mu=mu[self.coins].tolist(), bearing_damping_scale=factors[:, 1].tolist())
        if nominal_worlds.size:
            report['additional_nominal_worlds'] = nominal_worlds.tolist()
        return report
