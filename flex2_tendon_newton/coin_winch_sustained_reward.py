"""Reward native contact events and consecutive laps on one continuously simulated coin."""
import numpy as np


class SustainedLoopReward:
    gamma = .9985
    gae_lambda = .995
    training_frames = 6000
    training_laps = 12
    event_rewards = np.array([2., 14., 18., 6., 5., 8., 10., 16.])
    leg_names = ('opposed_contact', 'qualified_dwell', 'handoff', 'full_lap', 'next_lap_first_beat')

    def __init__(self, worlds, full_origin, reflip_bonus=0.):
        self.full_origin = full_origin
        self.reflip_bonus = reflip_bonus
        if reflip_bonus:
            self.leg_names = (*self.leg_names, 'repeated_outward_pass')
        self.last_stage_count = np.full(worlds, -1)
        self.best_contact = np.zeros(worlds)
        self.best_hold = np.zeros(worlds)
        self.totals = np.zeros((worlds, len(self.leg_names)))
        self.laps = np.zeros(worlds, int)

    @classmethod
    def protocol(cls):
        return dict(gamma=cls.gamma, gae_lambda=cls.gae_lambda, training_frames=cls.training_frames,
                    training_laps=cls.training_laps, handoff_rewards=cls.event_rewards.tolist(),
                    first_lap=80., repeated_lap=100., next_lap_first_beat=20.,
                    maximum_opposed_contact_credit_per_dorsal_beat=3., maximum_dwell_credit_per_handoff=7.,
                    opening_reference_cost=False, original_starts_every_update=True,
                    auxiliary_batches='alternate original-only with native receiver and/or palm practice')

    def step(self, count, stage, event, valid, hold, dorsal, opposed_fraction):
        changed = count != self.last_stage_count
        self.last_stage_count[:] = count
        self.best_contact[changed] = 0.
        self.best_hold[changed] = 0.
        outward = (stage == 1) | (stage == 2)
        fraction = np.where(valid & outward & dorsal, np.clip(opposed_fraction, 0., 1.), 0.)
        contact = np.maximum(np.sqrt(fraction) - self.best_contact, 0.)
        self.best_contact += contact
        accepted = event & valid
        catch = outward | (stage == 7)
        dwell = np.where(valid & catch, np.where(accepted, 7, np.clip(hold, 0, 7)), 0.)
        gained_hold = np.maximum(dwell - self.best_hold, 0.)
        self.best_hold += gained_hold
        closed = accepted & (stage == 7) & self.full_origin
        restarted = accepted & (stage == 1) & (self.laps >= 1) & self.full_origin
        terms = np.column_stack((3.*contact, gained_hold, self.event_rewards[stage]*accepted,
                                 np.where(self.laps == 0, 80., 100.)*closed, 20.*restarted))
        if self.reflip_bonus:
            reflipped = accepted & (stage == 2) & (self.laps >= 1) & self.full_origin
            terms = np.column_stack((terms, self.reflip_bonus*reflipped))
        self.laps += closed
        self.totals += terms
        return terms.sum(axis=1)
