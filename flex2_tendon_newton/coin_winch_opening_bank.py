"""Select a measured first-flip tendon program using the observed initial coin position."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coin_winch_choice_ppo import Selector
from coin_winch_cycle import sensors


def pack(folders, output):
    outcomes = {}
    paths = set()
    for folder in folders:
        for row in json.loads((folder / 'training.json').read_text()):
            if row['start_events'] != 2:
                continue
            for name, events in zip(row.get('source_by_world', []), row.get('events_by_world', []), strict=True):
                p = Path(name).resolve()
                outcomes[p] = max(outcomes.get(p, 2), events)
        paths.update((folder / 'training_boundaries').glob('events_02_*.npz'))
    sources, offsets, strokes, quality = [], [], [], []
    schema = None
    for path in sorted(paths):
        with np.load(path) as s:
            if ('opening_motor_m' not in s or int(s.get('starting_grip_reference_lap',0))
                    or float(s.get('contact_yield_N',0.))):
                continue
            tape = s['opening_motor_m']
            metadata = (s['model_hash'].item(), tuple(s['cable_labels'].tolist()))
            if schema is None:
                schema = metadata
            if (metadata != schema or s['backend'].item() != 'mujoco-warp' or int(s['substeps']) != 32
                    or not np.isclose(s['gravity_m_s2'], 9.81) or not s['progress_valid'][0]
                    or int(s['progress_count'][0]) != 2 or tape.shape != (int(s['frame']),38)
                    or not np.isfinite(tape).all()):
                raise ValueError(f'Incompatible training capture: {path}')
            sources.append(str(path))
            offsets.append(s['reset_offset_mm'])
            strokes.append(tape)
            quality.append(outcomes.get(path.resolve(), 2))
    if not strokes or max(quality) < 3:
        raise ValueError('Use physical first-flip captures and at least one measured second handoff')
    length = np.array([len(tape) for tape in strokes])
    max_length = length.max()
    dense = np.stack([np.pad(tape, ((0, max_length - len(tape)), (0, 0)), mode='edge')
                      for tape in strokes])
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, sources=sources, offset_mm=offsets, strokes=dense, length=length,
                            downstream=quality, model_hash=schema[0], cable_labels=schema[1])


class OpeningBank(Selector):
    options = 4
    extra_observations = 12

    def __init__(self, torch, net, training, t, path):
        super().__init__(torch,net,training,gamma=.998,gae_lambda=.997)
        with np.load(path) as bank:
            if (bank['model_hash'].item() != hashlib.sha256(t.env.source.read_bytes()).hexdigest()
                    or bank['cable_labels'].tolist() != t.env.drive.labels or t.env.substeps != 32
                    or t.backend != 'mujoco-warp'):
                raise ValueError('Opening bank differs from the running tendon model')
            self.offsets, self.strokes = bank['offset_mm'], bank['strokes']
            self.length, self.quality = bank['length'], bank['downstream']

    def reset(self, t):
        self.records.clear()
        self.used = np.full(t.env.n, -1, int)
        self.log = []

    @staticmethod
    def candidates(offsets, demonstrated, quality):
        difference = (offsets[:, None, :] - demonstrated) / [.4, .4, .1]
        distance = np.linalg.norm(difference, axis=2)
        # Offer a nearby successful first flip, a nearby flip followed by a
        # second handoff, and the most advanced physically observed continuation.
        choices = np.stack([np.where(quality >= k, distance, np.inf).argmin(1)
                            for k in (2, 3, quality.max())], axis=1)
        reach = np.take_along_axis(distance, choices, axis=1)
        signed_offsets = difference[np.arange(len(offsets))[:, None], choices].reshape(-1, 9)
        return choices, np.column_stack((signed_offsets, reach))

    def adapt(self, t, p):
        if t.frame != 0:
            return
        e = t.env
        center = e.q[:, e.coin, :3]
        nominal = e.nominal_coords[:, e.coin_coord:e.coin_coord + 3]
        offsets = 1000 * Rotation.from_quat(e.nominal_palm).inv().apply(center - nominal)
        choices, context = self.candidates(offsets, self.offsets, self.quality)
        features = np.column_stack((sensors(t, p, True), context))
        x = self.torch.from_numpy(features.clip(-10, 10).astype(np.float32))
        with self.torch.no_grad():
            dist, value = self.net(x)
            action = dist.sample() if self.training else dist.mode
            logp = dist.log_prob(action)
        for world, option in enumerate(action.numpy()):
            if option:
                self.used[world] = choices[world, option - 1]
            self.log.append(dict(action=int(option), tape=int(self.used[world]),
                                 coin_offset_mm=offsets[world].tolist()))
            if self.training:
                self.records[world] = [[x[world], int(option), logp[world].item(), value[world].item(),
                                        0., 0, self.torch.empty(0)]]

    def active(self, p, live):
        return live & (self.used >= 0) & (p.count <= 1)

    def apply(self, t, p, commands, live):
        rows = np.flatnonzero(self.active(p, live))
        if len(rows):
            idx = self.used[rows]
            commands[rows] = self.strokes[idx, np.minimum(t.frame, self.length[idx] - 1)]
        return commands


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    pack(args.runs,args.output)
