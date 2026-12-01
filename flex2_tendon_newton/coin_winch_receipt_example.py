"""Replay measured PPO choices from the original coin placement in one physical world."""
import json
from pathlib import Path

import numpy as np

from coin_winch_connected_replay import measured_opening


class ReceiptExample:
    def __init__(self, folder, task, two_flip_recording=None):
        rows = json.loads((folder / 'training.json').read_text())
        candidates = []
        for row in rows:
            if row['start_events'] != 2:
                continue
            for world, events in enumerate(row.get('events_by_world', [])):
                if events >= 4:
                    candidates.append((events, row['batch'], world, row))
        if not candidates:
            raise ValueError('No training rollout connected a middle/ring grip to thumb pickup')
        events, batch, world, row = max(candidates, key=lambda c: (c[0], -c[1], -c[2]))
        source = Path(row['source_by_world'][world])
        self.tape, self.origin = measured_opening(source, task)
        self.stop_count = 2
        self.launch = row['launch_choices'][world][0]
        self.choices = {}
        for frame, stage, option in row['thumb_choices'][world]:
            self.choices.setdefault(stage, []).append((frame, option))
        if not {2, 3}.issubset(self.choices) or self.launch['frame'] != len(self.tape):
            raise ValueError('Incomplete first-flip or thumb-choice history')
        self.provenance = dict(source=str(source), batch=batch, world=world, qualified_events=events,
                               launch=self.launch, thumb_choices=row['thumb_choices'][world])
        if two_flip_recording:
            _, self.origin = measured_opening(two_flip_recording, task)
            audit = json.loads((two_flip_recording / 'audit.json').read_text())
            if [e['event'] for e in audit['events'][:3]] != ['initial_FF_MF', 'out_MF_RF', 'out_RF_LF']:
                raise ValueError('The alternate roll-in must contain both certified dorsal handoffs')
            end = int(audit['events'][2]['frame'])
            with np.load(two_flip_recording / 'rollout.npz') as saved:
                self.tape = saved['motor_m'][:end].copy()
            if self.tape.shape != (end, 38):
                raise ValueError('The two-flip recording is missing physical spool commands')
            self.stop_count = 3
            self.provenance.update(two_flip_recording=str(two_flip_recording), last_demonstrated_frame=end)

    def launch_options(self, options, ids, progress, ranking):
        for j, world in enumerate(ids):
            if progress.count[world] == 2:
                path_rank = int(ranking[j, 0] != self.launch['path'])
                options[j] = 4 * (self.launch['delay_frames'] // 2) + 2 * path_rank + self.launch['option'] % 2

    def thumb_options(self, options, ids, task, progress, entry):
        for j, world in enumerate(ids):
            choices = self.choices.get(int(progress.count[world]))
            if choices:
                age = task.frame - entry[world]
                start = choices[0][0]
                options[j] = next(opt for frame, opt in reversed(choices) if frame - start <= age)

    def opening(self, commands, task, progress, live):
        rows = live & (progress.count < self.stop_count)
        commands[rows] = self.tape[min(task.frame, len(self.tape) - 1)]
        return commands
