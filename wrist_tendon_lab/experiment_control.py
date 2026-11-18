"""Named scalar-joint and winch commands for the two-hand experiment bench."""

import numpy as np


class JointCommands:
    """Position targets index joint coordinates. Forces index DOFs."""

    def __init__(self, model, control, passive=()):
        self.control = control
        self.targets = control.joint_target_q.numpy().copy()
        self.passive = set(passive)
        self.joints = {}
        qs, ds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        ts = model.joint_target_q_start.numpy()
        for i, label in enumerate(model.joint_label):
            if qs[i+1]-qs[i] == ds[i+1]-ds[i] == 1:
                name = label.rsplit('/', 1)[-1]
                if name in self.joints:
                    raise ValueError(f'Duplicate joint name {name}')
                self.joints[name] = dict(joint=i, q=int(qs[i]), target=int(ts[i]), dof=int(ds[i]))
        if not self.passive <= self.joints.keys():
            raise ValueError('The passive drive group requires scalar joints')

    def set_positions_rad(self, positions):
        targets = self.targets.copy()
        for name, value in positions.items():
            if name in self.passive or not np.isfinite(value):
                raise ValueError(f'Invalid position command for {name}')
            targets[self.joints[name]['target']] = value
        self.targets[:] = targets
        self.control.joint_target_q.assign(targets)

    def passive_dofs(self, names):
        if not set(names) <= self.passive:
            raise ValueError('A tendon torque channel overlaps the position drive group')
        return [self.joints[name]['dof'] for name in names]

    def coordinate_indices(self, names):
        return [self.joints[name]['q'] for name in names]

    @staticmethod
    def set_winch_mm(command, displacement_mm, stroke_mm):
        if not np.isfinite(displacement_mm) or not 0 <= displacement_mm <= stroke_mm:
            raise ValueError('Winch position lies outside the bench stroke')
        command.assign([displacement_mm / stroke_mm])
