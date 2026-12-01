"""On-policy second-beat practice after freshly reacquiring a moving middle/ring pinch."""
import hashlib
import json
from pathlib import Path

import numpy as np

from coin_roll_loop_verify import CATCH, HOLD, RELEASED, continuous_solver_sample


def middle_ring_frame(row, parity, floor_mm, frame, substeps):
    measurement = row['loop_measurement']
    valid = (continuous_solver_sample(measurement,frame,substeps) and row['min_height_mm']>=floor_mm
             and max(row['peak_window_N'][g] for g in (3,4,5,6))<RELEASED and row['max_overlap_mm']<.25)
    left,right=(row['positive_N'],row['negative_N']) if parity==1 else (row['negative_N'],row['positive_N'])
    force=min(left[1],right[2])
    clean=max(row['loads'][g] for g in (0,3,4,5,6))<RELEASED
    axis=row['axis_palm']
    qualified=valid and clean and force>=CATCH and abs(axis[2])<=.31 and axis[1]*parity>.55 and measurement['palmar_depth_mm']<=0.
    ticks=int(measurement['released_opposed_face_counts'][0][int(parity==1)])
    return bool(valid),bool(qualified),force,ticks


class NativeMiddleRingSeat:
    def __init__(self,t,manifest_file):
        f=Path(manifest_file).resolve()
        bank=json.loads(f.read_text())
        self.protocol=dict(file=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                           entry_frames=HOLD,phase='out_RF_LF',previous_hold_frames=0)
        if bank['model_sha256']!=hashlib.sha256(t.env.source.read_bytes()).hexdigest():
            raise ValueError('Middle-ring seats belong to another hand model')
        def physical(config):
            return {k:v for k,v in config.items() if k!='collision_worlds'}
        if physical(t.env.physics_info)!=physical(bank['physics']):
            raise ValueError('Reacquire the native middle-ring seats with the same solver and contact parameters')
        self.sources=[]
        self.ids=[]
        self.checks=[]
        for item in bank['cases']:
            f=Path(item['file'])
            if item['sha256']!=hashlib.sha256(f.read_bytes()).hexdigest():
                raise ValueError(f'Changed source state {f}')
            with np.load(f,allow_pickle=False) as z:
                if (z['joint_names'].tolist()!=t.names or z['cable_labels'].tolist()!=t.env.drive.labels
                        or z['progress_count'].item()!=2 or z['backend'].item()!='mujoco-warp'):
                    raise ValueError('Incompatible source joints, cables or handoff')
                state={k:z[k] for k in ('joint_q','joint_qd','strokes','history','progress_parity','progress_floor')}
            if len(item['verified_frames'])!=HOLD or not all(v['qualified'] and v['correct_face_ticks']>0 for v in item['verified_frames']):
                raise ValueError('Each source must have seven freshly loaded native control intervals')
            self.sources.append(state)
            self.ids.append(item['id'])
            self.checks.append(item['verified_frames'])
        if not self.sources:raise ValueError('The middle-ring seat bank contains no measured physical holds')

    def opening(self,e,laps):
        coords=e.nominal_coords.copy()
        velocities=np.zeros((e.n,e.model.joint_dof_count//e.n),np.float32)
        states=[self.sources[i] for i in self.selection]
        q=np.stack([z['joint_q'] for z in states])
        v=np.stack([z['joint_qd'] for z in states])
        coords[:,e.qi]=q[:,:23]
        coords[:,e.coin_coord:e.coin_coord+7]=q[:,-7:]
        velocities[:,e.vi]=v[:,:23]
        velocities[:,e.coin_dof:e.coin_dof+6]=v[:,-6:]
        return coords,e.nominal_palm.copy(),np.stack([z['strokes'] for z in states]),np.stack([z['history'] for z in states]),velocities

    def reset(self,t,seed):
        # Material-randomized replicas retain the moving coin, wrist velocities and Bowden memory.
        rng=np.random.default_rng(seed)
        self.selection=rng.permutation(np.arange(t.env.n)%len(self.sources))
        t.opening_postures=self;t.opening_laps=np.ones(t.env.n,int)
        try:
            t.reset(seed)
        finally:
            del t.opening_postures,t.opening_laps
        t.env.ramp_duration.fill_(t.env.substeps)

    def acquire(self,t,progress,record_width=None):
        e=t.env; live=np.ones(e.n,bool);held=t.prev.copy()
        self.min_ticks=np.full(e.n,e.substeps,int)
        self.max_nominal_force_error=0.
        for w,i in enumerate(self.selection):
            progress.parity[w]=self.sources[i]['progress_parity'].item()
            progress.floor[w]=self.sources[i]['progress_floor'].item()
        self.prelude=[[] for _ in self.selection] if record_width is not None else None
        for k in range(1,HOLD+1):
            t.step_spools(held)
            if self.prelude is not None:
                t.record_actions(np.zeros((e.n,record_width)),np.ones(e.n,int))
                for w,row in enumerate(e.last_rows):self.prelude[w].append(row)
            for w,row in enumerate(e.last_rows):
                valid,qualified,force,ticks=middle_ring_frame(row,progress.parity[w],progress.floor[w],k,e.substeps)
                live[w]&=valid and qualified and ticks>0
                self.min_ticks[w]=min(self.min_ticks[w],ticks)
                if w==0:
                    ref=self.checks[self.selection[0]][k-1]
                    self.max_nominal_force_error=max(self.max_nominal_force_error,abs(force-ref['opposed_N']))
        if not live[0] or self.max_nominal_force_error>1.e-4:
            raise ValueError(f'Nominal seven-frame middle-ring hold failed replay (force error {self.max_nominal_force_error} N)')
        progress.valid[:]=live
        progress.count[:]=np.where(live,2,0)
        progress.origin[:]=e.s[:,0,:3];progress.face[:]=e.s[:,0,3:6];progress.last[:]=t.frame
        progress.cross[:]=False;progress.hold[:]=0
        return live
