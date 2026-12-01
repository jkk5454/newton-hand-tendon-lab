"""Retiming of the coordinated tendon stroke at the first dorsal release."""
from dataclasses import dataclass
import json

import numpy as np


@dataclass(frozen=True)
class Launch:
    before_release: int
    blend_frames: int = 2
    wait_frames: int = 0
    channels: str = 'all'
    relative: bool = False
    require_pivot: bool = False
    proximal_mode: str | None = None
    initial_grip_profile: int | None = None
    grip_hold_frames: int = 0
    wrist_depth_gain: float = 0.
    wrist_difference_limit_N: float = 0.
    wrist_limit_after_grip: bool = False


PROFILES = (None, Launch(5), Launch(3), Launch(1), Launch(0),
            Launch(3, channels='fingers'), Launch(3, channels='wrist'),
            Launch(3, wait_frames=3), Launch(1, relative=True), Launch(3, relative=True),
            Launch(0, channels='index', require_pivot=True),
            Launch(0, channels='index_ring', require_pivot=True),
            Launch(0, channels='index', wait_frames=3, require_pivot=True),
            Launch(0, channels='index_ring', wait_frames=3, require_pivot=True),
            Launch(0, proximal_mode='immediate'), Launch(0, proximal_mode='prepare'),
            Launch(0, proximal_mode='anchored'),
            Launch(0, initial_grip_profile=2), Launch(0, initial_grip_profile=3),
            Launch(0, initial_grip_profile=3, grip_hold_frames=6),
            Launch(0, wrist_depth_gain=1.), Launch(0, wrist_depth_gain=3.),
            Launch(0, wrist_difference_limit_N=6.), Launch(0, wrist_difference_limit_N=4.),
            Launch(0, wrist_difference_limit_N=4., wrist_limit_after_grip=True))


class LaunchPhase:
    def __init__(self, task, folder, profiles):
        self.profiles=np.broadcast_to(np.asarray(profiles,int),(task.env.n,))
        if np.any((self.profiles<0)|(self.profiles>=len(PROFILES))):
            raise ValueError('Unknown coordinated launch')
        audit=json.loads((folder/'audit.json').read_text())
        initial,catch=audit['events'][:2]
        if [initial['event'],catch['event']]!=['initial_FF_MF','out_MF_RF']:
            raise ValueError('The reference must have a physically measured first handoff')
        rows=json.loads((folder/'frames.json').read_text())
        force=np.array([r['loads'][0] for r in rows])
        self.release=next(i for i in range(initial['frame'],catch['pivot_crossing_frame'])
                          if force[i]<.03 and np.min(force[i-3:i])>=.03)
        self.end=catch['frame']-1
        with np.load(folder/'rollout.npz') as z:
            if z['cable_labels'].tolist()!=task.env.drive.labels:raise ValueError('Winch order differs')
            self.motors=z['motor_m'][:self.end+1].copy()
        self.wrist=np.array([s.startswith('WR') for s in task.env.drive.labels])
        self.fingers=np.array([s[:2] in ('FF','MF','RF') for s in task.env.drive.labels])
        self.donor_channels={key:np.array([s[:2] in digits for s in task.env.drive.labels])
                             for key,digits in [('index',('FF',)),('index_ring',('FF','RF'))]}
        self.last_event=np.full(task.env.n,-1)
        self.initial_stroke=np.zeros((task.env.n,self.motors.shape[1]),dtype=self.motors.dtype)
        self.entry_age=np.zeros(task.env.n)
        modes=[PROFILES[k].proximal_mode if k else None for k in self.profiles]
        if any(modes):
            from coin_winch_proximal_roll import ProximalRoll
            self.proximal=ProximalRoll(task,folder,self.release,self.end,modes)
        grip_profiles = np.array([(PROFILES[k].initial_grip_profile or 0) if k else 0 for k in self.profiles])
        if grip_profiles.any():
            from coin_winch_native_grip import OpeningGrip
            self.early_grip = OpeningGrip(task,grip_profiles)
            self.grip_worlds = grip_profiles != 0
            self.grip_hold = np.array([PROFILES[k].grip_hold_frames if k else 0 for k in self.profiles])
        depth_gain = np.array([PROFILES[k].wrist_depth_gain if k else 0. for k in self.profiles])
        if depth_gain.any():
            from coin_winch_dorsal_wrist import DorsalWrist
            self.depth_wrist = DorsalWrist(task,depth_gain)
        limits=np.array([PROFILES[k].wrist_difference_limit_N if k else 0. for k in self.profiles])
        if limits.any():
            from coin_winch_wrist_force_limit import WristForceLimit
            after=np.array([PROFILES[k].wrist_limit_after_grip if k else False for k in self.profiles])
            self.wrist_limit=WristForceLimit(task,limits,after)

    def reset(self,auxiliary):
        self.last_event.fill(-1)
        self.auxiliary=auxiliary
        self.grip_initialized = False
        if hasattr(self,'proximal'):self.proximal.reset()
        if hasattr(self,'depth_wrist'):self.depth_wrist.reset()

    def apply(self,t,progress,age,nominal,alive):
        if self.auxiliary:return nominal
        out=self.proximal.apply(t,progress,age,nominal,alive) if hasattr(self,'proximal') else nominal.copy()
        if hasattr(self,'early_grip'):
            if not self.grip_initialized:
                self.early_grip.reset(t)
                self.grip_initialized = True
            # Clamp before the dorsal height is lost. Use elapsed control frames, independent of the policy clock.
            elapsed = np.maximum(0.,t.frame-progress.last-self.grip_hold)
            loaded = self.early_grip.apply(t,progress,elapsed,nominal)
            active = alive & self.grip_worlds & (progress.count <= 1)
            out[active] = loaded[active]
        if hasattr(self,'depth_wrist'):
            out = self.depth_wrist.apply(t,progress,out,alive)
        for w in np.flatnonzero(alive & (progress.stage==1) & (self.profiles!=0)):
            profile=PROFILES[self.profiles[w]]
            if (profile.proximal_mode is not None or profile.initial_grip_profile is not None
                    or profile.wrist_depth_gain or profile.wrist_difference_limit_N):continue
            elapsed=t.frame-progress.last[w]-profile.wait_frames
            if elapsed<0:continue
            if self.last_event[w]!=progress.count[w]:
                if profile.require_pivot and min(t.env.load[w,:2])<.012:continue
                self.last_event[w]=progress.count[w]
                self.initial_stroke[w]=t.prev[w]
                self.entry_age[w]=age[w]
            start=max(0,self.release-profile.before_release)
            position=np.clip(start+age[w]-self.entry_age[w],start,self.end)
            left=int(position)
            target=self.motors[left]+(position-left)*(self.motors[min(left+1,self.end)]-self.motors[left])
            wrist_gain=np.broadcast_to(t.opening_wrist_gain,(t.env.n,))[w]
            target[self.wrist]*=wrist_gain
            if profile.relative:
                # Preserve actual initial tensions, then fade the entry offset over six physical decisions.
                entry=self.motors[max(start-1,0)].copy()
                entry[self.wrist]*=wrist_gain
                target=target+max(0.,1.-elapsed/6.)*(self.initial_stroke[w]-entry)
            mask=self.fingers if profile.channels=='fingers' else self.wrist if profile.channels=='wrist' else slice(None)
            if profile.require_pivot:
                mask=self.donor_channels[profile.channels]
            since_start=age[w]-self.entry_age[w] if profile.require_pivot else elapsed
            weight=min(1.,(since_start+1)/profile.blend_frames)
            out[w,mask]+=weight*(target[mask]-out[w,mask])
        return out
