"""Flex2 vendor command replay through Newton XPBD/VBD and Bowden tendon forces."""
import argparse
from collections import deque
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import warp as wp
import newton
from common import ROOT, PASSIVE, GESTURES, FINGERS
from model import build
from trajectory import Reference
from wrist_tendon_lab.self_collision import HandRigidContacts

wp.config.enable_backward=False
wp.config.kernel_cache_dir=str(ROOT/'.runtime/warp_cache')


@wp.kernel
def command(clock:wp.array[wp.float64], dt:float, reference:wp.array2d[float], ref_dt:float,
            manual:wp.array[float], wrist_sweep:bool, target:wp.array[float]):
    i=wp.tid()
    row=int(clock[0]/wp.float64(ref_dt))%reference.shape[0]
    value=reference[row,i]
    if manual[23]>0.0:
        value=manual[i]
    if wrist_sweep:
        value=0.0
    target[i]=value


@wp.kernel
def tick(clock:wp.array[wp.float64],dt:float):
    clock[0]+=wp.float64(dt)


class Simulation:
    def __init__(self,args):
        self.args=args
        (self.model,self.names,self.joints,self.bodies,self.passive,self.geometry,pairs,
         self.pad_bodies,self.object_id,self.pad_labels)=build(args)
        m=self.model
        self.reference=Reference(args.reference,self.names)
        self.dt=1/(args.fps*args.substeps)
        self.s,self.next=m.state(),m.state();self.control=m.control()
        newton.eval_fk(m,m.joint_q,m.joint_qd,self.s)
        self.rigid_contacts = HandRigidContacts(m, args.hand_colliders) if args.hand_colliders else None
        self.q,self.qd=wp.clone(m.joint_q),wp.clone(m.joint_qd)
        self.reference_gpu=wp.array(self.reference.target,dtype=float)
        self.clock=wp.zeros(1,dtype=wp.float64);self.manual=wp.zeros(24)
        self.auto=True;self.manual_goal=np.zeros(23,np.float32);self.manual_value=self.manual_goal.copy()
        self.drive=None
        self.wrist_drive = None
        self.wrist_ids = (self.joints['WR1'], self.joints['WR2'])
        self.wrist_amplitude = (.36, .28)
        if args.drive == 'native' or args.wrist_sweep:
            from wrist_tendon_lab.routing import WristDrive, wrist_sweep_targets
            self.wrist_sweep_kernel = wrist_sweep_targets
            if args.drive == 'native':
                self.wrist_drive = WristDrive(
                    args.wrist_winches, m, args.wrist_stroke, args.radius, use_closure=False)
        if args.drive=='bowden':
            from transmission import BowdenDrive
            self.drive=BowdenDrive(self.passive,m.joint_dof_count,self.geometry,
                radius=args.radius,coupling=args.coupling,compensation=args.compensation=='on',config=args.bowden_config)
        self.hydro=None
        full_hand = getattr(args, 'tactile_1_9', False)
        if pairs:
            from hydro import HydroContact
            # The 128-resolution full-hand skins generate denser pressure patches.
            self.hydro=HydroContact(m, pairs, rigid_contact_max=131072 if full_hand else 16384)
        self.tactile_1_9 = None
        if full_hand:
            from full_hand_tactile import FullHandTactile
            self.tactile_1_9 = FullHandTactile(m, self.hydro.pipeline, self.pad_labels, pairs)
        self.grasp_control=None
        if self.hydro and args.grasp_controller=='force-stop':
            from grasp_control import GraspController
            self.grasp_control=GraspController(m,self.joints,self.pad_bodies,self.pad_labels,
                self.dt,self.reference.duration,args.contact_stop_force)
        if args.solver=='xpbd':
            self.solver=newton.solvers.SolverXPBD(m,iterations=args.iterations,
                joint_linear_relaxation=.5,joint_angular_relaxation=.3, tendon_max_sweeps=32)
        else:
            self.solver=newton.solvers.SolverVBD(m,iterations=args.iterations,
                rigid_joint_linear_ke=1e5,rigid_joint_angular_ke=1e3,rigid_avbd_gamma=0,
                rigid_joint_linear_kd=.05,rigid_joint_angular_kd=.001,
                rigid_body_contact_buffer_size=512, tendon_max_sweeps=32)
        self.jp=m.joint_parent.numpy();self.jc=m.joint_child.numpy()
        self.xp=m.joint_X_p.numpy();self.xc=m.joint_X_c.numpy()
        with wp.ScopedCapture() as capture:self.advance(2)
        self.graph=capture.graph

    def advance(self,count):
        for _ in range(count):
            self.s.clear_forces();self.control.joint_f.zero_()
            wp.launch(command,dim=23,inputs=[self.clock,self.dt,self.reference_gpu,self.reference.dt,
                                           self.manual,self.args.wrist_sweep,self.control.joint_target_q])
            if self.args.wrist_sweep:
                wp.launch(self.wrist_sweep_kernel, dim=1, inputs=[
                    self.clock, wp.vec2i(*self.wrist_ids), wp.vec2(*self.wrist_amplitude),
                    self.control.joint_target_q])
            if self.wrist_drive:
                self.wrist_drive.apply(self.s, self.control, self.manual, self.dt)
            if self.grasp_control:
                self.grasp_control.apply(self.clock,self.hydro.wrenches,self.manual,self.control.joint_target_q)
            if self.drive:
                newton.eval_ik(self.model,self.s,self.q,self.qd)
                self.drive.apply(self.q,self.qd,self.control.joint_target_q,self.control.joint_f)
            if self.hydro:self.hydro.apply(self.s,self.dt)
            contacts = None
            if self.rigid_contacts:
                self.rigid_contacts.collide(self.s, self.dt)
                contacts = self.rigid_contacts.contacts
            self.solver.step(self.s,self.next,self.control,contacts,self.dt)
            self.s,self.next=self.next,self.s
            wp.launch(tick,dim=1,inputs=[self.clock,self.dt])

    def step(self):
        if not self.auto:
            self.manual_value+=np.clip(self.manual_goal-self.manual_value,-1/self.args.fps,1/self.args.fps)
        self.manual.assign(np.r_[self.manual_value,float(not self.auto)].astype(np.float32))
        for _ in range(self.args.substeps//2):wp.capture_launch(self.graph)

    def sample(self,t):
        newton.eval_ik(self.model,self.s,self.q,self.qd)
        q=self.q.numpy(); poses=self.s.body_q.numpy(); velocity=self.s.body_qd.numpy()
        if not np.isfinite(q).all() or not np.isfinite(poses).all() or not np.isfinite(velocity).all():
            raise RuntimeError(f'Non-finite state at {t}')
        gap=0.0
        for j in range(23):
            parent=wp.transform(*self.xp[j]);child=wp.transform(*poses[self.jc[j]])*wp.transform(*self.xc[j])
            if self.jp[j]>=0:parent=wp.transform(*poses[self.jp[j]])*parent
            gap=max(gap,float(np.linalg.norm(np.asarray(wp.transform_get_translation(parent))-np.asarray(wp.transform_get_translation(child)))))
        if gap>.002:raise RuntimeError(f'Joint gap {gap*1000:.3f} mm at {t}')
        _,ref,phase=self.reference.sample((t-1e-8)%self.reference.duration)
        if self.args.wrist_sweep:
            phase='wrist_sweep'
        row={'t':t,'phase':phase,'q':q[:23].tolist(),'reference_q':ref.tolist(),
             'target':self.control.joint_target_q.numpy()[:23].tolist(),'joint_gap_m':gap}
        if self.rigid_contacts:
            row['self_contacts'], _, _ = self.rigid_contacts.sample()
        if self.wrist_drive:
            row['wrist_tendons'] = self.wrist_drive.sample(self.model, self.solver, self.s)
        if self.drive:
            row.update(tension=self.drive.tension.numpy()[0].tolist(),
                desired=self.drive.requested.numpy()[0].tolist(),motor=self.drive.motor.numpy()[0].tolist(),
                coupling_tension=self.drive.coupling_tension.numpy()[0].tolist(),joint_f=self.control.joint_f.numpy()[:23].tolist())
            if not np.isfinite(row['tension']).all():raise RuntimeError('Non-finite tension')
        if self.hydro:
            row['hydro']=self.hydro.sample()
            forces=self.hydro.wrenches.numpy()[self.pad_bodies,:3]
            row['pad_force_N']=np.linalg.norm(forces,axis=1).tolist()
            prefixes=('TT','FT','MT','RT','LT') if self.args.contact_geometry=='tacta' else ('TH','FF','MF','RF','LF')
            row['group_force_N']=[max((row['pad_force_N'][i] for i,n in enumerate(self.pad_labels) if n.startswith(prefix)),default=0.) for prefix in prefixes]
            row['object_position']=poses[self.object_id,:3].tolist()
        if self.tactile_1_9:
            depth, status = self.tactile_1_9.read(self.s)
            row['tactile_1_9'] = {'deformation_m': depth.tolist(), 'status': status.tolist()}
        if self.grasp_control:
            row['grasp_strength']=self.grasp_control.strength.numpy().tolist()
            row['frozen_strength']=self.grasp_control.frozen.numpy().tolist()
        return row

    def ui(self,imgui):
        imgui.text(f'Flex2 / {self.args.solver} / {self.args.drive}')
        if self.rigid_contacts:
            self_contacts, _, _ = self.rigid_contacts.sample()
            imgui.text(f"Self contacts: {self_contacts['contact_count']}")
        if self.args.wrist_sweep:
            imgui.text('Wrist sweep / fixed winches')
            return
        _,self.auto=imgui.checkbox('Replay vendor commands',self.auto)
        for name in ('open','fist','pinch'):
            if imgui.button(name.title()):
                self.auto=False
                self.manual_value=self.q.numpy()[:23].copy()
                self.manual_goal=np.array([GESTURES[name]['joints'].get(n,0) for n in self.names],np.float32)
                for f in FINGERS:self.manual_goal[self.joints[f+'1']]=self.manual_goal[self.joints[f+'2']]
        imgui.text('15 direct joints; 8 tendon-driven joints' if self.drive or self.wrist_drive
                   else 'Direct / transmission-off comparison')
        if self.hydro:imgui.text(f"Hydro faces: {self.hydro.sample()['contact_count']}")

    def draw(self,viewer,t):
        viewer.begin_frame(t);viewer.log_state(self.s)
        if self.wrist_drive and not self.args.hide_tendons:
            from newton.examples.tendon.utils import get_tendon_cable_lines
            starts, ends = get_tendon_cable_lines(self.solver, self.model, self.s)
            viewer.log_lines('native_wrist_tendons', starts, ends, (1., .48, .08), width=.0004)
        if self.drive and not self.args.hide_tendons:
            poses=self.s.body_q.numpy();starts=[];ends=[]
            for f in FINGERS:
                for side in (-1,1):
                    points=[]
                    for joint,offset in [(3,(.015,side*self.args.radius,0)),(2,(.013,side*self.args.radius,0)),(1,(.015,side*self.args.radius,0))]:
                        points.append(np.asarray(wp.transform_point(wp.transform(*poses[self.bodies[f'{f}{joint}_Link']]),wp.vec3(*offset))))
                    starts.extend(points[:-1]);ends.extend(points[1:])
            viewer.log_lines('schematic_cable_routes',wp.array(np.array(starts),dtype=wp.vec3),
                             wp.array(np.array(ends),dtype=wp.vec3),(1,.5,.05),width=.0004)
        if self.hydro and self.args.show_contact_surface:self.hydro.draw(viewer)
        viewer.end_frame()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--solver',choices=('xpbd','vbd'),default='vbd')
    p.add_argument('--drive',choices=('bowden','native','direct','none'),default='bowden')
    p.add_argument('--reference',choices=('isaacsim','mujoco_v1','mujoco_demo','grasp'),default='isaacsim')
    p.add_argument('--scene',choices=('gestures','grasp'),default='gestures')
    p.add_argument('--self-collision', action=argparse.BooleanOptionalAction, default=True,
                   help="Enable rigid self-contact between the hand's imported colliders")
    p.add_argument('--object',choices=('fixed','free'),default='fixed')
    p.add_argument('--contact-geometry',choices=('tacta','tips'),default='tacta')
    p.add_argument('--tactile-1-9', action='store_true',
                   help='Use CAD-derived skins and record 312 native Newton 1.9 normal deformation channels')
    p.add_argument('--grasp-controller',choices=('replay','force-stop'),default='replay')
    p.add_argument('--contact-stop-force',type=float,default=.01,
                   help='Newton skin contact threshold in N; not calibrated to the vendor Tacta threshold')
    p.add_argument('--compensation',choices=('on','off'),default='on')
    p.add_argument('--coupling',type=float,default=800.)
    p.add_argument('--radius',type=float,default=.006)
    p.add_argument('--wrist-sweep',action='store_true',help='Sweep wrists with fixed winches and open proximal joints')
    p.add_argument('--wrist-friction',type=float,default=.12,help='Capstan coefficient at wrist and palm eyelets')
    p.add_argument('--wrist-tendon-compliance',type=float,default=.006,help='Series compliance per wrist cable [m/N]')
    p.add_argument('--wrist-preload',type=float,default=.25,help='Neutral wrist cable preload estimate [N]')
    p.add_argument('--wrist-stroke',type=float,default=.024,help='Maximum forearm winch travel [m]')
    p.add_argument('--bowden-config',type=Path)
    p.add_argument('--kh',type=float,default=2e7);p.add_argument('--mu',type=float,default=.7)
    p.add_argument('--gravity',type=float,default=None,help='Z acceleration: default -9.81 for MuJoCo references, otherwise 0')
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--substeps',type=int,default=None,
                   help='Default: 16 for wrist sweep, 32 for free-space native, otherwise 128')
    p.add_argument('--iterations',type=int,default=40)
    p.add_argument('--seconds',type=float,default=None)
    p.add_argument('--viewer',action='store_true');p.add_argument('--video',type=Path)
    p.add_argument('--renderer',choices=('gl','ovrtx'),default='ovrtx')
    p.add_argument('--width',type=int,default=1120);p.add_argument('--height',type=int,default=800)
    p.add_argument('--rtx-environment',default='studio');p.add_argument('--hide-tendons',action='store_true')
    p.add_argument('--show-contact-surface',action='store_true');p.add_argument('--tag')
    args=p.parse_args()
    if args.tactile_1_9 and (args.scene != 'grasp' or args.contact_geometry != 'tacta'):
        p.error('--tactile-1-9 requires --scene grasp --contact-geometry tacta')
    if args.substeps is None:
        args.substeps = 16 if args.wrist_sweep else 32 if args.drive == 'native' and args.scene == 'gestures' else 128
    if args.wrist_sweep and (args.scene != 'gestures' or args.drive not in ('native','none')):
        p.error('wrist-sweep requires a free-space native or transmission-off run')
    wrist_params = (args.wrist_friction, args.wrist_tendon_compliance, args.wrist_preload, args.wrist_stroke)
    if (not all(np.isfinite(wrist_params)) or min(args.wrist_friction, args.wrist_preload) < 0
            or args.wrist_tendon_compliance <= 0 or args.wrist_preload * args.wrist_tendon_compliance >= .03
            or not 0 <= args.wrist_stroke < .03):
        p.error('wrist friction/preload must be nonnegative, compliance positive, preload shortening and stroke under 30 mm')
    if args.substeps<=0 or args.substeps%2:p.error('substeps must be positive and even')
    if args.fps<=0 or args.iterations<=0:p.error('fps and iterations must be positive')
    if args.seconds==0 and not args.viewer:p.error('--seconds 0 requires --viewer')
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds<0):p.error('seconds must be nonnegative and finite')
    if not all(np.isfinite(x) for x in (args.kh,args.mu,args.radius,args.coupling)) or min(args.kh,args.radius)<=0 or min(args.mu,args.coupling)<0:
        p.error('kh/radius must be positive; mu/coupling nonnegative; all must be finite')
    if args.scene=='grasp' and args.reference=='isaacsim':args.reference='grasp'
    if args.grasp_controller=='force-stop' and (args.scene!='grasp' or args.contact_geometry!='tacta'):
        p.error('force-stop requires --scene grasp --contact-geometry tacta')
    if not np.isfinite(args.contact_stop_force) or args.contact_stop_force<=0:p.error('contact-stop-force must be positive and finite')
    if args.gravity is None:args.gravity=-9.81 if args.reference.startswith('mujoco') else 0.
    if not args.viewer:
        os.environ.setdefault('PYGLET_HEADLESS','true');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    with wp.ScopedDevice('cuda:0'):
        sim=Simulation(args)
        seconds=(4.0 if args.wrist_sweep else sim.reference.duration) if args.seconds is None else args.seconds
        frames=round(seconds*args.fps) if seconds else None
        tag=args.tag or f'{args.reference}_{args.solver}_{args.drive}_{args.compensation}'
        if not args.tag and args.tactile_1_9:tag += '_tactile_1_9'
        if not args.tag and args.wrist_sweep:tag+='_wrist_sweep'
        if not args.tag and args.grasp_controller=='force-stop':tag+='_force_stop'
        out=ROOT/'outputs';out.mkdir(exist_ok=True)
        history=deque(maxlen=6000);viewer=writer=None;render_info={'renderer':'none'}
        start=time.perf_counter();frame=0
        try:
            if args.viewer or args.video:
                if args.renderer=='ovrtx':
                    from rtx_backend import create_viewer
                    viewer,render_info=create_viewer(args)
                else:viewer=newton.viewer.ViewerGL(width=args.width,height=args.height,headless=not args.viewer)
                viewer.set_model(sim.model);viewer.set_camera(wp.vec3(.43,.36,.4))
                viewer.camera.look_at(wp.vec3(0,0,.235));viewer.show_joints=False
                viewer.register_ui_callback(sim.ui,position='side')
            if args.video:
                import imageio.v2 as imageio
                args.video.parent.mkdir(parents=True,exist_ok=True)
                writer=imageio.get_writer(str(args.video),fps=args.fps,codec='libx264',quality=8)
            while frames is None or frame<frames:
                if viewer and not viewer.is_running():break
                if viewer and viewer.is_paused():
                    sim.draw(viewer,frame/args.fps);time.sleep(.01);continue
                sim.step();frame+=1;t=frame/args.fps
                history.append(sim.sample(t))
                if viewer:
                    sim.draw(viewer,t)
                    if frame==1:
                        for _ in range(4):sim.draw(viewer,t)
                    if writer:
                        pixels=viewer.get_frame().numpy();writer.append_data(pixels)
                        if frame in (1,4*args.fps,8*args.fps,frames):imageio.imwrite(out/f'{tag}_{frame:04d}.png',pixels)
                if frame%args.fps==0:
                    row=history[-1]
                    print(f"{tag} t={t:.1f} phase={row['phase']} gap={row['joint_gap_m']*1000:.3f} mm",flush=True)
                if args.viewer:
                    delay=t-(time.perf_counter()-start)
                    if delay>0:time.sleep(min(delay,1/args.fps))
        except KeyboardInterrupt:
            print('Interrupted; saving completed frames.',flush=True)
        finally:
            if writer:writer.close()
            if viewer:viewer.close()
        result={'solver':args.solver,'drive':args.drive,'reference':str(sim.reference.path),
            'scene':args.scene,'object':args.object,'frames':frame,'dt':sim.dt,'names':sim.names,
            'requested_frames':frames,'completed':frames is None or frame==frames,
            'retained_frames':len(history),'history_limit':history.maxlen,
            'gravity':[0,0,args.gravity],'self_collision':args.self_collision,
            'self_collision_pair_count':sim.rigid_contacts.self_pair_count if sim.rigid_contacts else 0,
            'mimic_constraints':0,'native_tendons':sim.model.tendon_count,
            'contact_geometry':args.contact_geometry,'contact_modules':sim.pad_labels,
            'grasp_controller':args.grasp_controller,'contact_stop_force_N':args.contact_stop_force,
            'direct_joint_count':int(np.count_nonzero(sim.model.joint_target_ke.numpy())),
            'passive_position_stiffness':sim.model.joint_target_ke.numpy()[sim.passive].tolist(),
            'rendering':render_info,'wall_seconds':time.perf_counter()-start,'history':list(history)}
        if sim.tactile_1_9:
            result['taxel_slices'] = sim.tactile_1_9.slices
        if sim.drive:result['transmission']=sim.drive.metadata()
        if sim.wrist_drive or args.wrist_sweep:
            result['wrist_routing'] = {'joint_names': ['WR1', 'WR2'], 'sweep': args.wrist_sweep,
                'friction': args.wrist_friction, 'series_compliance_m_per_N': args.wrist_tendon_compliance,
                'preload_N': args.wrist_preload, 'tendon_labels': list(sim.model.tendon_label)}
            if sim.wrist_drive and args.wrist_sweep:
                result['wrist_routing']['geometry_scan'] = sim.wrist_drive.scan(
                    sim.model, sim.wrist_ids, sim.wrist_amplitude)
        (out/f'{tag}.json').write_text(json.dumps(result))
        print('SAVED',out/f'{tag}.json',flush=True)


if __name__=='__main__':main()
