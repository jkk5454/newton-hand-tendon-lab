"""Batched Newton MuJoCo Warp dynamics for the nominal Flex2 MJCF and Bowden transmission."""

import tempfile
import hashlib
from contextlib import contextmanager, nullcontext
from threading import Lock
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from coin_palmar_physics import SOURCE
from coin_pinch_bridge import measurements
from coin_rl import record_contact_capacity, record_solver_overflow
from coin_validation import make_coin_solver
from coin_winch_audit import Samples
from coin_winch_drive import WinchDrive, pull_cables
from common import FINGERS
from coin_winch_task import REFERENCE_PACK, ROOT, Task


_capture_lock = Lock()
PACKED_MODEL = ROOT / 'references/coin_xpbd/model'


def source_model():
    """Read the archived MJCF with locally prepared release meshes."""
    folder = SOURCE if (SOURCE / 'input.xml').is_file() else PACKED_MODEL
    file = folder / 'input.xml'
    tree = ET.parse(file)
    if folder == SOURCE:
        original = mj.MjModel.from_xml_path(str(file))
    else:
        for mesh in tree.findall('./asset/mesh'):
            parts = Path(mesh.attrib['file']).parts
            asset = ROOT.joinpath(*parts[parts.index('vendor'):])
            if not asset.is_file():
                raise FileNotFoundError(f'Run flex2_tendon_newton/prepare_assets.py to install {asset.name}')
            mesh.set('file', str(asset))
        original = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
    return file, tree, original


@contextmanager
def convex_workspace():
    """Keep a larger EPA edge buffer in this hand's captured rigid contact kernels."""
    from mujoco_warp._src import collision_convex
    # In this MJWarp version the rigid narrowphase reads a Python module constant
    # when it allocates scratch arrays. The Warp kernels check the actual array size.
    with _capture_lock:
        previous = collision_convex.MJ_MAX_EPAHORIZON
        collision_convex.MJ_MAX_EPAHORIZON = max(previous, 64)
        try:
            yield
        finally:
            collision_convex.MJ_MAX_EPAHORIZON = previous


@wp.kernel
def ramp_spools(previous: wp.array2d[float], target: wp.array2d[float], duration: wp.array[int],
                tick: wp.array[int], stroke: wp.array2d[float]):
    w,c=wp.tid()
    k=tick[0]+1
    goal=target[w,c]
    if k<duration[w]:
        goal=wp.lerp(previous[w,c],goal,float(k)/float(duration[w]))
    stroke[w,c]=goal


class MatchedGPU:
    def __init__(self, hand_joints, worlds=1, substeps=32, backend='mujoco-warp', *, mute_drive=False,compact=False,
                 spool_ramp_substeps=0,opening_spool_ramp_substeps=0,vbd_convex_contacts=False,ordered_contact_rows=False,ordered_limit_rows=False,xpbd_iterations=2,
                 xpbd_contact_weighting=True,reel_damping=None,passive_hinge_scale=None,reflected_rotors=False,rotor_drag=False,
                 track_pivot_roll=False,opening_impulse=None,track_little_reach=False,xpbd_relaxation=None,
                 audit_class=Samples,contact_hull_indices=None):
        wp.set_device('cuda:0')
        if backend not in ('mujoco-warp','vbd','xpbd') or substeps < 4 or substeps % 4:
            raise ValueError('Select a Newton GPU solver and whole four-substep measurement windows')
        self.backend = backend
        native=backend in ('vbd','xpbd')
        if xpbd_iterations<1 or (backend!='xpbd' and xpbd_iterations!=2):
            raise ValueError('XPBD iterations must be positive and apply only to XPBD')
        if not xpbd_contact_weighting and backend!='xpbd':
            raise ValueError('Contact-count weighting applies only to XPBD')
        relaxation = {}
        if xpbd_relaxation is not None:
            values = np.asarray(xpbd_relaxation, dtype=float)
            if backend != 'xpbd' or values.shape != (3,) or not np.all((values > 0) & (values <= 1)):
                raise ValueError('XPBD requires three relaxation factors in (0, 1] for joint translation, joint rotation and contact')
            relaxation = dict(zip(('joint_linear_relaxation', 'joint_angular_relaxation', 'rigid_contact_relaxation'), values.tolist()))
        self.ordered_contact_rows=ordered_contact_rows
        self.ordered_limit_rows=ordered_limit_rows
        if ordered_limit_rows and not ordered_contact_rows:raise ValueError('Ordered joint limits require ordered dense contact rows')
        if ordered_contact_rows and backend!='mujoco-warp':raise ValueError('Ordered contact rows require MuJoCo Warp')
        self.contact_yield = None
        self.gravity_m_s2=9.81
        self.mute_drive = mute_drive
        self.n, self.substeps, self.dt = worlds, substeps, 1/(30*substeps)
        self.source, tree, original = source_model()
        with np.load(self.source.with_name('executed.npz')) as archive:
            initial = archive['initial']
            hull = int(archive['hull_vertices'])
        if np.any(initial[1+original.nq:]):
            raise ValueError('Expected a stationary coin and hand')
        tree.getroot().remove(tree.getroot().find('actuator'))
        if rotor_drag and (not reflected_rotors or passive_hinge_scale is None):
            raise ValueError('Rotor drag requires reflected rotors and an explicit damping scale')
        self.rotor_drag=rotor_drag
        self.rotor_qi=None
        self.rotor_body_indices=set()
        if reflected_rotors:
            if backend!='xpbd':
                raise ValueError('The reflected-inertia carriers require native XPBD')
            from coin_winch_armature import add_reflected_rotors,couple_reflected_rotors
            armatures=add_reflected_rotors(tree,original,hand_joints)
        b = newton.ModelBuilder(gravity=(0.,0.,-9.81))
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'hand.xml'
            tree.write(file, encoding='unicode')
            b.add_mjcf(str(file),enable_self_collisions=True,mesh_maxhullvert=hull)
        if reflected_rotors:
            couple_reflected_rotors(b,hand_joints)
        self.convex_contact_meshes=0
        matched_meshes = {}
        if contact_hull_indices is not None:
            if not (native and vbd_convex_contacts):
                raise ValueError('Matched hull indices require native convex collisions')
            from coin_winch_contact_hulls import matched_contact_meshes
            matched_meshes = matched_contact_meshes(b, contact_hull_indices)
        if vbd_convex_contacts:
            if not native:raise ValueError('Convex Newton collision shapes require a native collision backend')
            self.convex_contact_meshes=len(b.approximate_meshes('convex_hull',raise_on_failure=True))
            if not self.convex_contact_meshes:raise ValueError('No mesh collision shapes were converted')
            for shape, replacement in matched_meshes.items():
                if b.shape_type[shape] != newton.GeoType.CONVEX_MESH:
                    raise ValueError(f'Expected a convex collision mesh at shape {shape}')
                b.shape_source[shape] = replacement
        if worlds > 1:
            batch = newton.ModelBuilder(gravity=(0.,0.,-9.81))
            newton.solvers.SolverMuJoCo.register_custom_attributes(batch)
            batch.replicate(b,copy_count=worlds,separate_worlds=True)
            b = batch
        if backend == 'vbd':
            b.color()
        self.model = model = b.finalize(device='cuda:0')
        if native:
            if backend=='xpbd':
                self.solver=newton.solvers.SolverXPBD(model,iterations=xpbd_iterations,
                    rigid_contact_con_weighting=xpbd_contact_weighting,deterministic=wp.DeterministicMode.RUN_TO_RUN,
                    **relaxation)
            else:
                self.solver = make_coin_solver(model,deterministic=wp.DeterministicMode.RUN_TO_RUN)
            self.triangle_capacity = min(131072*worlds,(1<<20)-1)
            self.pipeline = newton.CollisionPipeline(model,rigid_contact_max=max(2048,256*worlds),
                max_triangle_pairs=self.triangle_capacity,broad_phase='explicit',deterministic=True)
            self.capacity_peak = wp.zeros(3,dtype=int)
            contacts = self.pipeline.contacts()
        else:
            ncon,nj = (64,192) if compact else (256,1024)
            self.solver = newton.solvers.SolverMuJoCo(model,use_mujoco_cpu=False,use_mujoco_contacts=True,
                nconmax=ncon,njmax=nj,deterministic=wp.DeterministicMode.RUN_TO_RUN,kinematic_switchable_roots=False,
                enable_multiccd=not bool(int(original.opt.disableflags)&int(mj.mjtDisableBit.mjDSBL_MULTICCD)))
            if self.solver.mj_model.nu:
                raise ValueError('The hand has an active MuJoCo actuator')
            contacts = newton.Contacts(ncon*worlds,0,device='cuda:0')
        if np.any(model.joint_target_ke.numpy()) or np.any(model.joint_target_kd.numpy()):
            raise ValueError('Joint servos must be disabled in the coin benchmark')
        nj, self.nb = model.joint_count//worlds, model.body_count//worlds
        joint_names = [s.rsplit('/',1)[-1] for s in model.joint_label[:nj]]
        self.labels = list(model.body_label[:self.nb])
        body_names = [s.rsplit('/',1)[-1] for s in self.labels]
        self.ids = {name:i for i,name in enumerate(body_names)}
        self.palm, self.coin = self.ids['WR2_Link'], self.ids['training_coin']
        self.joints = {name:joint_names.index(name) for name in hand_joints}
        self.qi = model.joint_q_start.numpy()[list(self.joints.values())]
        self.vi = model.joint_qd_start.numpy()[list(self.joints.values())]
        if reflected_rotors:
            rotor_joints=[joint_names.index('rotor_axis_'+name) for name in hand_joints]
            self.rotor_qi=model.joint_q_start.numpy()[rotor_joints]
            self.rotor_vi=model.joint_qd_start.numpy()[rotor_joints]
            self.rotor_inertias=armatures
            self.rotor_body_indices={self.ids['rotor_'+name] for name in hand_joints}
            if set(model.shape_body.numpy()) & self.rotor_body_indices:
                raise ValueError('Reflected-inertia rotors must carry no collision geometry')
        self.coin_coord = int(model.joint_q_start.numpy()[joint_names.index('coin')])
        self.coin_dof = int(model.joint_qd_start.numpy()[joint_names.index('coin')])
        coords = model.joint_q.numpy().reshape(worlds,-1).copy()
        for i,name in zip(self.qi,self.joints,strict=True):
            coords[:,i] = initial[1+original.joint(name).qposadr.item()]
        src = 1+original.joint('coin').qposadr.item()
        coords[:,self.coin_coord:self.coin_coord+7] = np.r_[initial[src:src+3],np.roll(initial[src+3:src+7],-1)]
        self.nominal_coords = coords
        geometry = [[np.linalg.norm(original.body_pos[original.jnt_bodyid[original.joint(d+j).id]])*.5
                     for j in ('2','1')] + [.020 if d=='LF' else .015] for d in FINGERS]
        self.drive = WinchDrive(model,self.joints,geometry,worlds,2)
        durations=np.broadcast_to(spool_ramp_substeps,(worlds,))
        if np.any((durations<0)|(durations>substeps)|(durations!=np.floor(durations))):
            raise ValueError('A winch ramp must fit in one control interval')
        self.spool_ramp=durations.astype(np.int32)
        if not 0<=opening_spool_ramp_substeps<=substeps:
            raise ValueError('The opening winch ramp must fit in one control interval')
        self.opening_spool_ramp=opening_spool_ramp_substeps
        self.has_spool_ramp=bool(self.spool_ramp.any() or opening_spool_ramp_substeps)
        if self.has_spool_ramp:
            self.ramp_duration=wp.zeros(worlds,dtype=int)
            self.previous_spool=wp.empty_like(self.drive.strokes)
            self.applied_spool=wp.empty_like(self.drive.strokes)
        self.state, self.other, self.control = model.state(),model.state(),model.control()
        self.bearings=None
        if passive_hinge_scale is not None:
            if backend!='xpbd':
                raise ValueError('The split passive hinge adapter applies only to native XPBD')
            from coin_winch_joint_damping import PassiveHinges,RotorBearings
            bearing_type=RotorBearings if rotor_drag else PassiveHinges
            self.bearings=bearing_type(self,passive_hinge_scale)
        self.reel_damping=None
        if reel_damping is not None:
            if not native:
                raise ValueError('The substep winch velocity feedback needs native joint velocity readings')
            from coin_winch_reel_damping import ReelDamping
            self.reel_damping=ReelDamping(self,reel_damping)
        self.opening_impulse=None
        if opening_impulse is not None:
            if backend!='xpbd':
                raise ValueError('The calibrated impulse reference requires native XPBD contact loads')
            from coin_winch_opening_impulse import OpeningImpulse
            self.opening_impulse=OpeningImpulse(self,*opening_impulse)
        self.physics_info=dict(solver=type(self.solver).__name__,state_device=str(self.state.joint_q.device),
                               mujoco_cpu_step=bool(getattr(self.solver,'use_mujoco_cpu',False)),
                               collisions=type(self.pipeline).__name__ if native else 'MuJoCo Warp',
                               tendon_kernel='pull_cables',active_winches=len(self.drive.labels),
                               physics_step_s=self.dt)
        if native and vbd_convex_contacts:
            self.physics_info.update(
                collision_worlds=worlds,
                convex_gjk_mpr_dispatch='split' if self.pipeline.narrow_phase.split_gjk_mpr else 'fused',
            )
        if self.opening_impulse is not None:
            self.physics_info['opposed_face_impulse_feedback']=dict(
                channels=['FF4','MF4'],reference_steps=self.opening_impulse.reference.shape[0],
                gains_m_per_Ns=self.opening_impulse.gain.numpy().tolist(),correction_limit_mm=2.,slew_mm_per_s=80.)
        if self.reel_damping is not None:
            self.physics_info['winch_damping_finger_wrist_seconds']=self.reel_damping.settings.tolist()
        if matched_meshes:
            self.physics_info['contact_hull_indices'] = dict(shapes=len(matched_meshes),
                sha256=hashlib.sha256(Path(contact_hull_indices).read_bytes()).hexdigest())
        if backend=='xpbd':
            self.physics_info.update(xpbd_iterations=xpbd_iterations,rigid_contact_con_weighting=xpbd_contact_weighting)
            self.physics_info['xpbd_relaxation'] = {name: getattr(self.solver, name) for name in
                ('joint_linear_relaxation', 'joint_angular_relaxation', 'rigid_contact_relaxation')}
        if self.bearings is not None:
            method='implicit_drag_on_constraint_coupled_rotors' if rotor_drag else 'implicit_angular_impulse_before_constraints'
            self.physics_info.update(passive_hinge_integration=method,
                source_hinge_damping_Nms=self.bearings.source,passive_hinge_scale=self.bearings.scale.tolist())
        if reflected_rotors:
            self.physics_info.update(reflected_inertia='base_mounted_one_to_one_constraint',
                reflected_inertia_kg_m2=armatures.tolist(),rotor_count_per_world=len(self.rotor_qi))
        if ordered_contact_rows:self.physics_info['contact_row_order']='geometry_pair_then_depth'
        if ordered_limit_rows:self.physics_info['joint_limit_row_order']='model_limited_joint_order'
        print(f"Physics: {self.physics_info['solver']} on {self.physics_info['state_device']}, "
              f"collisions: {self.physics_info['collisions']}, MuJoCo CPU step: {self.physics_info['mujoco_cpu_step']}",
              flush=True)
        groups = []
        for body in model.shape_body.numpy():
            name = body_names[body%self.nb] if body>=0 else ''
            groups.append(-2 if name=='training_coin' else
                          next((j for j,p in enumerate(('FF','MF','RF','LF','TH','WR2')) if name.startswith(p)),6))
        world_ids = np.maximum(0,model.shape_world.numpy())
        self.hand_contacts = SimpleNamespace(contacts=contacts)
        self.obs = self.solver.observables(['contact_f'] if native else ['contact_f','overflow'],contacts=contacts)
        self.force_inputs = [contacts.rigid_contact_count,contacts.rigid_contact_shape0,contacts.rigid_contact_shape1,
                             wp.array(world_ids,dtype=int),wp.array(groups,dtype=int),self.obs.contact_f,
                             contacts.rigid_contact_point0,contacts.rigid_contact_point1]
        self.audit = audit_class(self,track_pivot_roll,track_little_reach)
        self.overflow = wp.zeros(worlds+1,dtype=int)
        self._set_coords(coords)
        self.nominal_palm = self.q[:,self.palm,3:].copy()
        row_context=nullcontext()
        if ordered_contact_rows:
            from coin_winch_constraint_order import ordered_rows
            row_context=ordered_rows(True,order_limits=ordered_limit_rows)
        with (convex_workspace() if backend=='mujoco-warp' else nullcontext()), row_context, wp.ScopedCapture() as capture:
            a,z = self.state,self.other
            for _ in range(4):
                self.control.joint_f.zero_()
                if native:
                    a.clear_forces()
                    newton.eval_ik(model,a,a.joint_q,a.joint_qd)
                    self.pipeline.collide(a,contacts,dt=self.dt)
                    narrow = self.pipeline.narrow_phase
                    reducer = narrow.global_contact_reducer
                    if narrow.triangle_pairs_count is not None:
                        wp.launch(record_contact_capacity,dim=1,inputs=[narrow.triangle_pairs_count,
                                  reducer.ht_insert_failures,reducer.buffer_overflows,self.capacity_peak])
                d = self.drive
                stroke=d.strokes
                if self.has_spool_ramp:
                    wp.launch(ramp_spools,dim=(worlds,38),inputs=[self.previous_spool,d.strokes,
                              self.ramp_duration,self.audit.tick,self.applied_spool])
                    stroke=self.applied_spool
                if self.reel_damping is not None:
                    stroke=self.reel_damping.apply(self,a.joint_qd,stroke)
                if self.opening_impulse is not None:
                    stroke=self.opening_impulse.apply(self,stroke)
                wp.launch(pull_cables,dim=(worlds,19),inputs=[a.joint_q,a.joint_qd,d.coords,d.dofs,d.config,
                          d.geom,d.rad,stroke,d.history,d.tension,d.passive,d.moment,self.control.joint_f])
                if mute_drive:
                    self.control.joint_f.zero_()
                if self.bearings is not None:
                    self.bearings.apply(a,self.control)
                wp.copy(self.audit.pre_pose,a.body_q)
                self.solver.step(a,z,self.control,contacts,self.dt,observables=self.obs)
                if not native:
                    wp.launch(record_solver_overflow,dim=worlds+1,inputs=[self.obs.overflow,self.overflow])
                self.audit.capture(a,z)
                if self.opening_impulse is not None:
                    self.opening_impulse.observe(self)
                a,z = z,a
        self.graph = capture.graph

    def _set_coords(self, coords, velocity=None):
        if self.rotor_qi is not None:
            coords=coords.copy()
            coords[:,self.rotor_qi]=coords[:,self.qi]
        self.state.joint_q.assign(coords.ravel())
        if velocity is None:
            self.state.joint_qd.zero_()
        else:
            velocity=np.array(velocity,dtype=np.float32,copy=True)
            if velocity.shape!=(self.n,self.model.joint_dof_count//self.n) or not np.isfinite(velocity).all():
                raise ValueError('Initial motion requires one finite generalized velocity per native DOF')
            if self.rotor_qi is not None:velocity[:,self.rotor_vi]=velocity[:,self.vi]
            self.state.joint_qd.assign(velocity.ravel())
        newton.eval_fk(self.model,self.state.joint_q,self.state.joint_qd,self.state)
        self.solver.reset(self.state,flags=0)
        self.q = self.state.body_q.numpy().reshape(self.n,self.nb,7)

    def set_gravity_m_s2(self,magnitude):
        """Update the gravity array referenced by the recorded Newton GPU step."""
        if not np.isfinite(magnitude) or magnitude<0:
            raise ValueError('Gravity magnitude must be finite and nonnegative')
        gravity=self.model.gravity.numpy()
        gravity[:]=[0.,0.,-magnitude]
        self.model.gravity.assign(gravity)
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        if self.backend=='mujoco-warp':
            actual=self.solver.mjw_model.opt.gravity.numpy()
            if not np.allclose(actual,gravity[0],rtol=0.,atol=1e-5):
                raise ValueError('MuJoCo Warp is using a different gravity than the Newton model')
        self.gravity_m_s2=float(magnitude)

    def set_native_world_gravities(self,magnitudes):
        """Assign independently measured downward accelerations to disjoint native worlds."""
        values=np.asarray(magnitudes,dtype=np.float32)
        if self.backend!='xpbd' or values.shape!=(self.n,) or not np.all(np.isfinite(values)&(values>=0)):
            raise ValueError('Use one finite nonnegative gravity for each XPBD world')
        gravity=self.model.gravity.numpy()
        if gravity.shape!=(self.n+1,3) or self.model.world_count!=self.n:
            raise ValueError('Expected separate local worlds and a global gravity entry')
        owners=self.model.body_world.numpy().reshape(self.n,-1)
        if not np.all(owners==np.arange(self.n)[:,None]):
            raise ValueError('Each hand and free coin must belong to its own gravity world')
        gravity[:-1]=0.
        gravity[:-1,2]=-values
        self.model.gravity.assign(gravity)
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        np.testing.assert_array_equal(self.model.gravity.numpy(),gravity)
        self.gravity_m_s2=values.astype(float)

    def compare_compiled_model(self):
        """Check the Newton GPU solver's compiled template against the seven-lap binary."""
        cpu = mj.MjModel.from_binary_path(str(SOURCE/'solver_model.mjb'))
        gpu = self.solver.mj_model
        report = {'physics_backend':'Newton MuJoCo Warp','physics_dt_s':self.dt,
                  'cpu_for_reference_only':str(SOURCE/'solver_model.mjb')}
        for key in ('nbody','ngeom','nq','nv','nmesh','nu','npair','nexclude'):
            report[key] = [int(getattr(m,key)) for m in (cpu,gpu)]
        for key in ('iterations','ls_iterations','ccd_iterations','integrator','solver','cone','impratio',
                    'enableflags','disableflags','gravity','tolerance','ccd_tolerance'):
            report[key] = [np.asarray(getattr(m.opt,key)).tolist() for m in (cpu,gpu)]
        # The CPU benchmark disables the original joint actuators after loading the binary.
        for family,n in (('geom','ngeom'),('body','nbody'),('joint','njnt')):
            names = [[getattr(m,family)(i).name for i in range(getattr(m,n))] for m in (cpu,gpu)]
            report[family+'_order_matches'] = names[0] == names[1]
        if report['geom_order_matches']:
            props = ('geom_friction','geom_margin','geom_gap','geom_solref','geom_solimp','geom_condim',
                     'geom_type','geom_size','geom_pos','geom_contype','geom_conaffinity','geom_priority')
            for key in props:
                old,new = (np.asarray(getattr(m,key),float) for m in (cpu,gpu))
                delta = np.abs(old-new).reshape(cpu.ngeom,-1).max(axis=1)
                report[key] = dict(max_absolute_delta=float(delta.max()),
                                   rows_over_1e_7=int((delta>1.e-7).sum()),
                                   cpu_range=[float(old.min()),float(old.max())],gpu_range=[float(new.min()),float(new.max())])
        for key,align in [('body_mass','body'),('body_inertia','body'),('dof_damping','joint'),('dof_armature','joint')]:
            if report[align+'_order_matches']:
                report[key+'_max_absolute_delta'] = float(np.abs(getattr(cpu,key)-getattr(gpu,key)).max())
        if report['body_order_matches']:
            # A compiler can reorder principal axes while preserving the physical tensor.
            tensors = []
            for m in (cpu,gpu):
                basis = Rotation.from_quat(np.roll(m.body_iquat,-1,axis=1)).as_matrix()
                tensors.append((basis*m.body_inertia[:,None,:]) @ basis.transpose(0,2,1))
            delta = np.linalg.norm(tensors[0]-tensors[1],axis=(1,2))
            relative = delta / np.maximum(1.e-15,np.linalg.norm(tensors[0],axis=(1,2)))
            report['body_tensor_max_relative_delta'] = float(relative.max())
            report['body_tensor_largest_relative_body'] = cpu.body(int(relative.argmax())).name
            coin = next(i for i in range(cpu.nbody) if cpu.body(i).name.endswith('training_coin'))
            report['coin_tensor_relative_delta'] = float(relative[coin])
        return report

    def initial_vbd_contacts(self):
        """Compare static contact gaps before either model takes its first dynamics step."""
        if self.n != 1 or self.backend != 'vbd' or not self.mute_drive:
            raise ValueError('Static VBD comparison requires one world')
        self.reset(np.zeros((1,3)))
        data = self.hand_contacts.contacts
        self.pipeline.collide(self.state,data,dt=self.dt)
        count = int(data.rigid_contact_count.numpy()[0])
        if count >= data.rigid_contact_max:
            raise RuntimeError('Initial contact buffer exhausted')
        shape_body = self.model.shape_body.numpy()
        a,b = [shape_body[getattr(data,k).numpy()[:count]] for k in ('rigid_contact_shape0','rigid_contact_shape1')]
        rows = []
        if count:
            world_points = []
            for i,bodies in enumerate((a,b)):
                local = getattr(data,f'rigid_contact_point{i}').numpy()[:count]
                point = local.copy()
                moving = bodies>=0
                poses = self.q[0,bodies[moving]]
                if len(poses):
                    point[moving] = poses[:,:3]+Rotation.from_quat(poses[:,3:]).apply(local[moving])
                world_points.append(point)
            gap = np.sum((world_points[1]-world_points[0])*data.rigid_contact_normal.numpy()[:count],axis=1)
            gap -= data.rigid_contact_margin0.numpy()[:count]+data.rigid_contact_margin1.numpy()[:count]
            leaf = lambda i:self.labels[i].rsplit('/',1)[-1] if i>=0 else 'world'
            rows = [(leaf(i),leaf(j),float(g)*1000) for i,j,g in zip(a,b,gap,strict=True)]
        cpu = mj.MjModel.from_binary_path(str(SOURCE/'solver_model.mjb'))
        cpu_data = mj.MjData(cpu)
        original = mj.MjModel.from_xml_path(str(self.source))
        with np.load(SOURCE/'executed.npz') as archive:
            source_q = archive['initial'][1:1+original.nq]
        for j in range(cpu.njnt):
            name = cpu.joint(j).name.rsplit('_',1)[-1]
            width = 7 if cpu.jnt_type[j]==mj.mjtJoint.mjJNT_FREE else 1
            src = int(original.joint(name).qposadr[0])
            dst = int(cpu.jnt_qposadr[j])
            cpu_data.qpos[dst:dst+width] = source_q[src:src+width]
        mj.mj_forward(cpu,cpu_data)
        cpu_rows = [(cpu.body(cpu.geom_bodyid[c.geom1]).name,cpu.body(cpu.geom_bodyid[c.geom2]).name,float(c.dist)*1000)
                    for c in cpu_data.contact]
        def stats(contacts):
            coin = [r for r in contacts if any(s.endswith('training_coin') for s in r[:2])]
            hand = [r for r in contacts if not any(s.endswith('training_coin') for s in r[:2])]
            return {label:dict(points=len(group), deepest=sorted(group,key=lambda r:r[2])[:5])
                    for label,group in [('coin',coin),('hand',hand)]}
        result = dict(frame=0,nominal_world=True,signed_gap_unit='mm',vbd=stats(rows),cpu=stats(cpu_rows))
        joint_q, joint_qd = self.nominal_coords.copy(), self.state.joint_qd.numpy().copy()
        newton.eval_ik(self.model,self.state,self.drive.q,self.drive.qd)
        result['initial_fk_ik_hand_error_rad'] = float(np.max(np.abs(self.drive.q.numpy()[self.qi]-joint_q[0,self.qi])))
        result['initial_ik_hand_velocity_error_rad_s'] = float(np.max(np.abs(self.drive.qd.numpy()[self.vi]-joint_qd[self.vi])))
        # Isolate contact and structural dynamics with all generalized drive efforts held at zero.
        self.reset(np.zeros((1,3)))
        old = self.q[:,self.coin].copy()
        sample = self.step(np.zeros((1,38),np.float32))[0]
        result['unactuated_first_frame'] = dict(substeps=self.substeps,
            max_applied_effort=float(np.abs(self.control.joint_f.numpy()).max()),
            max_coin_overlap_mm=sample['max_overlap_mm'],probe='gravity_and_passive_joint_constraints',
            coin_world_displacement_mm=float(np.linalg.norm(self.q[0,self.coin,:3]-old[0,:3])*1000))
        return result

    def reset(self, offsets_mm, *, posture=None):
        offsets_mm = np.asarray(offsets_mm)
        if offsets_mm.shape!=(self.n,3) or not np.isfinite(offsets_mm).all():
            raise ValueError('Expected one finite palm-frame coin offset per world')
        coords,palms=(self.nominal_coords.copy(),self.nominal_palm) if posture is None else posture[:2]
        coords[:,self.coin_coord:self.coin_coord+3] += Rotation.from_quat(palms).apply(offsets_mm)*.001
        velocity=posture[4] if posture is not None and len(posture)>4 else None
        self._set_coords(coords,velocity)
        self.drive.reset(np.ones(self.n,bool))
        if self.opening_impulse is not None:
            self.opening_impulse.reset()
        if self.reel_damping is not None:
            self.reel_damping.offset.zero_()
        if posture is not None:
            self.drive.strokes.assign(posture[2])
            self.drive.history.assign(posture[3])
        if self.contact_yield is not None:
            self.contact_yield.payout.zero_()
        if self.has_spool_ramp:
            self.ramp_duration.zero_()
        self.overflow.zero_()
        if self.backend in ('vbd','xpbd'):
            self.capacity_peak.zero_()
        self.audit.tick.zero_()
        self.frame = 0

    def step(self, commands, *, interval_strokes=None):
        if interval_strokes is not None:
            interval_strokes = np.asarray(interval_strokes, dtype=np.float32)
            if (interval_strokes.shape != (self.substeps//4, self.n, 38)
                    or not np.isfinite(interval_strokes).all()
                    or np.max(abs(interval_strokes)) > self.drive.params.max_travel + 1e-7
                    or not np.array_equal(interval_strokes[-1], np.asarray(commands, np.float32))):
                raise ValueError('Motor intervals must be bounded, finite and end at the requested command')
            if self.has_spool_ramp or self.contact_yield is not None:
                raise ValueError('A timed motor sequence needs direct winch commands')
        before,_ = measurements(self)
        old = self.q[:,self.coin].copy()
        if self.has_spool_ramp:
            wp.copy(self.previous_spool,self.drive.strokes)
        self.drive.set_strokes(commands if interval_strokes is None else interval_strokes[0])
        self.audit.start_frame()
        yielding = self.contact_yield
        if yielding is not None:
            wp.copy(yielding.target, self.drive.strokes)
        for i in range(self.substeps//4):
            if interval_strokes is not None and i and not np.array_equal(interval_strokes[i], interval_strokes[i-1]):
                self.drive.set_strokes(interval_strokes[i])
            if yielding is not None:
                yielding.apply(self, i)
            wp.capture_launch(self.graph)
            if yielding is not None:
                yielding.observe(self, i)
        if self.backend in ('vbd','xpbd'):
            newton.eval_ik(self.model,self.state,self.state.joint_q,self.state.joint_qd)
            peak = self.capacity_peak.numpy()
            c = self.hand_contacts.contacts
            counts = c.contact_counters.numpy()
            if peak[0]>=self.triangle_capacity or peak[1:].any() or counts[0]>=c.rigid_contact_max or counts[2]:
                raise RuntimeError(f'Newton collision capacity exceeded: {peak.tolist()}, {counts.tolist()}')
        overflow=self.overflow.numpy()
        overflow_worlds=np.flatnonzero(overflow)
        if len(overflow_worlds):
            raise RuntimeError(f'MuJoCo Warp reported a solver limit in frame {self.frame+1}, '
                               f'worlds and flags {dict(zip(overflow_worlds.tolist(),overflow[overflow_worlds].tolist()))} '
                               f'(index {self.n} is shared)')
        self.frame += 1
        self.q = self.state.body_q.numpy().reshape(self.n,self.nb,7)
        return self.audit.rows(self.frame,self.ids,old,before*1000)

    def rows(self, frame, ids, last, last_local, *, indices):
        if self.frame != frame:
            raise ValueError('The contact sample must correspond to the just-integrated frame')
        return [self.last_rows[i] for i in indices]


def coin_twist_in_palm(poses, twists, centers_of_mass, palm, coin):
    """Derivative of the coin origin and relative orientation in the moving WR2 frame."""
    palm_rotation = Rotation.from_quat(poses[:, palm, 3:])
    coin_rotation = Rotation.from_quat(poses[:, coin, 3:])
    wrist, disk = twists[:, palm], twists[:, coin]
    palm_origin_v = wrist[:, :3] - np.cross(wrist[:, 3:], palm_rotation.apply(centers_of_mass[palm]))
    coin_origin_v = disk[:, :3] - np.cross(disk[:, 3:], coin_rotation.apply(centers_of_mass[coin]))
    arm = poses[:, coin, :3] - poses[:, palm, :3]
    linear = coin_origin_v - palm_origin_v - np.cross(wrist[:, 3:], arm)
    angular = disk[:, 3:] - wrist[:, 3:]
    inverse = palm_rotation.inv()
    return np.column_stack((inverse.apply(linear), inverse.apply(angular)))


class MatchedTask(Task):
    """Whole-handoff controller interface for the physically measured GPU worlds."""
    def __init__(self, recording, worlds, backend='mujoco-warp', *, mute_drive=False,compact=False,spool_ramp_substeps=0,substeps=32,
                 opening_spool_ramp_substeps=0,ccd_tolerance=None,contact_yield_N=0.,vbd_convex_contacts=False,
                 ordered_contact_rows=False,ordered_limit_rows=False,xpbd_iterations=2,xpbd_contact_weighting=True,reel_damping=None,
                 passive_hinge_scale=None,reflected_rotors=False,rotor_drag=False,track_pivot_roll=False,opening_impulse=None,
                 track_little_reach=False,xpbd_relaxation=None,audit_class=Samples,contact_hull_indices=None):
        self.backend = backend
        self.initialization_calls=0
        self.boundary_restore_calls=0
        with np.load(recording/'rollout.npz') as tape:
            self.names = tape['hand_joints'].tolist()
        self.env = e = MatchedGPU(self.names,worlds,substeps=substeps,backend=backend,mute_drive=mute_drive,compact=compact,
                                  spool_ramp_substeps=spool_ramp_substeps,opening_spool_ramp_substeps=opening_spool_ramp_substeps,
                                  vbd_convex_contacts=vbd_convex_contacts,ordered_contact_rows=ordered_contact_rows,
                                  ordered_limit_rows=ordered_limit_rows,xpbd_iterations=xpbd_iterations,
                                  xpbd_contact_weighting=xpbd_contact_weighting,reel_damping=reel_damping,passive_hinge_scale=passive_hinge_scale,
                                  reflected_rotors=reflected_rotors,rotor_drag=rotor_drag,track_pivot_roll=track_pivot_roll,
                                  opening_impulse=opening_impulse,track_little_reach=track_little_reach,
                                  xpbd_relaxation=xpbd_relaxation,audit_class=audit_class,contact_hull_indices=contact_hull_indices)
        if np.any(contact_yield_N):
            from coin_winch_contact_yield import ContactYield
            if e.has_spool_ramp:
                raise ValueError('Choose a single controller for the motor rise time')
            e.contact_yield = ContactYield(e, contact_yield_N)
        self.ccd_tolerance=None
        if ccd_tolerance is not None and (backend!='mujoco-warp' or not np.isfinite(ccd_tolerance) or ccd_tolerance<=0):
            raise ValueError('MuJoCo Warp needs a positive finite convex collision tolerance')
        if backend=='mujoco-warp':
            setting=e.solver.mjw_model.opt.ccd_tolerance
            if ccd_tolerance is not None:setting.fill_(ccd_tolerance)
            self.ccd_tolerance=float(setting.numpy()[0])
        self.ids = e.ids
        self.hand_points = [i for name,i in self.ids.items()
                            if name.startswith(('FF','MF','RF','LF','TH')) or name=='WR2_Link']
        self.load_reference(REFERENCE_PACK)
        self.base = self.ref[0].copy()
        self.radius = e.drive.radii
        self.kp = np.array([1.8 if name.startswith('WR') else .16 for name in self.names])
        self.kd = np.array([.045 if name.startswith('WR') else .006 for name in self.names])
        self.pairs = np.array([[self.names.index(name) if name else -1 for name in pair] for pair in e.drive.pairs])
        self.action_mm = 28.08
        e.servo_force_peak = 0.  # The exported model has no actuators, verified at construction.
        self.free_dof = e.coin_dof

    def refresh(self):
        e = self.env
        self.live_q = e.state.joint_q.numpy().reshape(e.n,-1)[:,e.qi]
        self.velocity = e.state.joint_qd.numpy().reshape(e.n,-1)[:,e.vi]
        twists = e.state.body_qd.numpy().reshape(e.n,e.nb,6)
        v = twists[:, e.coin]
        if getattr(self, 'observe_palm_twist', False):
            e.palm_relative_twist = coin_twist_in_palm(e.q, twists, self.local_centers_of_mass, e.palm, e.coin)
        rot = Rotation.from_quat(e.q[:,e.coin,3:])
        e.coin_velocity = np.column_stack((v[:,:3],rot.inv().apply(v[:,3:])))
        e.gravity_direction_palm = -Rotation.from_quat(e.q[:,e.palm,3:]).as_matrix()[:,2]

    def reset(self, seed, noise_mm=0., *, sample_offset=0, center_mm=None):
        e = self.env
        self.reset_seed = int(seed)
        rng = np.random.default_rng(seed)
        rng.random((sample_offset,3))
        offsets = rng.uniform(-1.,1.,(e.n,3))*np.broadcast_to(noise_mm,(e.n,))[:,None]
        offsets[:,2] *= .25
        if center_mm is not None:
            offsets += center_mm
        self.reset_offsets = offsets.copy()
        capture = getattr(self,'capture_opening_spools',False) or getattr(self,'capture_intact_spools',False)
        self.opening_spools=[] if capture and getattr(self,'landing_directory',None) is not None else None
        self.practice_spools=None
        posture=None
        if getattr(self,'opening_postures',None) is not None:
            posture=self.opening_postures.opening(e,self.opening_laps)
        e.reset(offsets,posture=posture)
        self.initialization_calls+=1
        self.frame, self.policy_frame = 0,None
        self.prev = np.zeros((e.n,38),np.float32) if posture is None else posture[2].copy()
        self.initial_poses = e.q.copy()
        e.load,e.negative,e.positive = (np.zeros((e.n,7)) for _ in range(3))
        e.coin_input_peak = 0.
        self.refresh()

    def step(self, action):
        self.step_spools(self.commands(action))

    def step_spools(self, commands, *, active_worlds=None, interval_strokes=None):
        e = self.env
        if active_worlds is not None:
            # Retired worlds are physically disjoint and receive their last command.
            frozen = self.prev.copy()
            frozen[active_worlds] = commands[active_worlds]
            commands = frozen
            if interval_strokes is not None:
                retired = np.ones(e.n,bool)
                retired[active_worlds] = False
                interval_strokes = interval_strokes.copy()
                interval_strokes[:,retired] = self.prev[retired]
        if interval_strokes is not None and (self.opening_spools is not None or self.practice_spools is not None):
            raise ValueError('Frame-only opening tapes cannot capture within-frame motor changes')
        rows = e.step(commands) if interval_strokes is None else e.step(commands,interval_strokes=interval_strokes)
        if getattr(self,'record_timed_strokes',False) and hasattr(self,'all_frames'):
            self.last_intervals = (np.broadcast_to(commands,(e.substeps//4,*commands.shape))
                                   if interval_strokes is None else interval_strokes)
        if self.opening_spools is not None:
            if getattr(self,'capture_intact_spools',False) or len(self.opening_spools)<366:self.opening_spools.append(commands.copy())
            else:self.opening_spools=None
        if self.practice_spools is not None:
            self.practice_spools.append(commands.copy())
        self.prev = commands.copy()
        self.frame = e.frame
        self.refresh()
        e.last_rows = rows
        e.load,e.negative,e.positive = (np.stack([r[k] for r in rows]) for k in ('loads','negative_N','positive_N'))
        e.s = np.zeros((e.n,1,41))
        e.s[:,0,:6] = [r['center_palm_mm']+r['axis_palm'] for r in rows]
        e.s[:,0,27:34] = [r['peak_window_N'] for r in rows]
        e.s[:,0,34:36] = [[r['max_overlap_mm'],r['min_height_mm']] for r in rows]
        m = [r['loop_measurement'] for r in rows]
        e.s[:,0,38:41] = [[x['indexward_lane'],x['palmar_depth_mm'],x['mcp_width_mm']] for x in m]
        e.bits = np.stack([np.column_stack((x['loaded_bits'],x['contact_bits'])) for x in m])[:,None]
        e.dx = np.array([x['indexward_step_delta_mm'] for x in m])[:,None]
        applied = e.control.joint_f.numpy().reshape(e.n,-1)
        e.coin_input_peak = max(e.coin_input_peak,float(abs(applied[:,self.free_dof:self.free_dof+6]).max()))
        if e.coin_input_peak:
            raise ValueError('The free disk received an actuator input')

    def forces(self):
        e = self.env
        tendon=e.control.joint_f if e.bearings is None else e.bearings.tendon
        return e.drive.tension.numpy(), tendon.numpy().reshape(e.n,-1)[:,e.vi]

    def snapshot(self, progress, w):
        """Copy a world for conditional training or lookahead, including Bowden memory."""
        e = self.env
        values = {k:getattr(e.state,k).numpy().reshape((e.n,-1))[w] for k in ('joint_q','joint_qd','body_q','body_qd')}
        for k in ('history','strokes','tension','passive','moment'):
            values[k] = getattr(e.drive,k).numpy()[w]
        for k in ('load','negative','positive','s','bits','dx'):
            values[k] = getattr(e,k)[w]
        for k,v in vars(progress).items():
            values['progress_'+k] = v[w:w+1]
        values.update(frame=self.frame,substeps=e.substeps,joint_names=self.names,previous=self.prev[w],world=w,
                      reset_offset_mm=self.reset_offsets[w],backend=self.backend,gravity_m_s2=e.gravity_m_s2,
                      ordered_contact_rows=e.ordered_contact_rows,ordered_limit_rows=e.ordered_limit_rows,
                      model_hash=hashlib.sha256(e.source.read_bytes()).hexdigest())
        if self.ccd_tolerance is not None:values['ccd_tolerance']=self.ccd_tolerance
        if getattr(self,'opening_postures',None) is not None:
            values['starting_grip_reference_lap']=self.opening_laps[w]
        if e.contact_yield is not None:
            values.update(contact_yield_N=e.contact_yield.thresholds[w], contact_payout_m=e.contact_yield.payout.numpy()[w])
        if progress.count[w]==2 and self.opening_spools is not None and len(self.opening_spools)==self.frame:
            values.update(opening_motor_m=np.stack([cmd[w] for cmd in self.opening_spools]),
                          cable_labels=e.drive.labels)
        if (getattr(self,'capture_intact_spools',False) and progress.count[w]>=3
                and self.opening_spools is not None and len(self.opening_spools)==self.frame):
            values.update(intact_motor_m=np.stack([cmd[w] for cmd in self.opening_spools]),
                    cable_labels=e.drive.labels,original_reset_seed=self.reset_seed)
        if self.practice_spools:
            values.update(conditional_motor_m=np.stack([cmd[w] for cmd in self.practice_spools]),
                          conditional_start_frame=self.frame-len(self.practice_spools),
                          conditional_source=str(self.practice_sources[w]),cable_labels=e.drive.labels)
        # Match np.load's scalar and vector types for in-memory planning copies too.
        return {k: np.asarray(v) for k, v in values.items()}

    def save_landing(self, progress, w, *, dwell=False, continuing_return=False):
        """Training-only state reached by the live free disk, including Bowden memory."""
        values = self.snapshot(progress, w)
        folder = self.landing_directory
        folder.mkdir(exist_ok=True,parents=True)
        kind='return_progress' if continuing_return else ('dwell' if dwell else 'events')
        values['sample_kind']='supported_return' if continuing_return else ('first_pair_dwell' if dwell else 'qualified_event')
        file = folder/f'{kind}_{progress.count[w]:02d}_seed_{self.reset_seed}_frame_{self.frame:04d}_world_{w:03d}.npz'
        temp = file.with_suffix('.tmp.npz')
        np.savez_compressed(temp,**values)
        temp.replace(file)

    def restore_rollin(self,frame,snap):
        e = self.env
        samples=snap if isinstance(snap,list) else [snap]
        if len(samples) not in (1,e.n):raise ValueError('Each world needs a measured incoming state')
        model_hash=hashlib.sha256(e.source.read_bytes()).hexdigest()
        for source in samples:
            if int(source.get('substeps',32))!=e.substeps:
                raise ValueError('Restore at the physics step rate that generated the contact history')
            if self.backend!='mujoco-warp' or source['backend'].item()!=self.backend or source['joint_names'].tolist()!=self.names:
                raise ValueError('Boundary needs the original GPU solver and joint layout')
            if 'model_hash' in source and source['model_hash'].item()!=model_hash:
                raise ValueError('Boundary belongs to a different source model')
            if not np.isclose(float(source.get('gravity_m_s2',9.81)),e.gravity_m_s2):
                raise ValueError('Restore the original physical gravity of the measured boundary')
        if not (e.solver.mj_model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_WARMSTART)):
            raise ValueError('This boundary format requires disabled acceleration warm-start')
        def copies(k):
            if len(samples)>1:return np.stack([s[k] for s in samples])
            v=samples[0][k]
            return np.broadcast_to(v,(e.n,*v.shape)).copy()
        for k in ('joint_q','joint_qd'):
            getattr(e.state,k).assign(copies(k).reshape(-1))
        e.solver.reset(e.state,flags=0)
        self.boundary_restore_calls+=1
        e.state.body_q.assign(copies('body_q').reshape(-1,7))
        e.state.body_qd.assign(copies('body_qd').reshape(-1,6))
        e.q = e.state.body_q.numpy().reshape(e.n,e.nb,7)
        for k in ('history','strokes','tension','passive','moment'):
            getattr(e.drive,k).assign(copies(k))
        if e.contact_yield is not None:
            restored = np.stack([source.get('contact_payout_m',np.zeros(38,np.float32)) for source in samples])
            thresholds = np.array([float(source.get('contact_yield_N',0.)) for source in samples])
            match = np.isclose(e.contact_yield.thresholds, np.broadcast_to(thresholds,(e.n,)))
            # When enabling a new controller at a practice boundary its motor payout starts at zero.
            e.contact_yield.payout.assign(np.where(match[:,None],np.broadcast_to(restored,(e.n,38)),0.).astype(np.float32))
        for k in ('load','negative','positive','s','bits','dx'):
            setattr(e,k,copies(k))
        self.prev = copies('previous')
        self.reset_offsets = copies('reset_offset_mm')
        self.opening_spools=None
        self.practice_spools=[] if getattr(self,'practice_sources',None) is not None else None
        self.frame = e.frame = int(frame)
        self.refresh()

    def record_all_worlds(self):
        """Keep the actual uninterrupted trajectories for a batched handoff search."""
        self.all_frames = []
        if self.env.bearings is not None:
            self.bearing_loads=[]
        if self.env.reel_damping is not None:
            self.measured_spools = []
        if self.env.contact_yield is not None or getattr(self,'record_timed_strokes',False):
            self.reel_intervals = []

    def record_actions(self, action, posture):
        if not hasattr(self,'all_frames'):
            return
        e = self.env
        tension,tau = self.forces()
        if e.bearings is not None:
            self.bearing_loads.append(e.bearings.passive.numpy())
        if e.reel_damping is not None:
            self.measured_spools.append(e.reel_damping.trace.numpy())
        if e.contact_yield is not None:
            self.reel_intervals.append(e.contact_yield.trace.numpy())
        elif getattr(self,'record_timed_strokes',False):
            self.reel_intervals.append(self.last_intervals)
        self.all_frames.append((e.q.copy(),self.prev.copy(),tension,tau,e.drive.passive.numpy(),
            e.drive.moment.numpy(),e.load.copy(),self.live_q.copy(),self.velocity.copy(),action.copy(),posture.copy()))

    def recorded_drive(self,w):
        e = self.env
        return e.drive.passive.numpy()[w],e.drive.moment.numpy()[w]
