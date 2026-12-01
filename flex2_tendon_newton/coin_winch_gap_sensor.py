"""Closest dorsal phalanx-to-coin clearance and approach speed, sampled without applying a force."""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from newton import GeoType, ShapeFlags
from newton._src.geometry.simplex_solver import create_solve_closest_distance
from newton._src.geometry.support_function import GenericShapeData,SupportMapDataProvider,pack_mesh_ptr,support_map


@wp.func
def point_velocity(body: int, point: wp.vec3, poses: wp.array[wp.transform],
                   velocity: wp.array[wp.spatial_vector], com: wp.array[wp.vec3]):
    offset=point-wp.transform_point(poses[body],com[body])
    return wp.spatial_top(velocity[body])+wp.cross(wp.spatial_bottom(velocity[body]),offset)


@wp.func
def phalanx_coin_distance(xa: wp.transform, xb: wp.transform, hand_scale: wp.vec3,
                          coin_scale: wp.vec3, hand_mesh: wp.uint64):
    relative=wp.transform_multiply(wp.transform_inverse(xa),xb)
    hand=GenericShapeData()
    hand.shape_type=int(GeoType.CONVEX_MESH)
    hand.scale=hand_scale
    hand.auxiliary=pack_mesh_ptr(hand_mesh)
    coin=GenericShapeData()
    coin.shape_type=int(GeoType.CYLINDER)
    coin.scale=coin_scale
    separated,pa,pb,normal,distance=wp.static(create_solve_closest_distance(support_map).core)(
        hand,coin,wp.transform_get_rotation(relative),wp.transform_get_translation(relative),0.,SupportMapDataProvider())
    return separated,pa,pb,normal,distance


@wp.kernel
def query_gaps(pairs: wp.array2d[int], shape_body: wp.array[int], local: wp.array[wp.transform],
               scale: wp.array[wp.vec3], source: wp.array[wp.uint64], poses: wp.array[wp.transform],
               velocity: wp.array[wp.spatial_vector], com: wp.array[wp.vec3], result: wp.array2d[wp.vec2],
               witness: wp.array3d[wp.vec3]):
    world,link=wp.tid()
    a,b=pairs[world,link],pairs[world,pairs.shape[1]-1]
    ba,bb=shape_body[a],shape_body[b]
    xa=wp.transform_multiply(poses[ba],local[a])
    xb=wp.transform_multiply(poses[bb],local[b])
    separated,pa,pb,normal,distance=phalanx_coin_distance(xa,xb,scale[a],scale[b],source[a])
    closing=float(0.)
    if separated:
        va=point_velocity(ba,wp.transform_point(xa,pa),poses,velocity,com)
        vb=point_velocity(bb,wp.transform_point(xa,pb),poses,velocity,com)
        closing=wp.dot(va-vb,wp.transform_vector(xa,normal))
    result[world,link]=wp.vec2(distance if separated else 0.,closing)
    witness[world,link,0]=wp.transform_point(xa,pa)
    witness[world,link,1]=wp.transform_vector(xa,normal)


class DorsalGapSensor:
    digits=('FF','MF','RF','LF')

    def __init__(self,model,worlds,*,digits=None):
        self.model=model
        if digits is not None:self.digits=tuple(digits)
        bodies=model.shape_body.numpy()
        kind=model.shape_type.numpy()
        body_count=model.body_count//worlds
        labels=[s.rsplit('/',1)[-1] for s in model.body_label[:body_count]]
        names=[d+n+'_Link' for d in self.digits for n in ('3','2','1')]+['training_coin']
        pairs=[]
        for w in range(worlds):
            ids=[]
            for name in names:
                choices=np.flatnonzero(bodies==w*body_count+labels.index(name))
                types=(int(GeoType.CYLINDER),) if name=='training_coin' else (int(GeoType.MESH),int(GeoType.CONVEX_MESH))
                ids.append(next(int(i) for i in choices if kind[i] in types))
            pairs.append(ids)
        self.pairs=wp.array(np.array(pairs,np.int32),dtype=int,device=model.device)
        self.result=wp.zeros((worlds,3*len(self.digits)),dtype=wp.vec2,device=model.device)
        self.witness=wp.zeros((worlds,3*len(self.digits),2),dtype=wp.vec3,device=model.device)

    def links(self,poses,velocities):
        m=self.model
        wp.launch(query_gaps,dim=self.result.shape,device=m.device,inputs=[self.pairs,m.shape_body,m.shape_transform,
                  m.shape_scale,m.shape_source_ptr,poses,velocities,m.body_com,self.result,self.witness])
        return self.result.numpy().reshape(-1,len(self.digits),3,2)

    def readings(self,poses,velocities):
        links=self.links(poses,velocities)
        which=links[:,:,:,0].argmin(2)
        return np.take_along_axis(links,which[:,:,None,None],axis=2)[:,:,0,:]


class PalmHullSensor:
    """Minimum distance between the actual WR2 collision hulls and the free disk."""

    def __init__(self, model, worlds):
        self.model = model
        body = model.shape_body.numpy()
        kind = model.shape_type.numpy()
        collidable = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        body_count = model.body_count // worlds
        names = [s.rsplit('/', 1)[-1] for s in model.body_label[:body_count]]
        ids = []
        for world in range(worlds):
            palm = np.flatnonzero((body == world*body_count + names.index('WR2_Link')) & collidable)
            disk = np.flatnonzero((body == world*body_count + names.index('training_coin')) & collidable)
            if (not len(palm) or not np.isin(kind[palm], [int(GeoType.MESH),int(GeoType.CONVEX_MESH)]).all()
                    or len(disk) != 1 or kind[disk[0]] != int(GeoType.CYLINDER)):
                raise ValueError('Palm sensing needs collidable WR2 hulls and one coin cylinder')
            ids.append([*palm, disk[0]])
        self.pairs = wp.array(np.asarray(ids,np.int32),dtype=int,device=model.device)
        shape = (worlds,len(ids[0])-1)
        self.result = wp.zeros(shape,dtype=wp.vec2,device=model.device)
        self.witness = wp.zeros((*shape,2),dtype=wp.vec3,device=model.device)
        self.sample = None
        self.gap = np.zeros(worlds)
        self.closing = np.zeros(worlds)
        self.peak = np.zeros(worlds)
        self.pass_number = np.full(worlds,-1,int)
        self.total_cost = np.zeros(worlds)
        self.near_frames = np.zeros(worlds,int)

    def read(self, task):
        key = (task.initialization_calls,task.frame)
        if key == self.sample:
            return
        e = task.env
        m = self.model
        wp.launch(query_gaps,dim=self.result.shape,device=m.device,inputs=[self.pairs,m.shape_body,m.shape_transform,
                  m.shape_scale,m.shape_source_ptr,e.state.body_q,e.state.body_qd,m.body_com,self.result,self.witness])
        new_gap = self.result.numpy()[:,:,0].min(axis=1)
        if self.sample == (key[0],key[1]-1):
            self.closing = (self.gap-new_gap)/(e.substeps*e.dt)
        else:
            self.closing.fill(0.)
        if self.sample is None or self.sample[0] != key[0]:
            self.peak.fill(0.)
            self.pass_number.fill(-1)
            self.total_cost.fill(0.)
            self.near_frames.fill(0)
        self.gap = new_gap
        self.sample = key

    def features(self, task, stages):
        self.read(task)
        return np.column_stack((self.gap/.020,self.closing/.15))*np.isin(stages,(1,2))[:,None]

    def charge(self, count, stage, alive):
        # Charge a new maximum risk once per outward pass. The palm is part of the
        # intended return route, so those stages accrue no clearance cost.
        pass_number = np.maximum(count-1,0)//7
        self.peak[self.pass_number != pass_number] = 0.
        self.pass_number[:] = pass_number
        projected = self.gap-(2./30.)*np.maximum(self.closing,0.)
        risk = np.clip((.004-projected)/.012,0.,1.)
        eligible = alive & np.isin(stage,(1,2))
        rise = np.maximum(risk-self.peak,0.)*eligible
        self.peak += rise
        self.near_frames += eligible & (risk>0.)
        self.total_cost += 2.*rise
        return 2.*rise


class ProximalCatch:
    """Yield the receiving proximal phalanx through its two MCP tendon pairs on approach."""
    def __init__(self,t,gains):
        e=t.env
        self.gains=np.broadcast_to(np.asarray(gains,float),(e.n,)).copy()
        self.sensor=DorsalGapSensor(e.model,e.n)
        joints=np.array([[e.joints[d+s] for s in ('4','3')] for d in ('RF','LF')])
        self.bodies=e.model.joint_child.numpy()[joints]
        xc=e.model.joint_X_c.numpy()[joints]
        self.origins=xc[:,:,:3]
        axis=e.model.joint_axis.numpy()[e.model.joint_qd_start.numpy()[joints]]
        self.axes=Rotation.from_quat(xc[:,:,3:].reshape(-1,4)).apply(axis.reshape(-1,3)).reshape(2,2,3)
        self.pairs=np.array([[e.drive.pairs.index((d+s,None)) for s in ('4','3')] for d in ('RF','LF')])

    @staticmethod
    def yield_angles(normals,points,axes,origins,retreat):
        jac=np.einsum('wij,wj->wi',np.cross(axes,points[:,None]-origins),normals)
        return -retreat[:,None]*jac/(np.sum(jac**2,axis=1,keepdims=True)+.008**2)

    def reset(self,t):
        self.applied=np.zeros((t.env.n,19))
        self.distance=np.full(t.env.n,np.nan)
        self.speed=np.zeros(t.env.n)
        self.count=np.full(t.env.n,-1)
        self.changes=np.zeros(t.env.n,int)
        self.first_frame=np.full(t.env.n,-1)
        self.peak_mm=np.zeros(t.env.n)

    def apply(self,t,p,commands,live):
        active=live & np.isin(p.stage,[1,2])
        if not (active.any() or self.applied.any()):return commands
        desired=np.zeros_like(self.applied)
        if active.any():
            e=t.env
            rows=np.flatnonzero(active)
            which=p.stage[rows]-1
            links=self.sensor.links(e.state.body_q,e.state.body_qd)
            readings=links[rows,2+which]
            nearest=readings[:,:,0].argmin(1)
            rr=np.arange(len(rows))
            gap,closing=readings[rr,nearest].T
            steady=(self.count[rows]==p.count[rows]) & np.isfinite(self.distance[rows])
            approach=np.maximum(0.,np.maximum(closing,np.where(steady,30*(self.distance[rows]-gap),0.)))
            acceleration=np.where(steady,np.clip(30*(approach-self.speed[rows]),0.,12.),0.)
            horizon=.08
            travel=approach*horizon+.5*acceleration*horizon**2
            unloaded=e.load[rows,2+which]<.03
            retreat=np.where(unloaded & (gap>1.e-6) & (gap<.025),
                            np.clip(travel-gap,0.,.004),0.)
            self.distance[rows],self.speed[rows],self.count[rows]=gap,approach,p.count[rows]
            points,normals=self.sensor.witness.numpy()[rows,3*(2+which)+nearest].transpose(1,0,2)
            bodies=e.q[rows[:,None],self.bodies[which]]
            rot=Rotation.from_quat(bodies[:,:,3:].reshape(-1,4))
            origins=bodies[:,:,:3]+rot.apply(self.origins[which].reshape(-1,3)).reshape(-1,2,3)
            axes=rot.apply(self.axes[which].reshape(-1,3)).reshape(-1,2,3)
            angles=self.yield_angles(normals,points,axes,origins,retreat)
            pairs=self.pairs[which]
            desired[rows[:,None],pairs]=np.clip(self.gains[rows,None]*angles*t.radius[pairs],-.004,.004)
        self.applied[live]+=np.clip(desired[live]-self.applied[live],-.0015,.0015)
        out=np.clip(commands+np.stack((self.applied,-self.applied),axis=2).reshape(commands.shape),
                    -t.env.drive.params.max_travel,t.env.drive.params.max_travel)
        magnitude=1000*abs(out-commands).max(1)
        self.peak_mm=np.maximum(self.peak_mm,np.where(live,magnitude,0.))
        altered=live & (magnitude>.001)
        self.first_frame[(self.first_frame<0)&altered]=t.frame
        self.changes+=altered
        return out
