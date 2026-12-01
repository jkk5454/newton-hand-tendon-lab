"""Render both sides of a measured, uninterrupted Flex2 coin loop using OVStage and OVRTX."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import warp as wp

from render_coin_validation import Graphics, create_viewer, locate_font, replay_model
from coin_roll_replay import export_newton


EVENTS = {
    'local_FF_MF': '食中夹连续稳定七帧',
    'initial_FF_MF': '食指、中指竖夹',
    'out_MF_RF': '中指、无名指接稳',
    'out_RF_LF': '无名指、小指接稳',
    'thumb_pickup': '拇指接币',
    'little_release': '小指松开',
    'palmar_carry': '拇指沿掌侧回送',
    'index_receives': '食指从拇指接币',
    'return_FF_MF': '回到食指、中指竖夹',
}


def recorded_link(name, leaf):
    return name.rsplit('/',1)[-1] == leaf or name.endswith('_'+leaf)


def winch_frames(directory):
    from coin_winch_task import ROOT, contact_scene
    meta=json.loads((directory/'evaluation.json').read_text())
    if {'target_N','first_frame','release_flexor'} <= meta.get('case',{}).keys():
        meta.setdefault('controller','native_extensor_takeup')
    if 'backend' not in meta:
        for experiment in (directory, directory.parent):
            protocol=experiment/'protocol.json'
            if protocol.exists() and json.loads(protocol.read_text()).get('physics',{}).get('solver')=='SolverXPBD':
                meta['backend']='xpbd'
                break
    if 'gravity_m_s2' in meta:
        meta['gravity']=meta['gravity_m_s2']
    scene=json.loads((ROOT/'assets/coin_vertical_pinch_ff_mf.json').read_text())
    labels=scene['body_labels']
    with np.load(directory/'rollout.npz') as archive:
        measured=archive['body_labels'].tolist()
        poses=np.concatenate((archive['initial_body_q'][None],archive['body_q']))
        tension=archive['tendon_N'].max(axis=1)
        base=next((i for i,label in enumerate(measured) if recorded_link(label,'base_Link')),None)
        base_position=poses[0,base,:3] if base is not None else None
    hidden=[label for label in labels if label.endswith('_forearm_winch')]
    target=[i for i,label in enumerate(labels) if label not in hidden]
    def find(label):
        leaf=label.split('/')[-1]
        matches=[i for i,s in enumerate(measured) if s==label or recorded_link(s,leaf)]
        if len(matches)!=1:raise ValueError(f'Ambiguous recorded body {label}')
        return matches[0]
    source=[find(labels[i]) for i in target]
    coin=next(i for i,s in enumerate(labels) if s.endswith('training_coin'))
    ring_tip=next((i for i,label in enumerate(measured) if recorded_link(label,'RF1_tip')),None)
    signed_tip_mm=None
    if ring_tip is not None:
        wrist=next(i for i,label in enumerate(measured) if recorded_link(label,'WR2_Link'))
        delta=poses[:,find(labels[coin]),:3]-poses[:,ring_tip,:3]
        signed_tip_mm=1000.*Rotation.from_quat(poses[:,wrist,3:]).inv().apply(delta)[:,0]
    frames=[]
    for i,pose in enumerate(poses):
        body=np.array(scene['frames'][0]['body_q'])
        body[target]=pose[source]
        frames.append(dict(body_q=body,coin_pose=body[coin],t=i/30))
    return dict(fps=30,frames=frames,body_labels=labels,hidden_bodies=hidden,
                settings=contact_scene()['settings'],tension=tension,base_position=base_position,
                signed_ring_tip_mm=signed_tip_mm),meta


def coin_view(poses,labels,coin,base_position=None):
    """Choose one stationary viewing direction using disk normals and finger occlusion over the clip."""
    names=[s.split('/')[-1] for s in labels]
    q=poses[:,coin]
    rot=Rotation.from_quat(q[:,3:])
    normal=rot.apply([0.,0.,1.])
    right,up=rot.apply([.008,0.,0.]),rot.apply([0.,.008,0.])
    samples=np.stack([q[:,:3],q[:,:3]+right,q[:,:3]-right,q[:,:3]+up,q[:,:3]-up],axis=1)
    bones=[]
    for digit in ('FF','MF','RF','LF','TH'):
        ids=[names.index(name) for name in (digit+'3_Link',digit+'2_Link',digit+'1_Link',digit+'1_tip') if name in names]
        for a,b in zip(ids,ids[1:]):
            bones.extend((1-w)*poses[:,a,:3]+w*poses[:,b,:3] for w in (.1,.5,.9))
    if not bones:raise ValueError('The finger geometry is missing in the recorded scene')
    links=np.stack(bones,axis=1)
    occluders=bones.copy()
    radius=[.008]*len(bones)
    if base_position is not None and 'WR2_Link' in names:
        wrist=poses[:,names.index('WR2_Link'),:3]
        for u in np.linspace(.08,.94,12):
            occluders.append((1-u)*wrist+u*np.asarray(base_position))
            radius.append(.039)
        for digit in ('FF','MF','RF','LF'):
            joint=poses[:,names.index(digit+'3_Link'),:3]
            for u in np.linspace(.15,.95,7):
                occluders.append((1-u)*wrist+u*joint)
                radius.append(.014)
    rays=np.stack(occluders,axis=1)[:,None,:,:]-samples[:,:,None,:]
    squared=(rays*rays).sum(-1)
    best_score=-np.inf
    for i in range(96):
        z=(i+.5)/96*2.-1.
        xy=np.sqrt(1-z*z)
        direction=np.array([xy*np.cos(i*2.39996323),xy*np.sin(i*2.39996323),z])
        depth=rays@direction
        blocked=((depth>.003)&(depth<.42)&(squared-depth**2<np.square(radius))).any(-1)
        quality=(1-blocked.mean(1))*(.35+.65*abs(normal@direction))
        score=quality.mean()+.4*np.quantile(quality,.2)
        if score>best_score:best_score,best=score,direction
    near=np.linalg.norm(links-q[:,None,:3],axis=2)<.027
    return best,np.vstack((q[:,:3],links[near]))


def world_cameras(frames, labels, palm, fov, aspect, base_position=None,coin_closeup=False,closeup_through=None,closeup_from=0):
    """Fit two stationary cameras to the measured sweep in world coordinates."""
    poses = np.asarray([f['body_q'] for f in frames])
    basis = Rotation.from_quat(poses[0,palm,3:])
    hand = [i for i, name in enumerate(labels) if name.endswith(('_tip', '1_Link', 'WR2_Link'))]
    tips = [i for i, name in enumerate(labels) if name.endswith('_tip')]
    coins = [i for i, name in enumerate(labels) if name.endswith('training_coin')]
    held_positions = np.empty((0, 3))
    if coins:
        coin = poses[:, coins[0], :3]
        distance = np.linalg.norm(poses[:, hand, :3] - coin[:, None], axis=2).min(axis=1)
        # An already dropped disk can fly far beyond the hand. Fit the stationary
        # lens to the workspace where a finger or the palm can still reach it.
        held_positions = coin[distance <= .075]
    specs=[]
    for label,ids,offset in [('固定全景',hand,(.22,.85,1.2)),
                             ('固定侧视近景',tips or hand,(.35,-1.1,.45))]:
        points=np.vstack((poses[:,ids,:3].reshape(-1,3), held_positions))
        if label=='固定全景' and base_position is not None:
            points=np.vstack((points,base_position))
        direction=basis.apply(offset)
        padding=.025
        if coin_closeup and label=='固定侧视近景' and coins:
            closeup_poses=poses[closeup_from:None if closeup_through is None else closeup_through+1]
            direction,points=coin_view(closeup_poses,labels,coins[0],base_position)
            label,padding='固定币面近景',.014
            if closeup_through is not None:
                label='固定接币区'
        target=(points.min(axis=0)+points.max(axis=0))*.5
        direction/=np.linalg.norm(direction)
        right=np.cross([0.,0.,1.],direction); right/=np.linalg.norm(right)
        up=np.cross(direction,right)
        local=points-target
        tan=np.tan(np.deg2rad(fov/2))
        clearance=np.maximum((np.abs(local@right)+padding)/(tan*aspect),(np.abs(local@up)+padding)/tan)
        distance=np.max(local@direction+clearance)
        if label=='固定接币区' and not closeup_from:
            # Leave room for the wrist to swing past the stationary close-up lens.
            sweep=poses[:,hand,:3].reshape(-1,3)
            if base_position is not None:sweep=np.vstack((sweep,base_position))
            distance=max(distance,.155,float(((sweep-target)@direction).max())+.055)
        specs.append((label,target+direction*distance,target))
    return specs


def camera_measurements(directory, data, cameras, fps, playback_rate, start_frame=0, end_frame=None):
    """Measure the actual rig motion and the two camera extrinsics used for a winch video."""
    stop = None if end_frame is None else end_frame + 1
    frames=data["frames"][start_frame:stop]
    palm=next(i for i,name in enumerate(data["body_labels"]) if name.split("/")[-1]=="WR2_Link")
    with np.load(directory/"rollout.npz") as z:
        labels=z["body_labels"].tolist()
        poses=np.concatenate((z["initial_body_q"][None],z["body_q"]))[start_frame:stop]
        wrist_ranges = {}
        if "hand_joints" in z and "q_rad" in z and end_frame != 0:
            angles = np.rad2deg(z["q_rad"][max(start_frame-1,0):end_frame])
            for j, name in enumerate(z["hand_joints"].tolist()):
                if name in ("WR1", "WR2"):
                    wrist_ranges[name] = [float(angles[:, j].min()), float(angles[:, j].max())]
        bodies={}
        pi=next(i for i,name in enumerate(labels) if recorded_link(name,"WR2_Link"))
        palm_poses=poses[:,pi]
        rel_rotation=Rotation.from_quat(palm_poses[:,3:]).inv()
        for leaf in ("base_Link","WR1_Link","WR2_Link","Proximity_Sensor_Link","MF4_Link","FF3_Link","FF1_tip"):
            idx=next(i for i,name in enumerate(labels) if recorded_link(name,leaf))
            xyz=poses[:,idx,:3]
            rotation=Rotation.from_quat(poses[:,idx,3:])
            bodies[leaf]=dict(max_origin_displacement_mm=float(np.linalg.norm(xyz-xyz[0],axis=1).max()*1000),
                              max_orientation_deg=float(np.rad2deg((rotation[0].inv()*rotation).magnitude()).max()))
            local=rel_rotation.apply(xyz-palm_poses[:,:3])
            bodies[leaf]["initial_offset_in_palm_mm"]=(1000*local[0]).tolist()
            bodies[leaf]["max_origin_displacement_in_palm_mm"]=float(1000*np.linalg.norm(local-local[0],axis=1).max())
    def view(label,eyes,targets):
        eyes,targets=map(np.asarray,(eyes,targets))
        direction=targets-eyes
        direction/=np.linalg.norm(direction,axis=1)[:,None]
        turn=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(direction[0],direction),axis=1),direction@direction[0]))
        return dict(label=label,eye_m=eyes[0].tolist(),target_m=targets[0].tolist(),
                    max_eye_displacement_mm=float(np.linalg.norm(eyes-eyes[0],axis=1).max()*1000),
                    max_look_direction_change_deg=float(turn.max()))
    fixed=[view(label,[eye],[target]) for label,eye,target in cameras]
    origin=np.array([row["body_q"][palm] for row in frames])
    r=Rotation.from_quat(origin[:,3:])
    target=.63*np.array([row["coin_pose"][:3] for row in frames])+.37*(origin[:,:3]+r.apply([.12,0,0]))
    follow=[view(name,target+r.apply(offset),target) for name,offset in
            (("手背跟随",[.041,.063,.132]),("掌侧跟随",[.035,.080,-.137]))]
    return dict(bodies=bodies, wrist_joint_ranges_deg=wrist_ranges,
                fixed_world_cameras=fixed,follow_cameras_on_same_trajectory=follow,
                physics_frames=len(frames)-1,video_frames=len(frames)*int(1/playback_rate),fps=fps)

def render(directory, output, winch=False, playback_rate=.5, camera_mode='fixed', start_frame=0, end_frame=None,coin_closeup=False):
    rows = json.loads((directory / 'frames.json').read_text())
    receiver_samples={}
    little_gap_samples={}
    if winch:
        audit=json.loads((directory/'audit.json').read_text())
        data,meta=winch_frames(directory)
        ring_launch = meta.get('controller') in ('native_ring_launch','planning_candidate_full_forward_verification',
                                                  'native_receipt_tempo_probe','native_departure_rate_probe','supported_little_arrival_probe',
                                                  'native_extensor_takeup','ring_knuckle_pulse','middle_lateral_release')
        ring_catch = next((event for event in audit['events'] if event['event']=='out_MF_RF'), None)
        initial_grip = next((event['frame'] for event in audit['events'] if event['event']=='initial_FF_MF'), None)
        streak_file=directory/'first_transfer_streak.json'
        sampled_prefix=(meta.get('kind')=='sampled_original_start_before_ppo_update' and meta.get('recorded_prefix_assisted'))
        if (meta.get('kind')=='single-start winch action experiment' or sampled_prefix) and streak_file.is_file():
            receiver_samples={r['frame']:r for r in json.loads(streak_file.read_text())['frames']}
        probe_results=directory.parent/'results.json'
        if meta.get('controller')=='native_extensor_takeup':
            for row in rows:
                bits=np.asarray(row['loop_measurement']['loaded_bits'])
                little_gap_samples[row['frame']]=dict(little_gap_mm=row['little_gap_mm'],
                    shared_ticks=int(np.count_nonzero((bits&12)==12)))
        if meta.get('controller')=='supported_little_arrival_probe' and probe_results.is_file():
            measured=json.loads(probe_results.read_bytes())['series'][meta['recorded_world']]
            if len(measured)!=len(rows) or any(m['frame']!=r['frame'] or abs(m['little_N']-r['loads'][3])>1.e-6
                                              for m,r in zip(measured,rows)):
                raise ValueError('Little-finger telemetry and rendered trajectory must describe the same world and frames')
            little_gap_samples={m['frame']:m for m in measured}
    else:
        audit = json.loads((directory / 'loop_audit.json').read_text())
        if audit['certified_loops'] < 1:
            raise ValueError('A physically verified full loop is required')
        export_newton(directory)
        data = json.loads((directory / 'ovrtx_trajectory.json').read_text())
    frames = data['frames']
    if end_frame is None:
        end_frame = len(frames) - 1
    if not 0 <= start_frame <= end_frame < len(frames):
        raise ValueError("Frame range outside recorded episode")
    if len(frames) != len(rows) + 1:
        raise ValueError('Pose and force samples must describe the same episode')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.partial.mp4')
    graphics = Graphics(locate_font('NotoSansCJK-Regular.ttc'), locate_font('NotoSansCJK-Bold.ttc'))
    width, height = 704, 416
    with wp.ScopedDevice('cuda:0'):
        model = replay_model(SimpleNamespace(**data['settings']))
        if list(model.body_label) != data['body_labels']:
            raise ValueError('Renderer body order differs from the recorded hand')
        from newton import ShapeFlags
        hidden = {model.body_label.index(n) for n in data['hidden_bodies']}
        flags = model.shape_flags.numpy()
        for i, body in enumerate(model.shape_body.numpy()):
            if body in hidden:
                flags[i] &= ~int(ShapeFlags.VISIBLE)
        model.shape_flags.assign(flags)
        palm = next(i for i,name in enumerate(model.body_label) if name.split('/')[-1]=='WR2_Link')
        initial_wrist = np.asarray(frames[start_frame]['body_q'][palm])
        initial_palm_rotation = Rotation.from_quat(initial_wrist[3:]).inv()
        if winch and meta.get('controller')=='native_extensor_takeup':
            initial_hand=Rotation.from_quat(frames[0]['body_q'][palm][3:])
            initial_coin=Rotation.from_quat(frames[0]['coin_pose'][3:])
            receiver_face_column=int((initial_hand.inv()*initial_coin).apply([0,0,1])[1]>=0.)
        state = model.state()
        viewer, _ = create_viewer(SimpleNamespace(width=width,height=height,fps=data['fps'],viewer=False,rtx_environment='studio'))
        try:
            viewer.set_model(model)
            from pxr import Gf, UsdGeom, UsdLux

            fill = UsdLux.DistantLight.Define(viewer.stage, '/root/PalmFill')
            fill.GetIntensityAttr().Set(640.0)
            fill.GetAngleAttr().Set(12.0)
            UsdGeom.Xformable(fill.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(155., 20., 0.))
            viewer.show_joints = False
            viewer.camera.fov = 43.
            rotor_replay=(winch and meta.get('controller')=='matched_wrist_winch_probe' and
                          'reflected_inertia' in meta.get('physics',{}))
            moving_middle_ring=winch and meta.get('controller')=='moving_middle_ring'
            seated_middle_ring=winch and (meta.get('controller')=='seated_middle_ring' or moving_middle_ring)
            thumb_segment = winch and meta.get('controller')=='conditional_thumb_pickup'
            return_segment = winch and meta.get('controller')=='conditional_return_lookahead'
            acquisition = winch and meta.get('controller')=='conditional_local_grip'
            carry_probe = winch and meta.get('controller')=='native_thumb_carry_probe'
            index_probe = winch and meta.get('controller')=='native_index_intercept_from_carry'
            tension_probe = winch and meta.get('controller')=='native_measured_index_tension'
            projection = winch and meta.get('controller')=='native_palmar_action_projection'
            cradle = winch and (meta.get('controller')=='native_thumb_cradle_release' or carry_probe or index_probe or tension_probe)
            release_practice = winch and (cradle or projection or meta.get('controller')=='native_thumb_release_practice')
            release_prefix = release_practice and bool(meta['source'].get('release_prefix'))
            receiving_sample = release_prefix and meta.get('first_ppo_frame') is not None and any(
                v['event']=='palmar_carry' for v in meta['source']['prelude_events'])
            conditional = winch and (thumb_segment or return_segment or acquisition or release_practice or meta.get('controller')=='conditional_ring_little')
            closeup_through=(None if cradle or release_prefix else meta['prelude_frames']+2) if release_practice else None
            if receiving_sample:
                closeup_through=next((ev['frame'] for ev in audit['events'] if ev['event']=='index_receives'),None)
            closeup_from=0
            receipt_probe=winch and meta.get('controller') in ('receiver_distal_curl_probe','middle_release_angle_probe','loaded_wrist_brake_probe')
            failed_policy_receipt=winch and meta.get('controller')=='native_reference_residual_ppo' and ring_catch is None
            if (receipt_probe or failed_policy_receipt) and coin_closeup:
                contact=[row['frame'] for row in rows if row['loads'][2]>=.012 and row['loop_measurement']['palmar_depth_mm']<0.]
                if not contact and failed_policy_receipt:
                    contact=[row['frame'] for row in rows if row['loads'][1]>=.012 and row['loop_measurement']['palmar_depth_mm']<0.][-4:]
                if contact:
                    closeup_from=max(0,contact[0]-1)
                    closeup_through=contact[-1]
            if little_gap_samples and ring_catch and coin_closeup and end_frame>=ring_catch['frame']:
                closeup_from=ring_catch['frame']
                closeup_through=min(end_frame,len(rows))
            if winch and meta.get('controller') in ('native_offset_early_approach','matched_first_receipt_clock_probe') and ring_catch and coin_closeup and end_frame>=ring_catch['frame']:
                closeup_from=ring_catch['held_since']
                closeup_through=ring_catch['frame']
            cameras = world_cameras(frames, data['body_labels'], palm, viewer.camera.fov, width/height, data.get('base_position'),conditional or coin_closeup,closeup_through,closeup_from) if camera_mode in ('fixed', 'compare') else None
            events = iter(audit['events'])
            release_frame = next((v['frame'] for v in audit['events'] if v['event']=='little_release'),None) if release_practice else None
            due = next(events,None)
            current, loops, handoffs = '食指、中指起拍', 0, 0
            if conditional:current='从已接稳的中指、无名指夹持开始'
            if thumb_segment:current='从已接稳的无名指、小指夹持开始'
            if release_practice:current=f"参考第 {meta['source']['source_frame']} 帧的接币姿态"
            if return_segment:
                digits=('食指','中指','无名指','小指','拇指')
                loaded=[name for name,force in zip(digits,meta['initial_load_N'][:5],strict=True) if force>=.012]
                phase='掌侧搬运' if meta['start_count']==6 else '掌侧回送'
                current=phase+'起点 · '+('、'.join(loaded)+'承重' if loaded else '指面载荷低于阈值')
            if acquisition:current='从回夹前的记录姿态静止起步'
            with imageio.get_writer(tmp,fps=data['fps'],codec='libx264',quality=8,macro_block_size=1,
                                    pixelformat='yuv420p',ffmpeg_params=['-movflags','+faststart']) as writer:
                for i,frame in enumerate(frames[:end_frame+1]):
                    while due is not None and due['frame'] <= i:
                        current = EVENTS[due['event']]
                        loops += int(due['event']=='return_FF_MF')
                        handoffs += int(due['event'] in ('out_MF_RF','out_RF_LF'))
                        due = next(events,None)
                    if i < start_frame:
                        continue
                    poses = np.asarray(frame['body_q'],np.float32)
                    state.body_q.assign(poses)
                    views = cameras
                    if camera_mode != 'fixed':
                        basis = Rotation.from_quat(poses[palm,3:])
                        target = .63*np.asarray(frame['coin_pose'][:3])+.37*(poses[palm,:3]+basis.apply([.120,0,0]))
                        views=[(label,target+basis.apply(offset),target) for label,offset in
                               (('手背跟随',[.041,.063,.132]),('掌侧跟随',[.035,.080,-.137]))]
                        if camera_mode == 'compare':
                            views = (cameras[0], views[0])
                    canvas = Image.new('RGB',(1440,620),'#14202a')
                    draw = ImageDraw.Draw(canvas)
                    txt = lambda xy,value,size=20,color='#e3eaf1',bold=False: graphics.text(draw,xy,value,size,color,bold)
                    title = 'Flex2 手背翻币与掌侧回送'
                    if winch:
                        titles = {'training_demonstration':'Flex2 腱驱训练示范 · 手背翻币',
                                  'matched_wrist_winch_probe':'Flex2 腕腱减幅 · 中指向无名指送币',
                                  'native_reference_without_update':'Flex2 腱驱 · 首拍卷线参考对照',
                                  'native_reference_residual_ppo':'Flex2 腱驱 PPO · 实测首拍参考与闭环修正',
                                  'native_receiver_timing':'Flex2 腱驱 · 第一拍相对币面接触实测',
                                  'native_ring_launch':'Flex2 腱驱 · 无名指送币与小指迎接试验',
                                  'neighbor_tendon_transfer':'Flex2 腱驱 · 从中无夹向小指传递张力',
                                  'measured_donor_fold':'Flex2 腱驱 · 中指屈曲退让与无名指支撑',
                                  'contact_triggered_donor_grip':'Flex2 全腱驱 · 无小夹持与拇指交接试验',
                                  'receiver_pad_offset':'Flex2 全腱驱 · 接币指位置修正试验',
                                  'measured_gpu_continuation':'Flex2 卷线接续试验 · 手背翻币',
                                  'conditional_ring_little':'Flex2 第二拍分段验证 · 中无夹到无小夹',
                                  'conditional_thumb_pickup':'Flex2 掌侧接币分段实测 · 无小夹到拇指',
                                  'measured_path_screen':'Flex2 卷线反馈试验 · 手背翻币',
                                  'measured_spool_connection':'Flex2 腱驱卷线实测 · 连续手背翻币',
                                  'measured_pinch_to_thumb':'Flex2 腱驱卷线实测 · 手背翻转与拇指接币试验',
                                  'timed_thumb_intercept':'Flex2 腱驱 · 拇指提前到位试验',
                                  'measured_pickup_then_little_release':'Flex2 腱驱 · 从食中夹到拇指接币与松指试验',
                                  'measured_prefix_then_thumb_ppo':'Flex2 腱驱 · 示范开场与拇指托币 PPO',
                                  'measured_thumb_support_replay':'Flex2 腱驱 · 示范开场与托币卷线回放',
                                  'measured_thumb_release_trim':'Flex2 腱驱 · 拇指承重与小指提前释放试验',
                                  'conditional_return_lookahead':'Flex2 腱驱 · 掌侧回夹分段试验',
                                  'conditional_local_grip':'Flex2 腱驱 · 从给定姿态夹回硬币',
                                  'dorsal_tendon_lookahead_then_frozen_ppo':'Flex2 腱驱 · 手背卷线预测试验',
                                  'planned_tendon_replay':'Flex2 腱驱 PPO 与物理规划 · 独立执行回放',
                                  'planning_candidate_full_forward_verification':'Flex2 全腱驱 · 小指承接卷线动作复验',
                                  'native_receipt_tempo_probe':'Flex2 全腱驱 · 首拍卷线时序复验',
                                  'native_offset_receipt_ppo':'Flex2 全腱驱 · 偏移起点的首拍接币复演',
                                  'native_offset_early_approach':'Flex2 全腱驱 PPO · 从食中初夹翻到中无夹',
                                  'matched_first_receipt_clock_probe':'Flex2 全腱驱 · 同一起点的卷线时序复验',
                                  'native_measured_landing_intercept':'Flex2 全腱驱 · 小指提前接币的卷线对照',
                                  'native_offset_receipt_brake_control':'Flex2 全腱驱 · 偏移起点的腕部制动对照',
                                  'native_departure_rate_probe':'Flex2 全腱驱 · 第二拍卷线速度复验'}
                        title = titles.get(meta.get('controller'),'Flex2 腱驱 PPO · 手背翻币')
                        if meta.get('backend')=='xpbd' and meta.get('controller') not in ('matched_wrist_winch_probe','native_receiver_timing','seated_middle_ring','native_reference_without_update','native_reference_residual_ppo') and not any(e['event']=='out_MF_RF' for e in audit['events']):
                            title='Flex2 腱驱 PPO · XPBD 初夹与首拍试验'
                    if winch and meta.get('controller')=='distal_pivot_probe':
                        title='Flex2 全腱驱 · 中指远端屈伸与无名指接币试验'
                    if winch and meta.get('controller')=='receiver_distal_curl_probe':
                        title='Flex2 全腱驱 · 无名指收放腱时机与接币试验'
                    if winch and meta.get('controller')=='middle_release_angle_probe':
                        title='Flex2 全腱驱 · 中指屈曲与硬币翻转试验'
                    if winch and meta.get('controller')=='paired_middle_release_probe':
                        title='Flex2 全腱驱 · 延迟中指卸载的接币对照'
                    if winch and meta.get('controller')=='native_ring_preparation_probe':
                        title='Flex2 全腱驱 · 无名指提前接币的卷线试验'
                    if winch and meta.get('controller')=='supported_little_arrival_probe':
                        title='Flex2 全腱驱 · 指背上的小指接取试验'
                    if winch and meta.get('controller')=='native_extensor_takeup':
                        title='Flex2 全腱驱 · 小指伸腱提前收紧后的接币试验'
                    if winch and meta.get('controller')=='ring_knuckle_pulse':
                        title='Flex2 全腱驱 · 无名指掌指关节屈伸翻币试验'
                    if winch and meta.get('controller')=='middle_lateral_release':
                        title='Flex2 全腱驱 · 中指侧向松开与无名指支撑翻币试验'
                    if winch and meta.get('controller')=='loaded_wrist_brake_probe':
                        title='Flex2 全腱驱 · 无名指承重后腕腱减速试验'
                    if winch and sampled_prefix:
                        onset=meta['recorded_first_sampled_action_frame']
                        full_onset=onset
                        transport=meta.get('native_free_reels',{}).get('anticipatory_transport')
                        if transport:
                            world=meta['recorded_world']
                            full_onset=transport.get('full_policy_frame',meta['receipt_exploration_first_draw'])[world]
                            early=transport['first_frame'][world]
                            if early>0 and (onset<=0 or early<onset):onset=early
                        title=(f'Flex2 腱驱 · 实测开场，第 {onset} 帧起使用 PPO 动作' if onset>0
                               else 'Flex2 腱驱 · 实测开场')
                    if rotor_replay:title='Flex2 腱驱 · XPBD 转子惯量与接币试验'
                    if release_practice:title='Flex2 全腱驱 · 拇指接币后，小指如何松开'
                    if release_prefix:
                        title=('Flex2 全腱驱 · 小指松开后的掌侧回送'
                               if any(v['event']=='little_release' for v in meta['source']['prelude_events'])
                               else 'Flex2 全腱驱 · 拇指接稳后的松指与回送')
                    if cradle:title='Flex2 全腱驱 · 拇指上托与小指退让'
                    if carry_probe:title='Flex2 全腱驱 · 小指松开后的拇指承重'
                    if index_probe:title='Flex2 全腱驱 · 食指预屈与拇指掌侧送币'
                    if tension_probe:title='Flex2 掌侧回传 · 拇指托币，食指接币'
                    if projection:title='Flex2 全腱驱 · 用策略行程范围复演掌侧松指'
                    if winch and meta.get('controller')=='native_thumb_release_practice':
                        title='Flex2 腱驱 PPO · 掌侧接币训练采样'
                    if release_practice and meta.get('policy_kind')=='frozen_mean':
                        title='Flex2 腱驱 PPO · 冻结策略的掌侧回传'
                    if receiving_sample:
                        policy='冻结策略' if meta.get('policy_kind')=='frozen_mean' else '训练采样'
                        title=f"Flex2 掌侧回夹 · {policy} · 第 {meta['first_ppo_frame']} 帧起由 PPO 控制"
                    if seated_middle_ring:title='Flex2 腱驱 · 中指与无名指静态接币试验'
                    if moving_middle_ring:title=f"Flex2 腱驱 PPO · 从参考第 {meta['source_frame']} 帧接币"
                    txt((16,15),title,32,bold=True)
                    progress=(f'去程 {min(2,handoffs)}/2 拍' if winch and not loops else f'已完成 {loops} 圈')
                    if conditional:progress=f'本段 {handoffs}/1 拍'
                    if return_segment:progress='食中回夹通过' if loops else '食中回夹试验'
                    if acquisition:progress=f"连续夹稳 {rows[i-1]['local_grip_frames'] if i else 0} 帧"
                    if seated_middle_ring:progress=f"连续夹稳 {rows[i-1]['local_grip_frames'] if i else 0} 帧"
                    if thumb_segment:progress='拇指与供币指共同承重' if due is None else '供币与拇指接近'
                    if release_practice:progress='保持入场卷线' if i<=meta['prelude_frames'] else 'PPO 控制卷线'
                    if release_prefix:
                        release_in_prelude=any(event['event']=='little_release' for event in meta['source']['prelude_events'])
                        prefix_label='重演已验收的松指卷线' if release_in_prelude else '重演接币卷线'
                        progress=prefix_label if i<=meta['prelude_frames'] else 'PPO 控制卷线'
                    if cradle:progress='入场后实测' if i<=meta['prelude_frames'] else '腱驱松指试验'
                    if carry_probe:progress='保持接币卷线' if i<meta['feedback_start_frame'] else '拇指卷线反馈'
                    if index_probe:progress='接币与松指卷线' if i<meta['controls'][0] else '接收位置的腱驱反馈'
                    if tension_probe:progress='掌侧分段'
                    if projection:progress=f"卷线响应系数 {meta['response']:.1f}"
                    if release_practice and meta.get('first_ppo_frame'):
                        progress='实测接币起点' if i<meta['first_ppo_frame'] else 'PPO 逐帧控制卷线'
                    txt((1038,21),f'{frame["t"]:.2f} s   /   {progress}',24,'#98e2d3',True)
                    for panel,(label,position,target) in enumerate(views):
                        viewer.set_camera(wp.vec3(*position))
                        viewer.camera.look_at(wp.vec3(*target))
                        for _ in range(3 if i==start_frame else 1):
                            viewer.begin_frame(frame['t'])
                            viewer.log_state(state)
                            viewer.end_frame()
                        x=12+panel*(width+12)
                        canvas.paste(Image.fromarray(viewer.get_frame().numpy()[...,:3]),(x,66))
                        draw.rectangle((x+8,76,x+119,107),fill='#1a2936')
                        txt((x+15,80),label,18)
                    stage="已验收 · "+current if winch and audit["events"] and i>=audit["events"][0]["frame"] else current
                    if acquisition and i and audit['events'] and i>audit['events'][0]['frame'] and rows[i-1]['local_grip_frames']==0:
                        stage='硬币离开合格夹姿'
                    if winch and meta.get('controller')=='matched_wrist_winch_probe' and i and not handoffs:
                        if rows[i-1]['loads'][2] >= .012:
                            stage='无名指触币 · 中无夹未稳'
                    native_receiver = winch and (rotor_replay or receipt_probe or meta.get('controller')=='native_receiver_timing' or
                                                 (meta.get('backend')=='xpbd' and 'audited_events' in meta))
                    if native_receiver and i and not handoffs and audit['events'] and i>audit['events'][0]['frame']:
                        stage='第一拍进行中 · 中无夹尚未成立'
                        if max(rows[i-1]['loads'][:6]) < .004:
                            stage='手指与掌部均低于释放阈值'
                    if winch and (meta.get('native_free_reels') or little_gap_samples) and ring_catch and i>ring_catch['frame'] and current==EVENTS['out_MF_RF']:
                        bits=np.asarray(rows[i-1]['loop_measurement']['loaded_bits'])
                        stage='第二拍 · 本帧小指未承重' if not np.any(bits & 8) else '第二拍 · 小指承重，等待接稳'
                        if meta.get('controller')=='native_extensor_takeup' and np.any((bits&12)==12):
                            stage='第二拍 · 无名指与小指共同承重，等待对向夹稳'
                    if winch and audit['failure'] and i>=audit['failure']['frame']:
                        stage={'unsupported_coin_during_return':'回程中硬币失去支撑','outward_drop':'硬币脱落','coin_penetration':'穿透超限','outward_excluded_contact':'非目标部位接触',
                               'unverified_initial_index_middle_clamp':'初始夹持未成立'}.get(audit['failure']['reason'],'验收中止')
                    if winch and i == len(rows) and 'escaped' in meta and meta['escaped'][meta['recorded_world']]:
                        stage='已脱手 · 超出接币范围'
                    if seated_middle_ring:
                        stage='从接币姿态起步'
                        if moving_middle_ring and not meta['zero_initial_velocity']:stage='带入实测速度与腱状态'
                        if i:stage='两指对面承重已达标' if rows[i-1]['local_grip_frames']>=meta['required_hold_frames'] else '测量对向承重'
                    if release_practice and i>meta['prelude_frames'] and current==EVENTS['thumb_pickup']:
                        current_load=np.asarray(rows[i-1]['loop_measurement']['loaded_bits'])
                        if not np.any(current_load&16):
                            stage='拇指已卸载 · 小指释放尚未通过'
                        elif not np.all(current_load&16):
                            stage='拇指间歇承重 · 小指释放尚未通过'
                    if release_frame is not None and i>release_frame and not np.any(np.array(rows[i-1]['loop_measurement']['loaded_bits'])&16):
                        stage='小指已释放 · 拇指本帧无承重'
                    if receiving_sample and i and not np.any(np.asarray(rows[i-1]['loop_measurement']['loaded_bits'])&31):
                        stage='本帧五指均无承重'
                    txt((16,500),stage,26,'#ffe3a2',True)
                    forces = rows[i-1]['loads'][:5] if i else (meta['initial_load_N'][:5] if conditional else np.zeros(5))
                    for j,(label,force) in enumerate(zip(('食指','中指','无名指','小指','拇指'),forces,strict=True)):
                        value='待测' if release_practice and not i else f'{force:.3f} N'
                        txt((460+185*j,503),f'{label}  {value}',18)
                    if release_practice and i:
                        measurement=rows[i-1]['loop_measurement']
                        load=np.asarray(measurement['loaded_bits'])
                        touch=np.asarray(measurement['contact_bits'])
                        shared=np.count_nonzero(((load&16)!=0)&((load&12)!=0))
                        clear=np.count_nonzero(((load&16)!=0)&((touch&8)==0))
                        line=f'第 {i} 帧   ·   拇指与供币指共同承重 {shared}/{len(load)} 子步   ·   拇指承重且小指脱离 {clear}/{len(load)} 子步'
                        if tension_probe:
                            shared=np.count_nonzero((load&17)==17)
                            line=f'第 {i} 帧   ·   拇指与食指共同承重 {shared}/{len(load)} 子步   ·   拇指承重且小指脱离 {clear}/{len(load)} 子步'
                        if receiving_sample:
                            line=(f'第 {i} 帧   ·   拇指和食指同时承重 {np.sum((load&17)==17)}/{len(load)} 子步'
                                  f'   ·   食指和中指同时承重 {np.sum((load&3)==3)}/{len(load)} 子步')
                        if release_frame is not None and i>=release_frame:
                            travel=rows[i-1]['center_palm_mm'][1]-rows[release_frame-1]['center_palm_mm'][1]
                            line+=f'   ·   松指后向食指净位移 {travel:+.2f} mm'
                        txt((16,532),line,18,'#98e2d3')
                    elif i in receiver_samples:
                        row=receiver_samples[i]
                        hold=f"中无夹连续合格 {row['qualified_frames']}/7 帧" if not handoffs else '中无夹已验收'
                        contact_line=(f"第 {i} 帧   ·   币面翻转 {row['turn_from_initial_grip_deg']:.1f}°   ·   "
                                      f"横移 {row['ringward_mm']:.1f} mm   ·   对向夹力 {1000*row['opposed_N']:.1f} mN   ·   {hold}")
                        txt((16,532),contact_line,18,'#98e2d3')
                    elif winch and ring_launch and ring_catch and i>=ring_catch['frame']:
                        row=rows[i-1]
                        travel=ring_catch['center_palm_mm'][1]-row['center_palm_mm'][1]
                        clearance=-row['loop_measurement']['palmar_depth_mm']
                        contact_line=(f'中无夹接稳后 {(i-ring_catch["frame"])/30.:.2f} s    ·    '
                                      f'向小指位移 {travel:+.1f} mm    ·    币心高出指骨中心线 {clearance:+.1f} mm')
                        if i in little_gap_samples:
                            measured=little_gap_samples[i]
                            steps=len(row['loop_measurement']['loaded_bits'])
                            contact_line+=(f'    ·    小指与币表面间距 {measured["little_gap_mm"]:.1f} mm'
                                           f'    ·    无名指与小指共同承重 {measured["shared_ticks"]}/{steps} 子步')
                        txt((16,532),contact_line,18,'#98e2d3')
                    elif winch and i and handoffs==0 and 'released_opposed_face_counts' in rows[i-1].get('loop_measurement',{}):
                        measured=rows[i-1]['loop_measurement']
                        bits=np.asarray(measured['loaded_bits'])
                        desired=int(rows[0]['axis_palm'][1]<0)
                        correct=measured['released_opposed_face_counts'][0][desired]
                        contact_line=(f'第 {i} 帧   ·   中无共同承重 {np.count_nonzero((bits&6)==6)}/{len(bits)} 子步'
                                      f'   ·   食指已松、两指对侧承重 {correct}/{len(bits)} 子步'
                                      f'   ·   帧末手背净高 {-measured["palmar_depth_mm"]:.1f} mm')
                        txt((16,532),contact_line,18,'#98e2d3')
                    elif native_receiver and i and handoffs==0:
                        measured=rows[i-1]
                        pos,neg=measured['positive_N'],measured['negative_N']
                        left,right=(pos,neg) if rows[0]['axis_palm'][1]<0 else (neg,pos)
                        contact_line=f'第一拍目标币面载荷   ·   中指 {1000*left[1]:.1f} mN   ·   无名指 {1000*right[2]:.1f} mN   ·   每指门槛 12 mN'
                        bits=np.asarray(measured.get('loop_measurement',{}).get('loaded_bits',[]),dtype=np.int32)
                        if len(bits):
                            contact_line+=(f'    |    承重子步   中指 {np.count_nonzero(bits&2)}/{len(bits)}'
                                           f'   ·   无名指 {np.count_nonzero(bits&4)}/{len(bits)}')
                        txt((16,532),contact_line,18,'#98e2d3')
                    caption='Newton SolverMuJoCo CPU  ·  OVStage / OVRTX  ·  单次初始化  ·  重力 9.81 m/s²  ·  ½ 倍速'
                    if winch:
                        force=data['tension'][i-1] if i else (meta['initial_tension_N'] if conditional else 0.)
                        backend={'vbd':'Newton VBD','xpbd':'Newton XPBD','mujoco-warp':'Newton / MuJoCo Warp',
                                 'cpu':'Newton 导出模型 / MuJoCo CPU'}.get(meta['backend'],meta['backend'])
                        caption=f"38 路主动腱  ·  当前最大张力 {force:.2f} N  ·  {backend}  ·  OVRTX  ·  {meta['gravity']:g} m/s²  ·  ½ 倍速"
                        if release_practice and not i:caption=caption.replace(f'当前最大张力 {force:.2f} N','首帧张力待测')
                    if winch and sampled_prefix:
                        if i<onset or onset<=0:caption+='   ·   当前：实测开场'
                        elif full_onset<=0 or i<full_onset:caption+='   ·   当前：PPO 调整接币方向'
                        else:caption+='   ·   当前：PPO 控制卷线'
                    if winch and meta.get('controller')=='native_offset_early_approach' and initial_grip is not None:
                        caption += '   ·   实测卷线开场' if i<=initial_grip else '   ·   策略调节 8 组腱绳与收放时序'
                    if playback_rate == 1:
                        caption = caption.replace("½ 倍速", "实时速度 1×")
                    elif playback_rate != .5:
                        caption = caption.replace("½ 倍速", f"慢放 {playback_rate:g}×")
                    txt((16,559),caption,19,'#aabcc8')
                    if winch and camera_mode in ('fixed', 'compare'):
                        wrist_mm = 1000 * np.linalg.norm(poses[palm,:3] - initial_wrist[:3])
                        palm_deg = np.rad2deg((initial_palm_rotation * Rotation.from_quat(poses[palm,3:])).magnitude())
                        camera_label = '左侧镜头固定，右侧镜头跟随' if camera_mode == 'compare' else '镜头固定'
                        txt((16,587),f'相对首帧   ·   {camera_label}   ·   腕心位移 {wrist_mm:.1f} mm   ·   掌面转角 {palm_deg:.1f}°',19,'#98e2d3')
                        if initial_grip is not None and i>=initial_grip and handoffs==0 and data['signed_ring_tip_mm'] is not None:
                            normal=rows[i-1]['axis_palm']
                            start_normal=rows[initial_grip-1]['axis_palm']
                            angle=np.degrees(np.arccos(np.clip(np.dot(normal,start_normal),-1.,1.)))
                            along=data['signed_ring_tip_mm'][i]
                            side='以外' if along>0. else '以内'
                            txt((715,587),f'币面相对初夹 {angle:.1f}°   ·   沿掌长轴，币心在无名指尖{side} {abs(along):.1f} mm',18,'#ffe3a2')
                        elif meta.get('controller')=='native_extensor_takeup' and ring_catch and i>=ring_catch['frame']:
                            row=rows[i-1]
                            caught=rows[ring_catch['frame']-1]
                            turn=np.degrees(np.arccos(np.clip(np.dot(row['axis_palm'],caught['axis_palm']),-1.,1.)))
                            sample=row['loop_measurement']
                            opposed=sample['released_opposed_face_counts'][1][receiver_face_column]
                            txt((715,587),f'币面已转 {turn:.1f}° / 150°   ·   中指已松且无小对侧承重 {opposed}/{len(sample["loaded_bits"])} 子步',18,'#ffe3a2')
                        elif meta.get('controller') in ('native_offset_early_approach','matched_first_receipt_clock_probe') and ring_catch and i>=ring_catch['frame']:
                            force_mN=1000.*ring_catch['minimum_opposed_force_over_hold_N']
                            txt((715,587),f'首拍 {ring_catch["flip_deg"]:.1f}°   ·   横移 {ring_catch["index_to_little_travel_mm"]:.1f} mm   ·   夹稳期间最低对向力 {force_mN:.1f} mN',18,'#ffe3a2')
                    image=np.asarray(canvas)
                    for _ in range(round(1/playback_rate)):
                        writer.append_data(image)
        finally:
            viewer.close()
    tmp.replace(output)
    if winch:
        fixed = world_cameras(frames,data["body_labels"],palm,43.,width/height,data.get("base_position"),conditional or coin_closeup,closeup_through,closeup_from)
        report=camera_measurements(directory,data,fixed,data["fps"],playback_rate,start_frame,end_frame)
        report["rendered_camera_mode"]=camera_mode
        report["first_rendered_frame"]=start_frame
        report["last_rendered_frame"]=end_frame
        if closeup_from:
            report["fixed_receipt_fit_frames"]=[closeup_from,closeup_through]
        fixed_views, following = report["fixed_world_cameras"], report["follow_cameras_on_same_trajectory"]
        report["rendered_views"] = (fixed_views if camera_mode == "fixed" else following if camera_mode == "follow"
                                    else [fixed_views[0], following[0]])
        output.with_suffix(".camera.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--winch',action='store_true',help='Render the measured tendon-policy rollout, including any failed handoff')
    parser.add_argument("--playback-rate",type=float,choices=(.1,.2,.5,1.),default=.5)
    parser.add_argument('--camera',choices=('fixed','follow','compare'),default='fixed')
    parser.add_argument('--coin-closeup',action='store_true',help='Fit the second fixed camera to the coin and nearby fingers')
    parser.add_argument('--start-frame',type=int,default=0,help='Show the measured episode starting at this frame, retaining its original clock and cameras')
    parser.add_argument('--end-frame',type=int,help='Last measured frame to include, inclusive')
    args=parser.parse_args()
    render(args.directory,args.output,args.winch,args.playback_rate,args.camera,args.start_frame,args.end_frame,args.coin_closeup)
