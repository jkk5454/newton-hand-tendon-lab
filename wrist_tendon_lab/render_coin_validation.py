"""Create an OVRTX replay of measured Flex2 coin-validation episodes."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import warp as wp

from compose_principle import Graphics, locate_font

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'flex2_tendon_newton'))
os.environ.setdefault('PYGLET_HEADLESS','true')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')

from coin_validation import GRAVITY, OUT, ROLL_START, configuration, make_coin
from model import build
from rtx_backend import create_viewer


SIZE = (688,400)
BG, INK, MUTED = '#111c25', '#eaf5f7', '#aec1ce'
TEAL, GOLD = '#74e0d9', '#ffd58e'
DIGIT_NAMES = {'FF': '食指', 'MF': '中指', 'RF': '无名指', 'LF': '小指'}


def replay_model(settings):
    args = configuration(settings)
    dorsal = getattr(settings,'side','palm')=='dorsal'
    model,*_ = build(args,add_grasp_object=lambda b,c:make_coin(b,c,settings.thickness_mm/1000,
        settings.resolution,settings.contact_model=='backed',dorsal,getattr(settings,'coin_contact_ke',2e6)))
    flags = model.shape_flags.numpy()
    from newton import ShapeFlags
    for i,label in enumerate(model.shape_label):
        if 'Tacta_' in label:
            flags[i] &= ~int(ShapeFlags.VISIBLE)
    model.shape_flags.assign(flags)
    return model


def render_record(data,model,state,viewer,video,graphics):
    settings = SimpleNamespace(**data['settings'])
    gravity_m_s2 = data.get('gravity_m_s2', getattr(settings, 'gravity_m_s2', GRAVITY))
    dorsal = getattr(settings,'side','palm')=='dorsal'
    hand_back = getattr(settings,'start_on','fingers')=='hand-back'
    vertical_pinch = getattr(settings,'start_on','fingers')=='vertical-pinch'
    stabilization = getattr(settings,'stabilization',None)
    adjacent_transfer = getattr(settings,'adjacent_transfer',False)
    coin_bridge = getattr(settings,'coin_bridge',False)
    four_finger = getattr(settings,'coin_four_finger',False)
    final_probe = getattr(settings,'probe_only',False) and four_finger
    catch_drill = getattr(settings,'catch_stabilization',False)
    full_cycle = getattr(settings,'full_cycle_ppo',False)
    two_handoffs = getattr(settings,'two_handoff_ppo',False)
    branch = data.get('branch_from')
    averaged_pinch = vertical_pinch and getattr(settings,'pinch_average_load',False)
    knuckle = getattr(settings,'knuckle_roll',False)
    pair = settings.pair.split('-')
    if getattr(settings,'reverse',False):
        pair.reverse()
    donor,receiver = (DIGIT_NAMES[digit] for digit in pair)
    if list(model.body_label)!=data['body_labels']:
        raise ValueError('The recording was made with a different rigid-body layout')
    center = np.asarray(data['frames'][0]['coin_pose'][:3])
    catch_closeup = final_probe and 'little_flexor_payout_mm' in data['frames'][0]
    if catch_closeup:
        location = center + np.array([-.089,.086,.100])
        target = center + np.array([.005,.018,-.006])
    elif coin_bridge or full_cycle:
        location = center + np.array([-.090,-.169,.124])
        target = center + np.array([.032,.015,-.006])
    elif vertical_pinch:
        location = center + np.array([-.110,-.172,.095])
        target = center + np.array([.037,.007,-.006])
    elif knuckle:
        location = center + np.array([-.070,-.155,.155])
        target = center + np.array([.020,.007,-.008])
    elif hand_back:
        location = center + np.array([-.055,-.210,.160])
        target = center + np.array([.016,-.006,-.060])
    else:
        location = center + np.array([-.055,-.198,.145])
        target = center + np.array([.072,-.008,-.013])
    viewer.set_camera(wp.vec3(*location))
    viewer.camera.look_at(wp.vec3(*target))
    viewer.camera.fov = 48. if hand_back else 46.
    viewer.show_joints = False
    palm_index = next(i for i,label in enumerate(data['body_labels']) if label.endswith('/WR2_Link'))
    start_palm = np.asarray(data['frames'][0]['body_q'][palm_index])
    inverse = Rotation.from_quat(start_palm[3:]).inv()
    targets = np.asarray(data['support_centers'])
    direction = np.sign(inverse.apply(targets[1]-targets[0])[1])
    start_y = inverse.apply(center-start_palm[:3])[1]
    if coin_bridge:
        start_axis = (inverse*Rotation.from_quat(data['frames'][0]['coin_pose'][3:])).apply((0,0,1))
    motion_reference = None
    if dorsal and (settings.handoff or knuckle) and not adjacent_transfer:
        motion_start = ROLL_START if knuckle else .65
        motion_reference = next(row for row in reversed(data['frames']) if row['t']<=motion_start)
    if knuckle:
        ref_palm = Rotation.from_quat(motion_reference['body_q'][palm_index][3:])
        ref_coin = Rotation.from_quat(motion_reference['coin_pose'][3:])
        ref_axis = (ref_palm.inv()*ref_coin).apply((0,0,1))
    frames = data['frames']
    if two_handoffs and data['summary']['milestone_frames'][2]:
        frames = frames[:data['summary']['milestone_frames'][2]+1]
    failure_s = data.get('summary',{}).get('first_failure_s') if coin_bridge else None
    if failure_s is not None:
        frames = [row for row in frames if row['t']<=failure_s+.20]
    if vertical_pinch and not (coin_bridge or full_cycle):
        clasp = next((i for i,row in enumerate(frames) if row['phase']=='pinch' and abs(row['face_normal_z'])<.26
                      and min(row['group_load_N'][digit] for digit in pair)>.012),0)
        frames = frames[clasp:]
    flat_since = None
    clamp_since = None
    pose_since = None
    crossed_ring = False
    last_axis, last_y = start_axis if coin_bridge else None, start_y
    final_axis = None
    final_y = start_y
    for i,row in enumerate(frames):
        route_pair = row.get('route_pair') if getattr(settings,'continuous_route',False) else None
        display_pair = route_pair or (('MF','RF') if final_probe else pair)
        final_pair = four_finger and route_pair==['RF','LF']
        palm_pose = np.asarray(row['body_q'][palm_index])
        coin_pose = np.asarray(row['coin_pose'])
        inverse = Rotation.from_quat(palm_pose[3:]).inv()
        current_y = inverse.apply(coin_pose[:3]-palm_pose[:3])[1]
        lateral = direction*(current_y-start_y)*1000
        axis = inverse.apply(Rotation.from_quat(coin_pose[3:]).apply((0,0,1)))
        if final_pair and final_axis is None:
            final_axis,final_y = last_axis,last_y
            clamp_since = None
        last_axis,last_y = axis,current_y
        roll = np.degrees(np.arctan2(direction*axis[1],axis[2] if dorsal else -axis[2]))
        state.body_q.assign(np.asarray(row['body_q'],dtype=np.float32))
        for _ in range(5 if i==0 else 1):
            viewer.begin_frame(row['t'])
            viewer.log_state(state)
            viewer.end_frame()
        image = Image.new('RGB',(1280,720),BG)
        frame = Image.fromarray(viewer.get_frame().numpy()[...,:3]).resize((832,484),Image.Resampling.LANCZOS)
        image.paste(frame,(34,133))
        draw = ImageDraw.Draw(image)
        if full_cycle:
            label = '四指翻币 · '+{'progress':'进度奖励 PPO','milestones':'里程碑奖励 PPO'}.get(getattr(settings,'cycle_reward',None),'全程 PPO')
            if two_handoffs:
                label = '食指到小指 · 连续两拍 PPO'
            if branch:
                source = branch['source']
                label = ('独立示例中途起步' if source.startswith('isolated_receiver')
                         else '接币途中起步' if source.startswith(('approach_', 'feedback_replay')) else '首拍接稳后起步')+' · 小指夹持'
        elif four_finger:
            label = '无名指到小指 · 分段试验' if final_probe else '连续指间翻币 · 食指到小指'
            if getattr(settings,'relay',None) and not final_probe:
                label = '四指连续翻币试验 · 食指到小指'
            if getattr(settings,'low_entry',None):
                action = {'support':'延迟松指并托币','reach':'小指提前绕边','both':'托币与提前绕边'}[settings.low_entry]
                label = ('低位分段 · ' if final_probe else '四指连续翻币 · ')+action
            if catch_drill:
                label = '接币制动 · '+('PPO 策略' if settings.catch_ppo else '固定反馈')
            elif getattr(settings,'catch_ppo',False):
                label = '四指连续翻币 · PPO 接币制动'
        elif coin_bridge:
            label = ('PPO 接币 · 食指与中指 → 中指与无名指' if getattr(settings,'first_handoff_ppo',False)
                     else '指间翻币 · 食指与中指 → 中指与无名指')
        elif stabilization:
            label = f'中指稳币 · {stabilization}'
        elif route_pair:
            a,b = (DIGIT_NAMES[digit] for digit in route_pair)
            label = f'连续指背翻币 · {a}到{b}'
        elif vertical_pinch:
            label = f'竖直夹币到指背 · {donor}到{receiver}'
        elif knuckle:
            label = f'近节指背翻币 · {donor}到{receiver}'
        elif hand_back:
            label = '手背主体移动试验'
        elif adjacent_transfer:
            strategy = getattr(settings,'lift_trigger_label',None)
            label = f'{donor}到{receiver} · {strategy}' if strategy else f'指背翻币 · {donor}到{receiver}'
        elif settings.handoff:
            label = '指背翻转试验' if dorsal else '交接试验'
        else:
            label = '双指承载试验'
        graphics.text(draw,(34,35),'Xynova Flex2 · 手背朝上' if dorsal else 'Xynova Flex2 · 掌侧朝上',19,MUTED)
        graphics.text(draw,(34,64),label,37,INK,True)
        graphics.text(draw,(1244,52),'Newton VBD  /  OVStage  /  OVRTX',18,TEAL,anchor='rt')
        time_label = f"仿真时间  {row['t']:.2f} s"
        graphics.text(draw,(896,139),time_label,24,TEAL,True)
        if full_cycle:
            stage = row['cycle_stage']
            if two_handoffs:
                stage = min(stage,2)
            display_pair = [('FF','MF'),('MF','RF'),('RF','LF'),('MF','RF'),('FF','MF')][stage]
            sides = ('face_force_plus_N','face_force_minus_N') if stage in (1,3) else ('face_force_minus_N','face_force_plus_N')
            supports = [(DIGIT_NAMES[d]+'压币力',row[k][d]) for d,k in zip(display_pair,sides,strict=True)]
        elif coin_bridge:
            first,second = display_pair
            if final_pair:
                sides = ('face_force_minus_N','face_force_plus_N')
            elif route_pair or final_probe:
                sides = ('face_force_plus_N','face_force_minus_N')
            else:
                sides = ('face_force_minus_N','face_force_plus_N')
            supports = [(DIGIT_NAMES[digit]+'压币力',row[key][digit])
                        for digit,key in zip((first,second),sides,strict=True)]
        elif hand_back:
            fingers = sum(row['support_N'][digit] for digit in DIGIT_NAMES)
            supports = (('手背主体',row['support_N']['palm']),('四指合计',fingers))
        elif vertical_pinch and row['phase']=='pinch':
            supports = [(DIGIT_NAMES[digit]+'夹持',row['group_load_N'][digit]) for digit in pair]
        elif averaged_pinch:
            supports = [(DIGIT_NAMES[digit]+'竖直力',row['support_N'][digit]) for digit in display_pair]
        else:
            supports = [(DIGIT_NAMES[digit],row['support_N'][digit]) for digit in pair]
        for (name,load),y in zip(supports,(206,249),strict=True):
            graphics.text(draw,(896,y),f'{name}  {load:.3f} N',24,INK)
        if full_cycle:
            stage_names = ('起始夹稳','去程 · 中指与无名指','去程 · 无名指与小指','回程 · 中指与无名指','回程 · 食指与中指')
            phase = stage_names[stage]
            if two_handoffs and row['cycle_milestones'][2]:
                phase = '无名指与小指接稳'
            failure = {'drop':'硬币滑落','excluded_contact':'其他部位触币','penetration':'壳体重叠超限'}
            graphics.text(draw,(896,308),failure.get(row['cycle_failure'],phase),23,TEAL,True)
            if branch and stage==2:
                ref_axis = branch['route']['axis0']
                ref_y = branch['route']['origin'][1]*1000.
            else:
                anchor = frames[row['cycle_milestones'][stage-1] if stage else 0]
                ref_axis,ref_y = anchor['face_axis_palm'],anchor['coin_center_palm_mm'][1]
            angle = np.degrees(np.arccos(np.clip(np.dot(ref_axis,row['face_axis_palm']),-1.,1.)))
            travel = (row['coin_center_palm_mm'][1]-ref_y)*(1. if stage>=3 else -1.)
            graphics.text(draw,(896,354),f"本拍转角  {angle:.1f}°",20,MUTED)
            graphics.text(draw,(896,398),f"朝目标横移  {travel:+.2f} mm",20,MUTED)
            required = 2 if two_handoffs else 4
            completed = sum(v>0 for v in row['cycle_milestones'][1:required+1])
            if branch:
                required, completed = 1, int(row['cycle_milestones'][2]>0)
            graphics.text(draw,(896,475),f"已完成交接  {completed} / {required}",18,MUTED)
        elif coin_bridge:
            phase = {'pinch':'食指与中指夹持','tip':'食指推币','receive':'中指托币',
                     'guide':'无名指接近币缘','roll':'越过中指指背','catch':'中指与无名指合拢',
                     'grip':'双指保持夹持'}[row['phase']]
            if final_probe and not route_pair:
                phase = '中指与无名指夹持'
            if ('support_prep_s' in row and not final_pair and row['t']-row['support_prep_s']<=.26):
                phase = '中指延迟撤力，无名指托币'
            if final_pair:
                phase = {'tip':'中指推币','guide':'小指接近币缘','roll':'越过无名指指背',
                         'catch':'无名指与小指合拢','grip':'无名指与小指夹持'}[row['phase']]
                if (getattr(settings,'relay',None) and row['face_force_plus_N']['LF']<.012
                    and min(row['face_force_minus_N'][k] for k in ('RF','LF'))>=.012):
                    phase = '两指压在同一侧币面'
                if 'little_flexor_payout_mm' in row:
                    opposed = min(value for _,value in supports)
                    if row['phase']=='grip' and opposed<.012:
                        phase = '双侧夹持力不足'
            if failure_s is not None and row['t']>=failure_s and 'drop' in data['summary']['failure']:
                phase = '硬币滑落'
            if catch_drill:
                phase = '双侧压币制动' if row['catch_opposed_n']>=.012 else '双侧夹力不足'
                if not row['catch_active']:
                    phase = '等待实测双侧夹力'
                if row['catch_failed']:
                    if row.get('catch_min_palm_height_mm',np.inf)<data['summary'].get('drop_floor_palm_mm',-np.inf):
                        phase = '硬币滑落'
                    elif row.get('catch_peak_other_n',0.)>=.004:
                        phase = '其他部位接触'
                    else:
                        phase = '本回合已失效'
            ref_axis = final_axis if final_pair else start_axis
            turn = np.degrees(np.arccos(np.clip(ref_axis@axis,-1.,1.)))
            lateral = direction*(current_y-final_y)*1000 if final_pair else lateral
            clearance = ('MF','thumb','palm','base') if final_pair else ('LF','thumb','palm','base')
            upright = abs(axis[2])<=.31 and turn>=150.
            posed = (route_pair and upright and min(value for _,value in supports)>=.012
                    and row['group_load_N']['FF']<.004
                    and max(row['group_load_N'][group] for group in clearance)<.004
                    and max(row['shell_overlap_mm'].values())<.25)
            if final_pair:
                crossed_ring |= axis[2]>=.55 and row['group_load_N']['RF']>.012
                posed = posed and crossed_ring and (failure_s is None or row['t']<failure_s)
            pose_since = (row['t'] if pose_since is None else pose_since) if final_pair and posed else None
            held = posed and lateral>=(10. if final_pair else 12.)
            if final_probe and getattr(settings,'low_entry',None) and not final_pair:
                held = (abs(axis[2])<=.31 and min(value for _,value in supports)>=.012
                        and max(row['group_load_N'][g] for g in ('FF','LF','thumb','palm','base'))<.004)
            clamp_since = (row['t'] if clamp_since is None else clamp_since) if held else None
            seconds = row['t']-clamp_since if clamp_since is not None else 0.
            graphics.text(draw,(896,308),phase,22,TEAL,True)
            motion = f"币心竖直速度  {row['catch_vz_m_s']:+.3f} m/s" if catch_drill else f'币面转角  {turn:.1f}°'
            graphics.text(draw,(896,354),motion,20,MUTED)
            distance = f'横向位移  {lateral:+.2f} mm'
            if final_pair and getattr(settings,'edge_catch',None):
                distance += '  /  10 mm'
            if catch_drill:
                distance = f"两指向上合力  {row['catch_up_n']:+.3f} N"
            graphics.text(draw,(896,398),distance,20,MUTED)
            needed = (2./30. if getattr(settings,'relay',None)=='flow' and not final_pair else .20)
            if catch_drill:
                graphics.text(draw,(896,620),f"连续接稳  {row['catch_hold_s']:.2f} / 0.20 s",20,TEAL,True)
            elif final_pair and getattr(settings,'edge_catch',None):
                pose_s = row['t']-pose_since if pose_since is not None else 0.
                graphics.text(draw,(896,612),f'竖直对夹  {pose_s:.2f} s',19,TEAL,True)
                graphics.text(draw,(896,643),f'含横移达标  {seconds:.2f} / {needed:.2f} s',19,TEAL,True)
            elif getattr(settings,'low_entry',None) and not final_pair and (final_probe or route_pair==['MF','RF']):
                graphics.text(draw,(896,620),f'中指与无名指夹持  {seconds:.2f} s',20,TEAL,True)
            else:
                graphics.text(draw,(896,620),f'连续双指夹持  {seconds:.2f} / {needed:.2f} s',20,TEAL,True)
        elif hand_back:
            graphics.text(draw,(896,330),f"沿手背位移  {row['forward_mm']:+.2f} mm",20,MUTED)
            graphics.text(draw,(896,373),f"币面倾角  {row['coin_tilt_deg']:.1f}°",20,MUTED)
        elif route_pair:
            phase = {'prepare':'靠近币缘','lift':'尝试翻面','finish':'尝试交接'}[row['phase']]
            graphics.text(draw,(896,308),phase,22,TEAL,True)
            graphics.text(draw,(896,354),f"币面转角  {row['turn_deg']:.1f}°",20,MUTED)
            graphics.text(draw,(896,398),f"朝接收指位移  {row['lateral_mm']:+.2f} mm",20,MUTED)
        elif vertical_pinch:
            phase = {'pinch':'两指竖直夹持','tip':f'{donor}引导倾倒','receive':f'{receiver}承接阶段'}[row['phase']]
            tilt = np.degrees(np.arcsin(np.clip(abs(axis[2]),0.,1.)))
            angle_label = f'偏离竖直  {tilt:.1f}°'
            if stabilization:
                other = max(load for digit,load in row['group_load_N'].items() if digit!=pair[1])
                flat = abs(axis[2])>=.94 and row['support_N'][pair[1]]>.012 and other<.004
                flat_since = (row['t'] if flat_since is None else flat_since) if flat else None
                seconds = row['t']-flat_since if flat_since is not None else 0.
                phase = f'连续调平  {seconds:.2f} / 0.20 s'
                angle_label = f'相对手背倾角  {90.-tilt:.1f}°'
            elif averaged_pinch and row['phase']=='receive':
                phase = f'{donor}撤离 · {receiver}承接'
            graphics.text(draw,(896,308),phase,22,TEAL,True)
            graphics.text(draw,(896,354),angle_label,20,MUTED)
            graphics.text(draw,(896,398),f'横向位移  {lateral:+.2f} mm',20,MUTED)
        elif knuckle:
            phase = {'hold':f'{donor}托币','seek':f'{receiver}接近币边','lift':f'{donor}上抬阶段',
                     'land':f'{receiver}准备承接','stabilize':f'{receiver}调平'}[row['phase']]
            turn = np.degrees(np.arccos(np.clip(ref_axis@axis,-1.,1.)))
            graphics.text(draw,(896,308),phase,23,TEAL,True)
            graphics.text(draw,(896,354),f"币面转角  {turn:.1f}°",20,MUTED)
            graphics.text(draw,(896,398),f"{receiver}币边载荷  {row['rim_load_N'][pair[1]]:.3f} N",20,MUTED)
        else:
            if motion_reference is not None:
                lateral -= motion_reference['lateral_mm']
                roll = (roll-motion_reference['roll_deg']+180.)%360.-180.
            graphics.text(draw,(896,330),f"横向位移  {lateral:+.2f} mm",20,MUTED)
            angle_label = f"币面转角  {row['turn_deg']:.1f}°" if adjacent_transfer else f"纵轴翻转  {roll:+.1f}°"
            graphics.text(draw,(896,373),angle_label,20,MUTED)
            if adjacent_transfer:
                phase_names = {'transfer':'初始托币','prepare':'靠近币缘','lift':'抬指翻面','finish':'尝试交接'}
                graphics.text(draw,(896,416),phase_names[row['phase']],20,TEAL)
        height_y = 447 if knuckle or vertical_pinch or adjacent_transfer else 416
        graphics.text(draw,(896,height_y),f"世界高度变化  {-row['drop_mm']:+.2f} mm",20,MUTED)
        if coin_bridge and 'coin_center_palm_mm' in row:
            graphics.text(draw,(896,475),f"掌坐标币心高度  {row['coin_center_palm_mm'][2]:+.2f} mm",18,MUTED)
        graphics.text(draw,(896,503),'拇指 / 手背主体' if dorsal else '拇指 / 掌面',17,MUTED)
        thumb_load,palm_load = row['group_load_N']['thumb'],row['group_load_N']['palm']
        graphics.text(draw,(896,537),f'{thumb_load:.3f} / {palm_load:.3f} N',24,INK)
        if vertical_pinch:
            other_load = sum(row['group_load_N'][digit] for digit in DIGIT_NAMES if digit not in display_pair)
            if final_pair and getattr(settings,'relay',None):
                graphics.text(draw,(896,582),f"小指另一侧币面  {row['face_force_minus_N']['LF']:.3f} N",19,MUTED)
            else:
                graphics.text(draw,(896,582),f'其余手指载荷  {other_load:.3f} N',19,MUTED)
            if full_cycle:
                duration = row['cycle_hold_s']
                if two_handoffs and i and row['cycle_milestones'][2]==i:
                    duration = frames[i-1]['cycle_hold_s']+1/data['fps']
                graphics.text(draw,(896,620),f"本次连续夹持  {duration:.2f} s",20,TEAL,True)
            elif averaged_pinch and not stabilization and not route_pair and not coin_bridge:
                other = max(load for digit,load in row['group_load_N'].items() if digit not in pair)
                flat = (row['phase']!='pinch' and abs(axis[2])>=.94 and row['support_N'][pair[1]]>.012
                        and row['group_load_N'][pair[0]]<.006 and other<.004
                        and max(row['shell_overlap_mm'].values())<.25)
                flat_since = (row['t'] if flat_since is None else flat_since) if flat else None
                seconds = row['t']-flat_since if flat_since is not None else 0.
                graphics.text(draw,(896,620),f'连续单指调平  {seconds:.2f} s',20,TEAL,True)
        if 'little_flexor_payout_mm' in row:
            tendon_text = (f"小指伸腱收线  {row['little_extensor_mm']:.1f} mm"
                           f"     屈腱放线  {row['little_flexor_payout_mm']:.1f} mm")
            if getattr(settings,'low_entry',None):
                tendon_text = (f"无名指伸腱收线  {row['ring_lift_mm']:.1f} mm"
                               f"     小指伸腱收线  {row['little_extensor_mm']:.1f} mm")
            elif 'seated_carry_mm' in row:
                tendon_text += f"     夹口目标平移  {row['seated_carry_mm']:.1f} mm"
            graphics.text(draw,(35,621),tendon_text,18,TEAL)
        if getattr(settings,'relay',None):
            stage = '无名指 / 小指接币' if final_pair else '中指 / 无名指接币'
            if final_pair and getattr(settings,'catch_ppo',False):
                stage = 'PPO 已接管' if row.get('catch_active') else 'PPO 等待双侧夹力'
            graphics.text(draw,(864,621),stage,18,TEAL,anchor='rt')
        coin_label = f'自由刚体 · 直径 26 mm · 厚 {settings.thickness_mm:g} mm · 重力 {gravity_m_s2:g} m/s²'
        if dorsal:
            coin_label += f' · 币侧摩擦 {settings.mu:g}'
        graphics.text(draw,(35,656),coin_label,19,GOLD)
        if full_cycle:
            contact_label = '策略从首个控制周期起驱动腕部、四指掌指关节与原生腱。'
            if branch:
                contact_label = '从记录的位姿和速度续算，本段重新累计夹持时间。'
        elif coin_bridge:
            contact_label = '夹持力按两侧币面分别统计。'
        elif adjacent_transfer:
            contact_label = '载荷取自控制周期内的刚体接触平均力。'
        elif averaged_pinch:
            contact_label = '载荷为控制周期内原始手背壳体刚体接触的平均力。'
            load_target = getattr(settings,'pinch_tip_load_target_n',None)
            if load_target is not None:
                contact_label += f' 倾倒夹持载荷目标 {load_target:.2f} N。'
        else:
            contact_label = '载荷来自原始手背壳体的刚体接触。' if dorsal else '载荷为刚体支撑与 Hydroelastic 的竖直分量。'
        if branch:
            contact_label = '1/6 倍速重放。'+contact_label
        elif catch_closeup:
            contact_label = '0.25 倍速重放。'+contact_label
        elif knuckle or vertical_pinch:
            contact_label = '0.5 倍速重放。'+contact_label
        graphics.text(draw,(35,688),'重放记录的 Newton 刚体姿态。'+contact_label,16,MUTED)
        frame_data = np.asarray(image)
        repeats = 6 if branch else (4 if catch_closeup else (2 if knuckle or vertical_pinch else 1))
        for _ in range(repeats):
            video.append_data(frame_data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('records',nargs='+',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--cycle-reward',choices=('progress','milestones'),help='Label a recorded full-cycle policy by its training reward')
    args = ap.parse_args()
    graphics = Graphics(locate_font('NotoSansCJK-Regular.ttc'),locate_font('NotoSansCJK-Bold.ttc'))
    records = [json.loads(path.read_text()) for path in args.records]
    if args.cycle_reward:
        for record in records:
            if not record['settings'].get('full_cycle_ppo'):
                ap.error('--cycle-reward requires a full-cycle PPO recording')
            record['settings']['cycle_reward']=args.cycle_reward
    settings = SimpleNamespace(**records[0]['settings'])
    side = getattr(settings,'side','palm')
    knuckle = getattr(settings,'knuckle_roll',False)
    vertical_pinch = getattr(settings,'start_on','fingers')=='vertical-pinch'
    default_name = 'vertical_pinch_ovrtx.mp4' if vertical_pinch else 'knuckle_coin_ovrtx.mp4' if knuckle else (
        'dorsal_coin_ovrtx.mp4' if side=='dorsal' else 'coin_validation_ovrtx.mp4')
    output = args.output or OUT/default_name
    pending = output.with_suffix('.partial.mp4')
    for data in records[1:]:
        if data['settings'].get('side','palm')!=side:
            raise ValueError('Use recordings with the same hand side in one replay')
        for key in ('thickness_mm','resolution','contact_model'):
            if data['settings'][key] != getattr(settings,key):
                raise ValueError('Use recordings with the same coin and collision geometry in one replay')
    with wp.ScopedDevice('cuda:0'), imageio.get_writer(pending,fps=30,codec='libx264',quality=8,
        macro_block_size=1,pixelformat='yuv420p',ffmpeg_params=['-movflags','+faststart']) as video:
        model = replay_model(settings)
        state = model.state()
        viewer,_ = create_viewer(SimpleNamespace(width=SIZE[0],height=SIZE[1],fps=30,viewer=False,
                                                 rtx_environment='studio'))
        try:
            viewer.set_model(model)
            for data in records:
                render_record(data,model,state,viewer,video,graphics)
        finally:
            viewer.close()
    pending.replace(output)
    print(output,flush=True)


if __name__=='__main__':
    main()
