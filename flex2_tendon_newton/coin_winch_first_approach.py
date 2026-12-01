"""Estimate first-beat receipt from the current physical pose and digit loads."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata


AGES = (24, 30, 33)
FEATURES = ('middle_centerline_mm', 'ring_centerline_mm', 'ring_face_distance_mm',
            'ring_radial_distance_mm', 'ring_y_from_coin_mm', 'ring_z_from_coin_mm',
            'normal_y', 'normal_z', 'index_log_load', 'middle_log_load', 'ring_log_load')
MOTION = ('middle_closure_mm', 'ring_closure_mm', 'ring_side_motion_mm', 'ring_height_motion_mm',
          'face_y_motion', 'face_z_motion','index_load_change','middle_load_change','ring_load_change')


def with_motion(current, two_frames_ago):
    change = current - two_frames_ago
    return np.column_stack((current, -change[:,:2], change[:, [4,5,6,7,8,9,10]]))


def indices(labels):
    names = [name.rsplit('/', 1)[-1] for name in labels]
    return {name: names.index(name) for name in ['WR2_Link', 'training_coin'] +
            [d+s for d in ('MF', 'RF') for s in ('3_Link', '2_Link', '1_Link', '1_tip')]}


def approach_features(poses, normal_palm, loads, ids):
    """Use only quantities available at the end of the current Newton control frame."""
    center = poses[:, ids['training_coin'], :3]
    palm = Rotation.from_quat(poses[:, ids['WR2_Link'], 3:])
    axis = palm.apply(normal_palm)
    def closest(digit):
        nodes = poses[:, [ids[digit+s] for s in ('3_Link', '2_Link', '1_Link', '1_tip')], :3]
        segments = np.diff(nodes, axis=1)
        start = nodes[:, :-1] - center[:, None]
        t = -(segments * start).sum(-1) / np.maximum((segments**2).sum(-1), 1.e-12)
        points = start + np.clip(t, 0., 1.)[:, :, None] * segments
        return points[np.arange(len(points)), np.argmin((points**2).sum(-1), axis=1)] * 1000.
    middle, ring = closest('MF'), closest('RF')
    axial = (axis * ring).sum(-1)
    radial = ring - axial[:, None] * axis
    local = palm.inv().apply(ring)
    return np.column_stack((np.linalg.norm(middle,axis=1), np.linalg.norm(ring,axis=1),
                            abs(axial), np.linalg.norm(radial,axis=1), local[:,1], local[:,2],
                            normal_palm[:,1:3], np.log1p(np.maximum(loads[:,:3],0.) * 10.)))


def collect(root):
    rows = []
    seen = set()
    for file in sorted(root.rglob('evaluation.json')):
        directory = file.parent
        if not (directory/'rollout.npz').is_file() or not (directory/'frames.json').is_file() or not (directory/'audit.json').is_file():
            continue
        result = json.loads(file.read_text())
        if (result.get('backend') != 'mujoco-warp' or result.get('substeps') != 32 or
                not np.isclose(result.get('gravity_m_s2', result.get('gravity', 0.)), 9.81) or
                result.get('conditional') or result.get('start_count',0) != 0 or
                result.get('starts_from_original_pinch') is False or result.get('solver_resets_per_world',1) != 1 or
                result.get('max_applied_coin_force') != 0 or result.get('max_direct_servo_force') != 0):
            continue
        audit = json.loads((directory/'audit.json').read_text())
        events = audit['events']
        if not events or events[0]['event'] != 'initial_FF_MF' or not audit.get('substep_telemetry_complete'):
            continue
        first = events[0]['frame']
        caught = next((e['frame'] for e in events if e['event']=='out_MF_RF'), None)
        failure = audit.get('failure')
        if caught is None and not failure:  # truncated recordings carry no confirmed negative outcome
            continue
        end = caught if caught is not None else failure['frame']
        ages = [age for age in AGES if first+age < end and (caught is None or first+age <= caught-7)]
        if not ages: continue
        take = first + np.array(ages) - 1
        frames = json.loads((directory/'frames.json').read_text())
        with np.load(directory/'rollout.npz') as z:
            body = z['body_q']
            if len(frames) != len(body) or take[-1]>=len(body): continue
            ids = indices(z['body_labels'])
            initial = z['initial_body_q']
            # Deduplicate complete first attempts; keep differing continuations of identical prefixes.
            digest = hashlib.sha256(body[:end].tobytes()+str((caught,end)).encode()).hexdigest()
            if digest in seen: continue
            seen.add(digest)
            palm, coin = initial[ids['WR2_Link']], initial[ids['training_coin']]
            start = 1000.*Rotation.from_quat(palm[3:]).inv().apply(coin[:3]-palm[:3])
            def observed(frames_at):
                return approach_features(body[frames_at], np.array([frames[i]['axis_palm'] for i in frames_at]),
                                         np.array([frames[i]['loads'] for i in frames_at]), ids)
            f = with_motion(observed(take), observed(take-2))
        rows.append(dict(path=str(directory.relative_to(root)), start=start.tolist(), ages=ages, x=f.tolist(),
                         caught=caught is not None, end=end, first=first, sha256=digest))
    return rows


def separate(rows):
    # Reserve entire start clusters and safeguard previous evaluation directories.
    # The split depends only on physical origins and preexisting path designations.
    markers = ('independent','holdout','heldout','unseen','validation','reserved','blind')
    candidates = [r for r in rows if not any(m in r['path'].lower() for m in markers)]
    def reserved(r):
        cell = np.rint(np.array(r['start'])*10).astype(int)
        return int.from_bytes(hashlib.sha256(cell.astype('<i8').tobytes()).digest()[:4], 'big')%4 == 0
    train = [r for r in candidates if not reserved(r)]
    train_origins=np.array([r['start'] for r in train])
    test = [r for r in rows if (r not in train and
            np.min(np.linalg.norm(train_origins-r['start'],axis=1))>=.03)]
    if not train or not test: raise ValueError('Need physically distinct fitting and evaluation starts')
    return train, test


def samples(rows):
    x = np.concatenate([r['x'] for r in rows])
    y = np.concatenate([np.full(len(r['x']),int(r['caught'])) for r in rows])
    # One vote per physical starting position, shared equally over its runs and ages.
    origins = [tuple(np.round(r['start'],2)) for r in rows]
    weight = np.concatenate([np.full(len(r['x']),1./(origins.count(key)*len(r['x']))) for key,r in zip(origins,rows)])
    return x,y,weight/weight.sum()


def fit(rows, *, motion):
    x,y,weight = samples(rows)
    names=FEATURES+MOTION if motion else FEATURES
    x=x[:,:len(names)]
    if len(set(y))!=2:raise ValueError('Need both physical outcomes for fitting')
    mean = weight@x
    scale = np.sqrt(weight@((x-mean)**2)).clip(.025)
    z = (x-mean)/scale
    def objective(ab):
        logits = z@ab[:-1]+ab[-1]
        error = weight*(expit(logits)-y)
        return (weight@(np.logaddexp(0.,logits)-y*logits)+.05*np.sum(ab[:-1]**2),
                np.r_[z.T@error+.1*ab[:-1],error.sum()])
    solved = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
    if not solved.success:raise RuntimeError(solved.message)
    return dict(features=list(names),mean=mean.tolist(),scale=scale.tolist(),
                weights=solved.x[:-1].tolist(),bias=float(solved.x[-1]),ages=list(AGES))


def predict(model,x):
    columns=x[:,:len(model['features'])]
    return expit(((columns-model['mean'])/model['scale'])@model['weights']+model['bias'])


class ApproachOutcome:
    """Read causal measurements before the first release and credit its recent spool actions."""
    def __init__(self,model):
        if model['features']!=list(FEATURES+MOTION) or tuple(model['ages'])!=AGES:
            raise ValueError('Need the two-frame motion model at the three fitted first-beat ages')
        self.model=model

    def reset(self,task):
        self.ids=indices(task.env.labels)
        self.history={}
        self.log=[{} for _ in range(task.env.n)]

    def measure(self,task,p,before,live):
        env=task.env
        bonus=np.zeros(env.n)
        age=task.frame-p.last
        active=live & p.valid & (before==1) & (p.count==1)
        # No preceding-label information or motor intervention enters this score.
        needed=np.isin(age,AGES)|np.isin(age,np.array(AGES)-2)
        self.history={k:v for k,v in self.history.items() if k>=task.frame-2}
        if not np.any(active&needed):return bonus
        current=approach_features(env.q,env.s[:,0,3:6],env.load,self.ids)
        self.history[task.frame]=current
        previous=self.history.get(task.frame-2)
        if previous is None:return bonus
        ids=np.flatnonzero(active & np.isin(age,AGES))
        if len(ids):
            value=predict(self.model,with_motion(current[ids],previous[ids]))
            for w,score in zip(ids,value,strict=True):
                self.log[w][int(age[w])]=float(score)
            # A bounded auxiliary signal; only physical event gates count as a handoff.
            bonus[ids]=2.*(value-.5)
        return bonus


def report(model,rows):
    by_age={}
    for age in AGES:
        cases=[(r, r['ages'].index(age)) for r in rows if age in r['ages']]
        if not cases:continue
        values=predict(model,np.array([r['x'][i] for r,i in cases]))
        labels=np.array([r['caught'] for r,_ in cases],bool)
        pos=int(labels.sum())
        auc=None if pos in (0,len(cases)) else float((rankdata(values)[labels].sum()-pos*(pos+1)/2)/(pos*(len(cases)-pos)))
        by_age[age]=dict(cases=len(cases),receipts=pos,auc=auc,brier=float(np.mean((values-labels)**2)),
                         min_frames_to_catch=min((r['end']-r['first']-age for r,_ in cases if r['caught']),default=None))
    return by_age


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=collect(args.root);train,test=separate(rows);model=fit(train,motion=True)
    static=fit(train,motion=False)
    (args.output/'model.json').write_text(json.dumps(model,indent=2))
    result=dict(n=len(rows),train_paths=[r['path'] for r in train],test_paths=[r['path'] for r in test],
                train=report(model,train),test=report(model,test),static_test=report(static,test),
                selection='one recorded world per episode batch; no success-rate inference')
    (args.output/'assessment.json').write_text(json.dumps(result,indent=2))
    print(len(train),len(test),result['test'],flush=True)
