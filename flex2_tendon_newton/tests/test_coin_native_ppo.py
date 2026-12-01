import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from coin_winch_native_ppo import ACTIONS, commands_for_frame, receiver_face_score, unsupported_escape
from coin_winch_receiver_hold import ReceiverPractice


class NativeWinchPolicyTest(unittest.TestCase):
    def test_projected_rim_for_vertical_and_horizontal_disk(self):
        from coin_winch_supported_transfer import lower_rim_mm
        height=np.full(3,16.)
        np.testing.assert_allclose(lower_rim_mm(height,[0.,1.,-1.],13.,1.),[3.,15.,15.])

    def test_each_world_uses_its_own_pivot_and_coin(self):
        from coin_winch_supported_transfer import pivot_relative_yz
        names=['WR2_Link','training_coin']+[d+k for d in ('MF','RF') for k in ('3_Link','2_Link','1_Link','1_tip')]
        ids={s:i for i,s in enumerate(names)}
        poses=np.zeros((4,len(ids),7))
        poses[:,:,6]=1.
        poses[:,2:6,0]=poses[:,6:10,0]=np.arange(4)*.01
        poses[:,6:10,1]=-.03
        poses[:,1,:3]=[.015,.004,.008]
        poses[:,:,0]+=np.arange(4)[:,None]
        yz=pivot_relative_yz(poses,ids,np.array([1,2,1,2]))
        np.testing.assert_allclose(yz,[[4.,8.],[34.,8.],[4.,8.],[34.,8.]])

    def test_pivot_crossing_only_credits_new_supported_dorsal_motion(self):
        from coin_winch_supported_transfer import HandoffContinuity
        meter=HandoffContinuity(1)
        def cross(a,b,bits,z=12.):
            stage=np.array([2])
            return meter.step(stage,stage,np.array([True]),np.array([False]),np.array([True]),
                np.array([bits]),np.full((1,4),4),np.zeros(1),.001,np.array([[a,z]]),np.array([[b,z]]))[0]
        self.assertEqual(cross(8.,2.,[4]*4),2.)
        self.assertEqual(cross(2.,-1.,[0]*4),0.)
        self.assertEqual(cross(-1.,2.,[4]*4),0.)
        self.assertEqual(cross(2.,-1.,[4]*4),0.)
        self.assertEqual(cross(-1.,-4.,[4]*4,z=-2.),0.)

    def test_dorsal_flight_cost_crosses_frames_and_opposed_receipt_pays_once(self):
        from coin_winch_supported_transfer import HandoffContinuity
        meter=HandoffContinuity(1)
        def credit(bits,stage=1,opposing=.012):
            stage=np.array([stage])
            active=np.ones(1,bool)
            bits=np.array([bits])
            return meter.step(stage,stage,active,active,active,bits,bits,np.array([opposing]),.01)[0]
        self.assertAlmostEqual(credit([2,0,0,0]),-2./3.)
        self.assertAlmostEqual(credit([0,0,6,6],opposing=0.),-2./3.)
        self.assertAlmostEqual(credit([6]*4),4.)
        self.assertEqual(credit([6]*4),0.)
        self.assertEqual(credit([7]*4,stage=2),0.)
        self.assertEqual(credit([14]*4,stage=2),0.)
        self.assertEqual(credit([12]*4,stage=2),4.)

    def test_neutral_native_reference_replays_strokes_and_leaves_later_stages_untouched(self):
        from coin_winch_native_reference import handoff_command
        tape=np.tile(np.arange(4,dtype=float)[:,None]*.005,(1,38))
        target=np.full((3,38),.045)
        speed=np.full(3,.75)
        residual=np.full((3,19),.002)
        masks=[np.arange(38)<2,np.arange(38)>=36]
        delta=np.zeros((3,23))
        handoff_command((tape,tape[::-1]),np.array([0,1,2]),np.array([2.,.5,1.]),delta,
            np.zeros_like(target),.05,masks,residual,target,speed)
        np.testing.assert_allclose(target[:,0],[.010,.0125,.045])
        np.testing.assert_allclose(speed,[1.,1.,.75])
        np.testing.assert_allclose(residual[:,0],[0.,0.,.002])
        delta[1,[0,19,21]]=[1.,.2,.5]
        handoff_command((tape,tape[::-1]),np.array([0,1,2]),np.array([2.,.5,1.]),delta,
            np.zeros_like(target),.05,masks,residual,target,speed)
        self.assertGreater(target[1,0]-target[1,1],0.)
        self.assertGreater((target[1,0]+target[1,1])*.5,.0125)
        self.assertGreater(speed[1],1.)

    def test_wide_clock_changes_only_policy_first_transfer_and_preserves_strokes(self):
        from coin_winch_native_reference import handoff_command
        stages=np.array([0,1,1,1,1,2])
        action=np.zeros((len(stages),21))
        action[:,19]=[-2.,-2.,2.,0.,2.,2.]
        selected=np.array([True,True,True,True,False,True])
        commands=np.zeros((len(stages),38))
        segment=np.full((2,38),.005)
        speed=np.full(len(stages),.9)
        handoff_command((segment,segment),stages,np.zeros(len(stages)),action,commands.copy(),
            .05,[],np.zeros((len(stages),19)),commands,speed,wide_clock_worlds=selected)
        a=np.tanh(2.)
        np.testing.assert_allclose(speed,[np.exp(-.12*a),1.-.7*a,1.+.7*a,1.,np.exp(.12*a),.9])
        np.testing.assert_allclose(commands[:-1],.005)
        np.testing.assert_allclose(commands[-1],0.)

    def test_ring_pivot_requires_both_motions_and_does_not_reward_repeated_slip(self):
        from coin_winch_native_reference import RingPivot
        calc=RingPivot(5)
        shape=(5,1)
        angle=np.deg2rad(np.full(shape,25.))
        dx=np.full(shape,-4.)
        load=np.full(shape,4)
        touch=np.array([[0],[2],[0],[0],[0]])
        depth=np.array([-5.,-5.,5.,-5.,5.])
        crossed=np.array([False,False,False,False,True])
        dx[3]=0.
        args=(np.full(5,2),np.ones(5,bool),crossed,np.ones(5,bool),depth,depth,load,touch)
        obs=calc.step(*args,angle,dx)
        np.testing.assert_allclose(obs,[1.5,0.,-2*8/12.,0.,0.])
        np.testing.assert_array_equal(calc.step(*args,-angle,-dx),0.)
        np.testing.assert_array_equal(calc.step(*args,angle,dx),0.)

    def test_inner_jaw_loop_is_causal_reel_only_and_returns_to_zero(self):
        import warp as wp
        from coin_winch_opening_impulse import apply_jaws, integrate_jaws
        with wp.ScopedDevice('cpu'):
            data=np.zeros((2,2,3,4),np.float32)
            # The tick has wrapped to zero; the last recorded loads are at slot 1.
            data[1,:,1,2]=.5
            ref=wp.array(np.array([[.5,.5]],np.float32))
            force=wp.array(data)
            tick=wp.zeros(1,dtype=int)
            step=wp.zeros((2,2),dtype=int)
            error=wp.zeros((2,2))
            offset=wp.zeros_like(error)
            gain=wp.array(np.array([1.,0.],np.float32))
            inp=[tick,step,ref,force,.001,gain,error,offset]
            base=wp.zeros((2,6)); motor=wp.empty_like(base)
            wp.launch(integrate_jaws,dim=(2,2),inputs=inp)
            np.testing.assert_allclose(offset.numpy(),[[.00008,0.],[0.,0.]],atol=1.e-9)
            wp.launch(apply_jaws,dim=base.shape,inputs=[base,offset,1,2,.04,motor])
            np.testing.assert_allclose(motor.numpy()[0],[0.,0.,-.00008,.00008,0.,0.],atol=1.e-9)
            np.testing.assert_array_equal(motor.numpy()[1],0.)
            wp.launch(integrate_jaws,dim=(2,2),inputs=inp)
            np.testing.assert_array_equal(offset.numpy(),0.)

    def test_early_measurements_keep_direction_and_end_after_launch(self):
        from coin_winch_native_reference import OpeningTrace
        trace = OpeningTrace.__new__(OpeningTrace)
        trace.samples = np.zeros((trace.horizon + 1, trace.width))
        trace.samples[2, 6:] = [.1, .2]
        pose = np.zeros((3, 6))
        pose[1, :2] = [.75, -.75]
        force = np.array([[.1, .2], [.2, .1], [.4, .4]])
        err = trace.error(2, np.array([0, 1, 2]), pose, force)
        np.testing.assert_array_equal(err[[0, 2]], 0.)
        np.testing.assert_equal(err[1, :2], [1., -1.])
        self.assertGreater(err[1, 6], 0.)
        self.assertLess(err[1, 7], 0.)
        self.assertTrue(0. < trace.cost(err)[1] < .6)
        np.testing.assert_array_equal(trace.error(13, np.zeros(3), pose, force), 0.)

    def test_ring_geometry_and_native_perturbation_curriculum(self):
        from coin_winch_native_reference import departure_radius,departure_starts,entry_quality,ring_arc_fraction
        # A bent 3-segment centerline distinguishes arclength from straight MCP-to-tip projection.
        links=np.array([[[0.,0.,0.],[1.,0.,0.],[1.,2.,0.],[2.,2.,0.]]])
        f=ring_arc_fraction(links,np.array([[1.1,1.,0.]]))
        np.testing.assert_allclose(f,[.5])
        self.assertEqual(entry_quality(f,np.array([10.])),1.)
        self.assertLess(entry_quality(np.array([.7]),np.array([0.])),.5)
        positions,changed=departure_starts([0.,0.,0.],16,.006,42)
        np.testing.assert_array_equal(changed,[3,7,11,15])
        np.testing.assert_array_equal(positions[np.setdiff1d(np.arange(16),changed)],0.)
        size=np.linalg.norm(positions[changed]/[1.,1.,.25],axis=1)
        self.assertTrue(np.all((size>=.6*.006)&(size<=.006)))
        sample={'native_departure_rehearsal':{'perturbation_radius_mm':.002,'perturbed_first':3}}
        self.assertEqual(departure_radius([sample]),.002)
        self.assertEqual(departure_radius([sample,sample]),.006)

    def test_native_second_step_preserves_entry_strokes_at_a_measured_handoff(self):
        from coin_winch_native_reference import handoff_command
        targets=np.tile(np.arange(3)[:,None]*.001,(1,38))
        offset=np.array([np.linspace(-.004,.004,38),np.zeros(38)])
        commands=np.full((2,38),.003)
        speed=np.ones(2)
        residual=np.zeros((2,19))
        delta=np.zeros((2,23))
        handoff_command((targets,targets,targets+.012),np.array([2,3]),np.array([1.,0.]),delta,commands.copy(),
            .05,[],residual,commands,speed,departure_offset=offset)
        np.testing.assert_allclose(commands[0],.013+offset[0])
        np.testing.assert_allclose(commands[1],.003)
        np.testing.assert_array_equal(speed,[1.,1.])

    def test_second_handoff_swaps_coin_faces_and_uses_ring_and_little(self):
        pos=np.zeros((3,7))
        neg=np.zeros_like(pos)
        neg[0,2]=pos[0,3]=.02
        neg[1,2]=neg[1,3]=.02
        pos[2,2]=neg[2,3]=.02
        origin=np.zeros((3,3))
        face=np.tile([0.,1.,0.],(3,1))
        pose=np.column_stack((origin-[0.,10.,0.],-face))
        score,wrong=receiver_face_score(pos,neg,np.array([1,1,-1]),origin,face,pose,stage=2)
        np.testing.assert_allclose(score[[0,2]],[2.5,2.5])
        np.testing.assert_allclose(wrong,[0.,1.,0.])
        self.assertLess(score[1],0.)

    def test_receipt_exploration_requires_dorsal_forward_motion_and_correct_faces(self):
        from coin_winch_native_ppo import receipt_exploration_gate
        n=7
        face=np.tile([0.,-1.,0.],(n,1))
        angle=np.deg2rad([40.,130.,130.,-60.,130.,130.,130.])
        pose=np.zeros((n,6))
        pose[:,1]=-12.
        pose[:,4],pose[:,5]=-np.cos(angle),-np.sin(angle)
        load=np.zeros((n,7))
        pos=np.zeros_like(load)
        neg=np.zeros_like(load)
        pos[:,1]=neg[:,2]=load[:,1]=.02
        neg[2,2]=0.
        prog=SimpleNamespace(stage=np.array([1,1,1,1,1,2,1]),face=face,origin=np.zeros((n,3)),
                             parity=np.array([1,1,1,1,1,1,-1]))
        gate=receipt_exploration_gate(prog,pose,np.array([-5,-5,-5,-5,1,-5,-5]),load,pos,neg,
                                     np.array([False,True,True,False,True,True,True]))
        np.testing.assert_array_equal(gate,[True,True,False,False,False,False,False])

    def test_substep_roll_tracks_the_palm_and_rejects_degenerate_projections(self):
        import warp as wp
        from scipy.spatial.transform import Rotation
        from coin_winch_audit import sample_palm_roll
        with wp.ScopedDevice('cpu'):
            initial = np.zeros((3,2,7),np.float32)
            initial[:,:,6] = 1.
            final = initial.copy()
            common = Rotation.from_euler('zy',[65.,30.],degrees=True)
            final[:,0,3:] = common.as_quat()
            final[0,1,3:] = common.as_quat()
            final[1,1,3:] = (common*Rotation.from_euler('x',45.,degrees=True)).as_quat()
            final[2,1,3:] = (common*Rotation.from_euler('y',90.,degrees=True)).as_quat()
            poses = [wp.array(x.reshape(-1,7),dtype=wp.transform) for x in (initial,final)]
            out = wp.zeros((1,3))
            wp.launch(sample_palm_roll,dim=3,inputs=[*poses,2,1,0,wp.zeros(1,dtype=int),out])
            np.testing.assert_allclose(out.numpy()[0],[0.,np.pi/4.,0.],atol=1.e-6)

    def test_pivot_credit_only_counts_net_loaded_substeps_and_preserves_events(self):
        from coin_winch_supported_transfer import limit_credit_to_pivot_steps
        gain = np.tile([5.,3.,2.,-1.],(3,1))
        bits = np.array([[2,0,2,4],[2,4,4,0],[0,0,0,0]])
        dx = np.tile([-4.,-7.,1.,-3.],(3,1))
        roll = np.tile(np.pi*np.array([.5,.5,-.25,0.]),(3,1))
        removed = limit_credit_to_pivot_steps(gain,np.array([1,2,0]),bits,dx,roll)
        np.testing.assert_allclose(gain,[[1.25,.75,2.,-1.],[1.25,1.8,2.,-1.],[5.,3.,2.,-1.]])
        np.testing.assert_allclose(gain[:,:2]+removed,np.tile([5.,3.],(3,1)))

    def test_pivot_duty_is_observed_only_on_the_two_dorsal_transfers(self):
        from unittest.mock import patch
        from coin_winch_cycle import sensors
        n = 4
        z = lambda width: np.zeros((n,width))
        e = SimpleNamespace(coin_velocity=z(6),load=z(7),positive=z(7),negative=z(7),
                            gravity_direction_palm=z(3),substeps=256)
        t = SimpleNamespace(env=e,live_q=z(23),velocity=z(23),prev=z(38))
        progress = SimpleNamespace(parity=np.ones(n),cross=np.zeros(n),hold=np.zeros(n),
                                   gap=np.array([0,0,0,256]),signed=np.zeros(n),origin=z(3),stage=np.arange(n))
        duty = np.tile([250/256,.375],(n,1))
        with patch('coin_winch_cycle.measurements',return_value=(z(3),z(3))):
            old = sensors(t,progress,True)
            new = sensors(t,progress,True,pivot_unloaded=duty)
        np.testing.assert_allclose(new[:,-5],[0,250/256,.375,.5])
        np.testing.assert_array_equal(np.delete(old,-5,axis=1),np.delete(new,-5,axis=1))
        np.testing.assert_array_equal(progress.gap,[0,0,0,256])

    def test_seated_practice_requires_new_load_samples_and_cleans_up_the_reset(self):
        practice=ReceiverPractice.__new__(ReceiverPractice)
        practice.postures=SimpleNamespace(ends=np.arange(52,59))
        practice.origin=np.array([140.,19.,12.])
        practice.axis=np.array([0.,-1.,0.])
        practice.launch=4
        task=SimpleNamespace(env=SimpleNamespace(n=2),catch_guide=None)
        positions=[]
        task.reset=lambda seed,noise: positions.extend(task.opening_laps)
        frames=practice.reset(task,91)
        self.assertFalse(hasattr(task,'opening_postures'))
        self.assertEqual(len(positions),2)
        p=SimpleNamespace(origin=np.zeros((2,3)),face=np.zeros((2,3)),floor=np.zeros(2),
                          parity=np.zeros(2),count=np.zeros(2,int),cross=np.zeros(2,bool),
                          last=np.zeros(2,int),hold=np.zeros(2,int))
        age=practice.stage(task,p,frames)
        np.testing.assert_array_equal(age,frames-4)
        np.testing.assert_array_equal(p.hold,0)
        np.testing.assert_array_equal(p.count,1)

    def test_reachable_unloaded_coin_can_still_land(self):
        lost = unsupported_escape(np.array([10., 76., 76., 1700.]), np.array([20, 2, 3, 0]))
        np.testing.assert_array_equal(lost, [False, False, True, False])

    def test_pair_action_and_rate_limits_cannot_move_the_coin_directly(self):
        prev = np.zeros((2,38))
        env = SimpleNamespace(n=2, drive=SimpleNamespace(params=SimpleNamespace(max_travel=.04)))
        t = SimpleNamespace(prev=prev, env=env, opening_wrist_gain=1.)
        segments = [np.zeros((3,38)), np.full((3,38),.024)]
        raw = np.zeros((2,ACTIONS))
        raw[0,3] = 2.
        cmd, speed = commands_for_frame(t, np.array([0,1]), [0.,16.], segments, raw, np.zeros((2,19)))
        self.assertEqual(cmd.shape, (2,38))
        self.assertGreater(cmd[0,6], 0)
        self.assertAlmostEqual(cmd[0,6], -cmd[0,7])
        np.testing.assert_allclose(cmd[1], .006)
        np.testing.assert_allclose(speed, 1.)


    def test_wrist_scaling_leaves_finger_reference_and_residual_control_available(self):
        env = SimpleNamespace(n=3, drive=SimpleNamespace(params=SimpleNamespace(max_travel=.04)))
        mask = np.zeros(38, bool)
        mask[8:12] = True
        task = SimpleNamespace(prev=np.zeros((3,38)), env=env, opening_wrist_gain=.45, wrist_cables=mask)
        segments = [np.full((2,38),.005) for _ in range(8)]
        raw = np.zeros((3,ACTIONS))
        raw[0,4] = 1.
        command, _ = commands_for_frame(task, np.array([1,2,3]), np.array([0.,4.,0.]),
                                        segments, raw, np.zeros((3,19)))
        np.testing.assert_allclose(command[:,0], .005)
        np.testing.assert_allclose(command[:,10], .005*np.array([.45,.725,1.]))
        self.assertGreater(command[0,8], command[0,9])

    def test_receiver_preload_does_not_change_motor_difference_or_opening(self):
        env=SimpleNamespace(n=2,drive=SimpleNamespace(params=SimpleNamespace(max_travel=.05)))
        masks=np.array([np.arange(38)<2,(np.arange(38)>=2)&(np.arange(38)<4)])
        task=SimpleNamespace(prev=np.zeros((2,38)),env=env,opening_wrist_gain=1.,receiver_cables=masks)
        raw=np.zeros((2,ACTIONS+2))
        raw[:,ACTIONS:]=[.4,-.3]
        cables,_=commands_for_frame(task,np.array([0,1]),np.array([5.,5.]),[np.zeros((1,38))]*2,
                                    raw,np.zeros((2,19)))
        np.testing.assert_allclose(cables[0],0.)
        np.testing.assert_allclose(cables[1,:4],.008*np.tanh([.4,.4,-.3,-.3]))
        np.testing.assert_allclose(cables[1,4:],0.)

    def test_screened_wrist_gains_only_change_the_wrist_in_each_world(self):
        mask=np.arange(38)<4
        t=SimpleNamespace(prev=np.full((3,38),.01),opening_wrist_gain=np.array([.45,.7,1.]),wrist_cables=mask,
                          env=SimpleNamespace(n=3,drive=SimpleNamespace(params=SimpleNamespace(max_travel=.05))))
        motors,_=commands_for_frame(t,np.ones(3,int),np.zeros(3),[np.full((1,38),.01)]*2,
                                    np.zeros((3,ACTIONS)),np.zeros((3,19)))
        np.testing.assert_allclose(motors[:,0],[.0045,.007,.01])
        np.testing.assert_allclose(motors[:,4:],.01)

    def test_middle_and_ring_must_oppose_on_either_initial_coin_face(self):
        positive, negative = np.zeros((4,7)), np.zeros((4,7))
        positive[:2,1] = negative[2:,1] = .02
        positive[0,2] = negative[1,2] = negative[2,2] = positive[3,2] = .03
        origin, face, pose = np.zeros((4,3)), np.zeros((4,3)), np.zeros((4,6))
        pose[:,1] = -14.
        face[:,1] = pose[:,5] = 1.
        score, wrong = receiver_face_score(positive,negative,np.array([1,1,-1,-1]),origin,face,pose)
        np.testing.assert_allclose(wrong, [1,0,1,0])
        self.assertGreater(score[1],score[0])
        np.testing.assert_allclose(score[:2],score[2:])
