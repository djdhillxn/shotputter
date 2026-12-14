"""Packages D/E: release references and recovery geometry, without simulator assets."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from src import traj_opt as T
from src.playback import PlanFollower


class ReleaseTests(TestCase):
    def follower(self):
        f = PlanFollower.__new__(PlanFollower)
        f.t_release, f.t_end, f.hold_s = 1., 3., .4
        f.open_lead_s, f.finger_open_s, f.grip_fade_s = .005, .045, .01
        f.fingers_held, f.fingers_touch, f.fingers_open = map(np.array, ([.3,.2], [.5,.4], [.0,.1]))
        f.ctrl = NS(released=False, release_requested=False, release_state=None, release_command_time_s=None)
        f.data = NS(time=1.395)
        return f

    def test_continuous_reference_and_grip_fade(self):
        f = self.follower()
        start = f.t_release - f.open_lead_s
        for t in (start-1e-8, start):
            pose, speed, weight = f._finger_reference(t)
            np.testing.assert_allclose(pose, f.fingers_touch, atol=1e-12)
            np.testing.assert_allclose(speed, 0, atol=1e-12)
            self.assertAlmostEqual(weight, 1.)
        self.assertTrue(f.ctrl.release_requested)
        self.assertEqual(f.ctrl.release_command_time_s, 1.395)
        self.assertAlmostEqual(f._finger_reference(start+.005)[2], .5)
        self.assertAlmostEqual(f._finger_reference(start+.010001)[2], 0.)
        for t in np.linspace(start+.001, start+.044, 15):
            h = 1e-7
            speed = f._finger_reference(t)[1]
            fd = (f._finger_reference(t+h)[0] - f._finger_reference(t-h)[0])/(2*h)
            np.testing.assert_allclose(speed, fd, atol=1e-7)
        pose, speed, weight = f._finger_reference(start+.05)
        np.testing.assert_allclose(pose, f.fingers_open)
        np.testing.assert_allclose(speed, 0.)
        self.assertEqual(weight, 0.)

    def test_measured_separation_cuts_grip_and_gates_recovery(self):
        f = self.follower()
        self.assertEqual(f._release_time(), np.inf)
        self.assertFalse(f._ready_for_balance(3., {}, {}))
        f._finger_reference(.995)
        f.ctrl.released = True
        f.ctrl.release_state = NS(time_s=1.402)
        self.assertAlmostEqual(f._release_time(), 1.002)
        self.assertEqual(f._finger_reference(1.002)[2], 0.)
        self.assertFalse(f._ready_for_balance(1.001, {}, {}))
        self.assertTrue(f._ready_for_balance(3., {}, {}))

    def test_early_grip_loss_does_not_become_commanded_release(self):
        f = self.follower()
        f.ctrl.released = True
        f.ctrl.release_state = NS(time_s=1.2)
        np.testing.assert_allclose(f._finger_reference(.8)[0], f.fingers_touch)
        self.assertEqual(f._finger_reference(.9)[2], 0.)
        np.testing.assert_allclose(f._finger_reference(1.2)[0], f.fingers_open)
        self.assertFalse(f.ctrl.release_requested)
        self.assertIsNone(f.ctrl.release_command_time_s)
        self.assertEqual(f._release_time(), 1.)

    def test_zero_fade_is_immediate(self):
        f = self.follower(); f.grip_fade_s = 0.
        self.assertEqual(f._finger_reference(.994)[2], 1.)
        self.assertEqual(f._finger_reference(.995)[2], 0.)


class RecoveryGeometryTests(TestCase):
    def problem(self):
        p = T.ThrowProblem.__new__(T.ThrowProblem)
        p.N, p.ns = 3, 2
        p.C = np.array([[.1,0,0],[0,.2,0],[0,.4,0]])
        p.off = {'x':0, 'dur':4*T.NX, 'beta':4*T.NX+3}
        p.capture_knots = [1,2,3]
        p.time_unit = T.TIME_UNIT_S
        p.tm = NS(g=9.81)
        return p

    def test_quadratic_exact_on_uneven_grid(self):
        p = self.problem(); dur = np.array([.3,.5,.9])
        t = p.times(dur)
        kt = [{'com':np.array([a*a, 2*a*a+3*a, .9])} for a in t]
        for k in (1,2):
            v, _, _ = p._capture_velocity(k, kt, dur)
            np.testing.assert_allclose(v,[2*t[k],4*t[k]+3,0],atol=1e-12)
        v,_,_ = p._capture_velocity(3,kt,dur)
        np.testing.assert_allclose(v,(kt[3]['com']-kt[2]['com'])/(t[3]-t[2]))

    def test_capture_block_jacobian_at_phase_boundary_and_terminal(self):
        p = self.problem()
        z = np.zeros(p.off['beta']+len(p.capture_knots)*p.ns)
        z[p.off['dur']:p.off['beta']] = [3.,5.,9.]
        for k in range(p.N+1):
            z[p.ix(k)[:3]] = [.02*k*k,.1*k,.9+.01*k]
        z[p.off['beta']:] = .5
        jc = np.zeros((3,T.NX)); jc[:,:3] = np.eye(3)
        js = np.tile(jc[None,:,:],(2,1,1))
        def evaluate(k,z,jac=False):
            kt=[]
            for i in range(p.N+1):
                c=z[p.ix(i)[:3]]
                kt.append({'com':c,'Jcom':jc,'S':c+np.array([[.1,.2,-.9],[-.1,-.2,-.9]]),'JS':js})
            return p._capture_block(k,z[p.off['dur']:p.off['beta']]*p.time_unit,z,kt,jac)
        for k in (1,2,3):
            cols,_ = p._capture_columns(k)
            _,j = evaluate(k,z,True)
            for i,c in enumerate(cols):
                plus,minus=z.copy(),z.copy(); plus[c]+=1e-7; minus[c]-=1e-7
                fd=(evaluate(k,plus)[0]-evaluate(k,minus)[0])/2e-7
                np.testing.assert_allclose(j[:,i],fd,atol=2e-8,rtol=1e-6)

    def test_terminal_tilt_world_up_jacobian(self):
        p = self.problem(); p.terminal_tilts=[('pelvis',.96),('torso',.94)]
        p.tm.pelvis,p.tm.torso=0,1
        p.tm.to_pose=T.StanceModel.to_pose; p.tm.euler_rates=T.StanceModel.euler_rates
        def state(x):
            R=Rotation.from_euler('ZYX',x[3:6]).as_matrix()
            A=Rotation.from_euler('Y',x[6]).as_matrix()
            return NS(xmat=np.array([R.ravel(),(R@A).ravel()]))
        def body_jac(d,body):
            R=d.xmat[0].reshape(3,3); J=np.zeros((3,T.NX)); J[:,3:6]=R
            if body==1: J[:,6]=R[:,1]
            return None,J
        p.tm.body_jacobians=body_jac
        x=np.zeros(T.NX); x[3:7]=[.7,.2,-.3,.13]
        values,j=p._terminal_tilt(state(x),x,True)
        self.assertAlmostEqual(values[0],np.cos(.2)*np.cos(.3))
        for i in range(T.NX):
            plus,minus=x.copy(),x.copy();plus[i]+=1e-7;minus[i]-=1e-7
            fd=(p._terminal_tilt(state(plus),plus,False)[0]-p._terminal_tilt(state(minus),minus,False)[0])/2e-7
            np.testing.assert_allclose(j[:,i],fd,atol=2e-8)

    def test_screening_reports_geometry_and_ignores_airborne_speed(self):
        p=self.problem();p.r,p.nc,p.per_foot,p.limit_r2=1,2,1,1.
        jp=np.zeros((1,3,T.NX));jp[0,0,6]=1.
        p.tm=NS(d=object(),groups=[('arms',),('shot-body',)],v_max=np.ones(T.BODY)*2,corner_body=[1,2],
                corners=lambda d: np.array([[1.01,0,-.002],[0,0,.2]]),
                clearances=lambda d,carry:(np.array([.006,-.003 if carry else .05]),None),
                point_jacobians=lambda d,body,points:jp*(1 if body==1 else 99))
        p._clearance_bounds=lambda k: ([0,1],np.array([.01,.01])) if k<1 else ([0],np.array([.005]))
        v=np.zeros(T.NX);v[6]=3.
        report={}
        T._screen_sample(p,v,np.array([[0,0,.1],[0,0,0.]]),0,.03,report)
        self.assertAlmostEqual(report['min_carried_shot_clearance_m']['value'],-.003)
        self.assertAlmostEqual(report['max_clearance_shortfall_m']['value'],.013)
        self.assertAlmostEqual(report['max_loaded_point_speed_m_s']['value'],3.)
        self.assertAlmostEqual(report['max_joint_speed_ratio']['value'],1.5)
        self.assertAlmostEqual(report['max_circle_excess_m']['value'],.01)
        self.assertAlmostEqual(report['min_sole_height_m']['value'],-.002)
        follow={}
        T._screen_sample(p,v,np.zeros((2,3)),1,.04,follow)
        self.assertNotIn('min_carried_shot_clearance_m',follow)
        self.assertNotIn('max_loaded_point_speed_m_s',follow)
        self.assertEqual(follow['max_clearance_shortfall_m']['value'],0.)

    def test_new_config_validation(self):
        for key in ('max_pelvis_tilt_deg','max_trunk_tilt_deg'):
            for bad in (True,0,90,float('nan')):
                cfg=T.default_config();cfg['finish'][key]=bad
                with self.assertRaises(ValueError): T.check_config(cfg)
        cfg=T.default_config();cfg['selection']['screen_between_knots']=1
        with self.assertRaises(ValueError): T.check_config(cfg)

    def test_terminal_tilt_gate_and_historical_compatibility(self):
        cfg = T.default_config()
        check = T.terminal_tilt_feasibility_ok
        self.assertTrue(check({}, {}))
        self.assertFalse(check(cfg, {}))
        self.assertTrue(check(cfg, {"end":{"pelvis_tilt_deg":15.,"trunk_tilt_deg":20.}}))
        self.assertFalse(check(cfg, {"end":{"pelvis_tilt_deg":16.,"trunk_tilt_deg":20.}}))
        self.assertFalse(check(cfg, {"end":{"pelvis_tilt_deg":15.,"trunk_tilt_deg":float("nan")}}))

    def test_screened_portfolio_keeps_nominal_and_prefers_geometry_in_one_slot(self):
        cfg = T.default_config()
        def unpack(z):
            X = np.zeros((3,T.NX)); X[:,0] = z[0]
            return X, np.zeros((2,T.BODY)), None, None, np.ones(3)
        p=NS(cfg=cfg,unpack=unpack,r=1,capture_knots=[],worst_violation=lambda z:0.)
        pool=[(5-i,i,np.array([.04*(i+1)])) for i in range(5)]
        seen=[]
        def screen(p,z):
            seen.append(z[0])
            phase={key:{"value":value} for key,value in (("max_clearance_shortfall_m",abs(z[0]-.12)),
                ("min_sole_height_m",0.),("max_circle_excess_m",0.),("max_joint_speed_ratio",1.))}
            return {"finite":True,"screening":{"phases":{"follow":phase}}}
        with patch.object(T,"timing",side_effect=lambda p,z:({}, {"trusted":True,"dynamics_error":{"follow":z[0]}})), \
             patch.object(T,"sampled_dynamics",side_effect=screen):
            result=T._candidate_portfolio(p,np.array([0.]),pool,3,.25)
        self.assertEqual(result[0][1:],(0,"objective"))
        self.assertEqual(result[1][1:],(2,"between_knots_screened"))
        self.assertEqual(len(seen),3)
