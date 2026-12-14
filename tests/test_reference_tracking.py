"""Package C: measured-pose IK and reference derivatives without physics assets."""
from unittest import TestCase, mock
from types import SimpleNamespace as NS

import mujoco
import numpy as np

from src.playback import BODY, BalanceFinisher, PlanFollower


class ReferenceTrackingTests(TestCase):
    def follower(self):
        f = PlanFollower.__new__(PlanFollower)
        f.q_lo, f.q_hi = -np.ones(BODY), np.ones(BODY)
        f.step_filter_s, f.step_rate = .025, 4.
        f._reset_step_reference()
        return f

    def test_ik_is_relative_to_measured_pose_and_blends_once(self):
        f = self.follower()
        for gain in (0., .5, 1.):
            result = f._step_ik_offset(np.array([.5]), np.array([.3]), np.array([.1]), gain)
            np.testing.assert_allclose(.5 + result, .5 - .1 * gain)
        np.testing.assert_allclose(f._step_ik_offset(np.array([0.]), np.array([.7]), np.array([1.]), .5), [.175])

    def test_actual_ik_path_uses_unweighted_cartesian_error(self):
        f = self.follower()
        f.step_gain, f.step_damping, f._sim_steps = .45, .05, 1
        f.t_release, f.t_end = 1., 3.
        f.ctrl = NS(released=True, release_state=None)
        f.model = NS(nv=12)
        f.kin, f.statics = NS(pelvis_id=0), NS(g=9.81)
        f.data = NS(subtree_com=np.array([[0.,0.,.9]]), subtree_linvel=np.zeros((1,3)),
                    xmat=np.tile(np.eye(3).ravel(), (2,1)))
        f.soles = NS(body={"left":0,"right":1}, center_world=lambda d,s: np.array([0., .3 if s=="left" else -.3, .1]))
        f.com_ref = lambda *args: np.zeros(2)
        f.spot = {"left":None,"right":None}
        f.sole_ref = {"right":lambda t: np.array([.1,-.3,.1])}
        f.sole_normal_ref = {"right":lambda t: np.array([0.,0.,1.])}
        f.circle_r = 1.
        f.leg_dofs = {"right":np.arange(6,12)}
        f.leg_slices = {"right":slice(6,12)}
        f._one_foot_down = lambda *args: ("left","right",.5)
        nominal, actual = np.zeros(BODY), np.zeros(BODY)
        nominal[6], actual[6] = .5, .3
        def jac(m,d,jp,jr,p,body):
            jp[0,6] = 1.
        with mock.patch.object(mujoco,"mj_subtreeVel",create=True), mock.patch.object(mujoco,"mj_jac",side_effect=jac,create=True):
            offset = f._swing_step_delta(1.5, {"left":(200.,),"right":(0.,)}, nominal, actual)
        self.assertAlmostEqual(offset[6], .5*(.3 + .1/(1+.05**2) - .5))
        np.testing.assert_array_equal(np.delete(offset,6), 0.)

    def test_position_filter_velocity_rate_and_decay(self):
        f = self.follower()
        desired = np.zeros(BODY)
        desired[6] = .35
        f._swing_step_delta = lambda *args: desired.copy()
        zero = np.zeros(BODY)
        pos, vel = f._swing_reference(1., None, zero, zero, zero)
        np.testing.assert_array_equal(pos, zero)
        np.testing.assert_array_equal(vel, zero)
        previous = pos
        for i in range(1, 201):
            t = 1. + .001*i
            if i == 101:
                desired[:] = 0.
            pos, vel = f._swing_reference(t, None, zero, zero, zero)
            np.testing.assert_allclose(vel, (pos-previous)/.001, atol=1e-10)
            self.assertLessEqual(np.max(np.abs(vel)), 4.+1e-10)
            np.testing.assert_array_equal(pos[:6], 0.)
            previous = pos
        self.assertLess(pos[6], .04)
        again = f._swing_reference(t, None, zero, zero, zero)
        np.testing.assert_array_equal(again[0], pos)
        np.testing.assert_array_equal(again[1], vel)
        pos, vel = f._swing_reference(0., None, zero, zero, zero)
        np.testing.assert_array_equal(pos, zero)
        np.testing.assert_array_equal(vel, zero)

    def test_joint_margin_no_windup_or_outward_velocity(self):
        f = self.follower()
        f._swing_step_delta = lambda *args: np.ones(BODY)*.35
        q = np.ones(BODY)*.979
        f._swing_reference(0., None, q, np.zeros(BODY), q)
        pos, vel = f._swing_reference(.01, None, q, np.ones(BODY), q)
        np.testing.assert_allclose(pos, .98)
        np.testing.assert_array_equal(vel, 0.)
        np.testing.assert_allclose(f._step_offset, .001)
        q = np.ones(BODY)*1.01
        pos, vel = f._swing_reference(.02, None, q, np.ones(BODY), q)
        np.testing.assert_allclose(pos, .98)
        np.testing.assert_array_equal(vel, 0.)

    def test_torques_use_corrected_position_and_velocity(self):
        f = self.follower()
        n = BODY + 2
        f.plan_time = lambda: 1.5
        f.t_release, f.t_end, f.open_lead_s = 1., 3., .005
        f.contact_estimator = NS(sample=lambda: {})
        f.finish_report, f._sim_steps = None, 1
        f._actual_support = lambda *args: {}
        f._ready_for_balance = lambda *args: False
        f.kin = NS(get_actuated_q_dq=lambda: (np.zeros(n), np.zeros(n)))
        f.model = NS(nu=n)
        f.fingers_held = f.fingers_open = f.fingers_touch = np.zeros(n)
        f.finger_open_s, f.grip_fade_s = .045, .01
        f.config = {"release":{"finger_open_s":.06}}
        f.ctrl = NS(release_requested=True, released=True, release_state=None)
        f.ref = lambda *args: np.zeros(BODY)
        f.tau_t, f.tau = [0.,3.], np.zeros((2,BODY))
        f._swing_reference = mock.Mock(return_value=(np.full(BODY,.1),np.full(BODY,.2)))
        f.kp, f.kd = np.full(n,2.), np.full(n,3.)
        f.balance = f.heading = False
        f._one_foot_down = lambda *args: None
        f.sole_margin = None
        np.testing.assert_allclose(f.torques()[:BODY], .8)
        f._swing_reference.assert_called_once()

    def test_easing_endpoints_and_analytic_derivatives(self):
        for T in (.3, 1., 2.):
            for brake in (.1, .25):
                v0, delta = np.array([.2,-.3,1.]), np.array([.4,.1,-.2])
                curve = lambda t: BalanceFinisher._ease_curve(t,T,brake,v0,delta)
                p,v,a = curve(0.)
                np.testing.assert_allclose(p,0.)
                np.testing.assert_allclose(v,v0)
                for t in (T, T+.01):
                    p,v,a = curve(t)
                    np.testing.assert_array_equal(p,delta)
                    np.testing.assert_array_equal(v,0.)
                    np.testing.assert_array_equal(a,0.)
                # acceleration tends to zero from the left, not just after the branch.
                self.assertLess(np.linalg.norm(curve(T-T*1e-8)[2]),1e-5)
                h = 1e-6
                for t in np.linspace(.05*T,.95*T,9):
                    p,v,a = curve(t)
                    plus,minus = curve(t+h),curve(t-h)
                    np.testing.assert_allclose(v,(plus[0]-minus[0])/(2*h),rtol=1e-6,atol=1e-8)
                    np.testing.assert_allclose(a,(plus[1]-minus[1])/(2*h),rtol=1e-6,atol=1e-8)
