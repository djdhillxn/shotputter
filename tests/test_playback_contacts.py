"""Measured support and contact-aware balance: numerical tests need no humanoid assets."""
from types import SimpleNamespace as NS
from unittest import TestCase, mock, skipUnless

import mujoco
import numpy as np

from src.playback import (BODY, BalanceFinisher, FootContactEstimator, FootSupport,
                          PlanFollower, contact_acceleration, project_support, support_boundary)


SETTINGS = {"enter_load_n": 25., "exit_load_n": 10., "min_contact_duration_s": .01,
            "touch_height_m": .0005, "support_height_m": .008}
# Contact-frame axes in world coordinates: normal z, tangent x, tangent y.
FRAME = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def foot(points=(), force=(0., 0., 0.), loaded=False, established=False, span=(0., 0.), has_area=False):
    return FootSupport(np.asarray(points, dtype=float).reshape(-1, 3), np.asarray(force, dtype=float),
                       None, loaded, established, np.asarray(span, dtype=float), has_area)


class MeasuredContactTests(TestCase):
    def setUp(self):
        self.d = NS(time=0., ncon=0, contact=[], xpos=np.zeros((2, 3)),
                    xmat=np.tile(np.eye(3).ravel(), (2, 1)))
        # The sole model's points, three per foot (the left foot's first), flat on the floor.
        self.sole = np.array([[.1, .04, 0.], [.1, -.04, 0.], [-.1, 0., 0.],
                              [.1, -.26, 0.], [.1, -.34, 0.], [-.1, -.3, 0.]])
        self.soles = NS(body={"left": 0, "right": 1}, geom={"left": 2, "right": 3}, per_foot=3,
                        points_world=lambda d: self.sole)
        self.e = FootContactEstimator(object(), self.d, self.soles, 1, SETTINGS)

    def sample(self, contacts, t):
        self.d.contact = [c for c, _ in contacts]
        self.d.ncon, self.d.time = len(contacts), t
        def get_force(m, d, i, out):
            out[:] = contacts[i][1]
        with mock.patch.object(mujoco, "mj_contactForce", side_effect=get_force, create=True) as fn:
            result = self.e.sample()
        return result, fn.call_count

    @staticmethod
    def contact(geom1=1, geom2=2, position=(.1, .2, 0.), force=(30., 0., 0., 0., 0., 0.), active=True):
        return (NS(geom1=geom1, geom2=geom2, pos=np.asarray(position),
                   frame=(FRAME if geom1 == 1 else np.diag([-1., -1., 1.]) @ FRAME).ravel(),
                   efc_address=0 if active else -1), np.asarray(force))

    def test_world_force_sign_and_cop_include_contact_moment(self):
        # Reversed geom order gives the same vertical force. Ignore unrelated and inactive contacts.
        contacts = [self.contact(force=(30., 2., 3., 0., 4., 5.)),
                    self.contact(geom1=3, geom2=1, position=(-.1, .2, 0.), force=(40., 2., 3., 0., 0., 0.)),
                    self.contact(active=False, force=(1000., 0., 0., 0., 0., 0.)),
                    self.contact(geom2=9), self.contact(geom1=2, geom2=3),
                    self.contact(force=(0., 100., 100., 0., 0., 0.))]
        measured, calls = self.sample(contacts, 0.)
        self.assertEqual(calls, 3)  # only active floor-foot pairs, including the zero-force pair
        left, right = measured['left'], measured['right']
        np.testing.assert_allclose(left.force, [2., 3., 30.])
        np.testing.assert_allclose(right.force, [2., -3., 40.])
        np.testing.assert_allclose(left.cop, [.1 - 5/30, .2 + 4/30])
        np.testing.assert_allclose(right.cop, [-.1, .2])
        self.assertTrue(left.loaded)
        self.assertFalse(left.established)
        # Its geometry is the sole model's (the foot's sole points on the floor), not MuJoCo's one contact.
        np.testing.assert_allclose(left.points, self.sole[:3])
        np.testing.assert_allclose(right.points, self.sole[3:])

    def test_geometry_from_the_sole_points_of_a_pushed_foot(self):
        """A foot the floor pushes touches it at its sole points within touch_height_m and spans its
        support with those within support_height_m, however few or many MuJoCo's contacts on it
        are; a foot the floor does not push has neither, wherever its sole points are."""
        self.sole[1, 2] = .004                           # 4 mm up: near the floor, not touching it
        self.sole[2, 2] = .02                            # 2 cm up: neither
        measured, _ = self.sample([self.contact(position=(.1, .04, 0.))], 0.)
        left, right = measured['left'], measured['right']
        np.testing.assert_allclose(left.points, self.sole[:1])
        np.testing.assert_allclose(left.span, [0., .08])
        self.assertFalse(left.has_area)
        self.assertEqual(len(right.points), 0)            # flat on the floor, but nothing pushes it
        np.testing.assert_array_equal(right.span, 0.)
        self.sole[2, 2] = 0.
        left = self.sample([self.contact(position=(.1, .04, 0.))], 0.)[0]['left']
        np.testing.assert_allclose(left.span, [.2, .08])
        self.assertTrue(left.has_area)

    def test_hysteresis_dwell_and_immediate_liftoff(self):
        def step(load, time):
            return self.sample([self.contact(force=(load, 0., 0., 0., 0., 0.))], time)[0]['left']
        self.assertFalse(step(24, 0.).loaded)
        self.assertTrue(step(25, .001).loaded)
        self.assertFalse(step(20, .010).established)
        self.assertTrue(step(20, .011).established)
        self.assertTrue(step(10, .012).loaded)
        self.assertFalse(step(9, .013).loaded)
        self.assertFalse(step(24, .014).loaded)
        self.assertTrue(step(30, .015).loaded)
        self.assertTrue(step(30, .025).established)
        unloaded = step(0, .0255)
        self.assertEqual(len(unloaded.points), 0)
        self.assertEqual(unloaded.load, 0)
        self.assertFalse(unloaded.established)
        self.assertFalse(step(30, .026).established)
        self.assertTrue(step(30, .04).established)
        self.assertFalse(step(30, .0).established)   # reset/rewind

    def test_foot_local_span_not_world_axis_aligned(self):
        self.d.xmat[0] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).ravel()
        self.sole[:3] = [[0., 0., 0.], [.04, 0., 0.], [.02, 0., 0.]]
        measured, _ = self.sample([self.contact(position=(0., .0, 0.))], 0.)
        np.testing.assert_allclose(measured['left'].span, [0., .04])

    def test_invalid_settings(self):
        for change in ({'exit_load_n': 0}, {'exit_load_n': 30},
                       {'enter_load_n': float('nan')}, {'min_contact_duration_s': -.01},
                       {'touch_height_m': 0.}, {'touch_height_m': .01}, {'support_height_m': float('nan')}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                FootContactEstimator(object(), self.d, self.soles, 1, dict(SETTINGS, **change))

    def test_tracker_preserves_plan_directions_and_gates_airborne_support(self):
        f = PlanFollower.__new__(PlanFollower)
        f._sim_steps, f.t_release = 1, 1.
        f.ctrl = NS(released=True, release_state=None)
        f.config = {'pd': {'min_support_span_m': .03}}
        f._plan_support = lambda t: {'left': (100., (True, True)), 'right': (200., (True, True))}
        measured = {'left': foot([[0,0,0], [0,.05,0]], [0,0,90], True, True, [0,.05]), 'right': foot()}
        self.assertEqual(f._actual_support(.5, measured), {'left': (100., (False, True)), 'right': (0., (False, False))})
        self.assertEqual(f._actual_support(1.1, measured), {'left': (90., (False, True)), 'right': (0., (False, False))})
        # A diagonal edge spans both axes but has no independent two-dimensional authority.
        measured['left'] = foot([[0,0,0], [.05,.05,0]], [0,0,90], True, True, [.05,.05])
        self.assertEqual(f._actual_support(1.1, measured)['left'][1], (False, False))
        measured['left'] = foot([[0,0,0], [.05,.05,0], [0,.05,0]], [0,0,90], True, True, [.05,.05], True)
        self.assertEqual(f._actual_support(1.1, measured)['left'][1], (True, True))

    def test_handover_requires_established_support_but_keeps_endpoint_policy(self):
        f = PlanFollower.__new__(PlanFollower)
        f._sim_steps, f.t_release, f.t_end = 1, 1., 3.
        f.ctrl = NS(released=True, release_state=None)
        f.finish = {'after_release_s': .25, 'max_com_speed_m_s': .25}
        f.soles = NS(per_foot=2, points_world=lambda d: np.zeros((4,3)))
        f.model, f.data, f.kin = object(), NS(subtree_linvel=np.zeros((1,3))), NS(pelvis_id=0)
        support = {'left': (100., (True, True)), 'right': (100., (True, True))}
        measured = {s: foot(force=[0,0,100], loaded=True, established=False) for s in support}
        self.assertFalse(f._ready_for_balance(1.5, support, measured))
        measured = {s: foot(force=[0,0,100], loaded=True, established=True) for s in support}
        with mock.patch.object(mujoco, 'mj_subtreeVel', create=True):
            self.assertTrue(f._ready_for_balance(1.5, support, measured))
        self.assertTrue(f._ready_for_balance(3., support, {}))


class ContactTaskTests(TestCase):
    def test_contact_acceleration_opposes_motion_and_caps_norm(self):
        np.testing.assert_allclose(contact_acceleration([.05, -.1, 99.], True, 20., 3.), [-1., 2., 0.])
        np.testing.assert_allclose(contact_acceleration([3., 4., 99.], True, 20., 3.), [-1.8, -2.4, 0.])
        np.testing.assert_array_equal(contact_acceleration([3., 4., 99.], False, 20., 3.), 0.)
        np.testing.assert_array_equal(contact_acceleration([3., 4., 99.], True, 0., 3.), 0.)
        np.testing.assert_array_equal(contact_acceleration([3., 4., 99.], True, 20., 0.), 0.)

    def test_tsid_rows_use_the_touching_points_and_full_point_velocity(self):
        n = 6 + BODY
        b = BalanceFinisher.__new__(BalanceFinisher)
        b.m = NS(nv=n+1, opt=NS(gravity=[0.,0.,-9.81]))
        b.d = NS(qpos=np.zeros(n+1), qvel=np.r_[np.zeros(n), .05],
                 qfrc_bias=np.zeros(n+1), qfrc_passive=np.zeros(n+1))
        b.soles = NS(per_foot=1, point_body=[0,1], body={'left':0, 'right':1},
                     points_world=lambda d: np.array([[1.,1.,.9],[2.,2.,.9]]))
        b.dofs = np.arange(n)
        b._diff, b._M = np.zeros(n+1), np.eye(n+1)
        b.reference = lambda t: (np.zeros(n+1), np.zeros(n), np.zeros(n))
        b.KP = b.KD = b.W_TRACK = np.ones(n)
        b.mass, b.W_CONTACT, b.W_FF = 70., 100., 3.
        b.W_COM = b.W_H = 0.
        b.tau_static, b.tau_max = np.zeros(BODY), np.ones(BODY)
        b.tau_min = -b.tau_max
        b.solver_tol, b.solver_max_iter = 1e-8, 300
        b.pyramid = np.array([[.7,-.7,0,0],[0,0,.7,-.7],[1,1,1,1]])
        b.contact_velocity_gain, b.max_contact_correction = 20., 3.
        b.solver = 'reduced_bvls'
        b._solve_reduced = mock.Mock(return_value=(np.zeros(BODY), None, None))
        point = np.array([.2,.1,.01])
        measured = {'left': foot([point], [0,0,100], True, True), 'right': foot()}
        def jac(m,d,jp,jr,p,body):
            jp[:,:3] = np.eye(3)
            jp[0,-1] = 1.  # full velocity includes a dof outside the reduced model
        def jacdot(m,d,jp,jr,p,body):
            jp[1,-1] = 2.
        with mock.patch.object(mujoco,'mj_jac',side_effect=jac,create=True) as j, \
             mock.patch.object(mujoco,'mj_jacDot',side_effect=jacdot,create=True), \
             mock.patch.object(mujoco,'mj_fullM',create=True), \
             mock.patch.object(mujoco,'mj_differentiatePos',create=True):
            b.torques(0., measured)
        _, _, G, A, rhs = b._solve_reduced.call_args.args
        self.assertEqual(G.shape, (n,4))  # one friction pyramid per touching point given, the airborne foot none
        np.testing.assert_allclose(G[:3], b.pyramid)
        np.testing.assert_allclose(j.call_args_list[0].args[4], point)
        np.testing.assert_allclose(rhs[-2], 100*np.array([-1.,-.1,0.]))
        self.assertEqual(A[-2].shape, (3,n+4))
        M, h = b._solve_reduced.call_args.args[:2]
        tau, a, beta = BalanceFinisher._solve_reduced(b, M, h, G, A, rhs)
        np.testing.assert_allclose(M @ a + h, np.r_[np.zeros(6), tau] + G @ beta, atol=1e-10)
        self.assertTrue(np.all(np.abs(tau) <= 1.) and np.all(beta >= 0.))
        # Airborne: no force coefficients at all, only the two lowering tasks.
        with mock.patch.object(mujoco,'mj_jac',side_effect=jac,create=True), \
             mock.patch.object(mujoco,'mj_jacDot',side_effect=jacdot,create=True), \
             mock.patch.object(mujoco,'mj_fullM',create=True), \
             mock.patch.object(mujoco,'mj_differentiatePos',create=True):
            b.torques(0., {'left':foot(), 'right':foot()})
        self.assertEqual(b._solve_reduced.call_args.args[2].shape, (n,0))

    def test_degenerate_cop_target_stays_in_the_support_region(self):
        b = BalanceFinisher.__new__(BalanceFinisher)
        b.m = NS(opt=NS(gravity=[0,0,-9.81]))
        b.d = NS(subtree_com=np.array([[.4,.3,1.]]), subtree_angmom=np.array([[.1,.2,.3]]))
        b.body, b.mass, b.tau_b, b.W_COM, b.W_H, b.COP_MARGIN = 0, 70., .25, 0., 10., .01
        b.pyramid = np.array([[.7,-.7,0,0],[0,0,.7,-.7],[1,1,1,1]])
        for points in (np.array([[.1,.2,0.]]), np.array([[.1,.2,0.],[.2,.2,0.],[.3,.2,0.]])):
            with mock.patch.object(mujoco,'mj_subtreeVel',create=True):
                _, rhs = b._centroidal_rows(points, 33, 0.)
            hdot = rhs[0] / b.W_H * b.mass
            cop = b.d.subtree_com[0,:2] - np.array([hdot[1],-hdot[0]])/(b.mass*9.81)
            np.testing.assert_allclose(cop, project_support(cop, points[:,:2]), atol=1e-12)
            self.assertAlmostEqual(hdot[2], -.3/.25)


class SupportProjectionTests(TestCase):
    def test_polygon_margin_and_projection(self):
        rect = np.array([[0.,0.],[.2,0.],[.2,.1],[0.,.1]])
        inset = support_boundary(rect,.01)
        np.testing.assert_allclose(inset.min(axis=0), [.02,.01])
        np.testing.assert_allclose(inset.max(axis=0), [.18,.09])
        np.testing.assert_allclose(project_support(np.array([.1,.05]), inset), [.1,.05])
        np.testing.assert_allclose(project_support(np.array([.3,.05]), inset), [.18,.05])
        np.testing.assert_allclose(project_support(np.array([.3,.2]), support_boundary(rect,.1)), [.1,.05])

    def test_degenerate_and_near_singular_geometry(self):
        np.testing.assert_allclose(project_support(np.array([2.,4.]), [[1.,1.]]), [1.,1.])
        np.testing.assert_allclose(project_support(np.array([2.,4.]), [[0.,0.],[1.,0.],[3.,0.]]), [2.,0.])
        np.testing.assert_allclose(project_support(np.array([2.,4.]), [[0.,0.],[0.,0.],[0.,0.]]), [0.,0.])
        nearly_line = np.array([[0.,0.],[1.,1e-14],[2.,0.]])
        got = project_support(np.array([1.,2.]), nearly_line)
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_allclose(got, [1.,0.], atol=1e-12)


@skipUnless(hasattr(mujoco, 'MjModel'), 'MuJoCo runtime unavailable')
class MuJoCoMeasuredContactTests(TestCase):
    def test_real_floor_contact_then_liftoff(self):
        # Standalone contact physics test; no H1 assets or IPOPT needed.
        m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="floor" type="plane" size="1 1 .1"/>
          <body name="left" pos="-.2 0 .045"><freejoint/><geom name="left_foot" type="box" size=".1 .05 .05" mass="10"/></body>
          <body name="right" pos=".2 0 .3"><freejoint/><geom name="right_foot" type="box" size=".1 .05 .05" mass="10"/></body>
        </worldbody></mujoco>''')
        d = mujoco.MjData(m)
        corners = np.array([[x, y, -.05] for x in (-.1, .1) for y in (-.05, .05)])   # each box's sole
        body = {s: m.body(s).id for s in ('left', 'right')}
        soles = NS(body=body, geom={s:m.geom(s+'_foot').id for s in ('left','right')}, per_foot=4,
                   points_world=lambda d: np.vstack([d.xpos[body[s]] + corners @ d.xmat[body[s]].reshape(3, 3).T
                                                     for s in ('left', 'right')]))
        mujoco.mj_forward(m,d)
        est = FootContactEstimator(m,d,soles,m.geom('floor').id,SETTINGS)
        measured = est.sample()
        self.assertGreater(measured['left'].load,25.)
        self.assertEqual(len(measured['left'].points),4)               # the whole sole, pressed 5 mm in
        np.testing.assert_allclose(measured['left'].span, [.2, .1])
        self.assertTrue(measured['left'].has_area)
        self.assertEqual(len(measured['right'].points),0)
        d.qpos[2] += .3
        mujoco.mj_forward(m,d)
        self.assertEqual(len(est.sample()['left'].points),0)
