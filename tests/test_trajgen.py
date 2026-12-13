"""Fast time-law tests and optional real MuJoCo fixture smoke test."""
import unittest
import numpy as np

from src.trajgen.path import direction, normalized_effort, stroke_state, total_stroke


class TimeLawTest(unittest.TestCase):
    def test_endpoints(self):
        L,T,B=.24,.30,.12
        np.testing.assert_allclose(stroke_state(0,L,T,B),[0,0,0])
        np.testing.assert_allclose(stroke_state(T,L,T,B),[L,2*L/T,0])
        np.testing.assert_allclose(stroke_state(T+B,L,T,B),[total_stroke(L,T,B),0,0],atol=1e-12)
        np.testing.assert_allclose(stroke_state(T+B+1,L,T,B),[total_stroke(L,T,B),0,0])

    def test_release_continuity(self):
        L,T,B=.24,.30,.12
        np.testing.assert_allclose(stroke_state(T-1e-9,L,T,B),stroke_state(T+1e-9,L,T,B),atol=1e-6)

    def test_derivatives(self):
        L,T,B=.24,.30,.12
        h=1e-6
        for t in (.03,.15,.29,.31,.36,.41):
            s,v,a=stroke_state(t,L,T,B)
            prev,nxt=np.array(stroke_state(t-h,L,T,B)),np.array(stroke_state(t+h,L,T,B))
            np.testing.assert_allclose((nxt[:2]-prev[:2])/(2*h),[v,a],rtol=1e-5,atol=1e-6)

    def test_direction_and_effort(self):
        np.testing.assert_allclose(direction(0),[1,0,0],atol=1e-12)
        np.testing.assert_allclose(direction(45),[2**-.5,0,2**-.5],atol=1e-12)
        self.assertAlmostEqual(normalized_effort([10,20],[20,20],.2),.25)

    def test_nonnegative_speed(self):
        states=np.array([stroke_state(t,.24,.30,.12) for t in np.linspace(0,.5,1001)])
        self.assertTrue(np.all(np.diff(states[:,0])>=-1e-12))
        self.assertTrue(np.all(states[:,1]>=-1e-12))


try:
    import mujoco
except ImportError:
    mujoco=None


@unittest.skipIf(mujoco is None,'MuJoCo not installed')
class FixtureTest(unittest.TestCase):
    def test_fixture_reference_and_unconstrained_shot(self):
        from src.configuration import load_optimization,load_yaml,repo_path
        from src.kinematics import H1Kinematics
        from src.trajgen.fixed_base import make_model,active_names,activate_fixture
        cfg=load_yaml(repo_path('configs/trajgen/arm_only.yaml'))
        base=load_optimization();base['robot'].update(shot_mass_kg=4.,shot_diameter_m=.110)
        m=make_model(base,cfg);d=mujoco.MjData(m);kin=H1Kinematics(m,d)
        names,arm,fingers,locked=active_names(m)
        self.assertEqual((len(arm),len(fingers),len(locked)),(7,12,32))
        self.assertAlmostEqual(m.body_mass[kin.shot_body_id],4.)
        self.assertAlmostEqual(m.geom_size[m.geom('shot_geom').id,0],.055)
        d.qpos[:3]+=[.1,-.2,.4]
        d.qpos[3:7]=[np.cos(.2),0,0,np.sin(.2)]
        d.qpos[kin.act_qpos_adr[locked[0]]]=.1
        activate_fixture(m,d,kin,names,locked)
        self.assertEqual(int(np.count_nonzero(d.eq_active)),33)
        self.assertFalse(any(int(m.eq_obj1id[i])==kin.shot_body_id or int(m.eq_obj2id[i])==kin.shot_body_id
                             for i in range(m.neq) if m.eq_type[i]==mujoco.mjtEq.mjEQ_WELD))
        self.assertEqual(int(m.jnt_type[kin.shot_joint_id]),int(mujoco.mjtJoint.mjJNT_FREE))


if __name__=='__main__': unittest.main()
