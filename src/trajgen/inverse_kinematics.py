"""Sequential bounded damped least-squares IK for a straight shot-centre path."""
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .path import direction, stroke_state, total_stroke
from ..dynamics import urdf_velocity_limits


class InfeasiblePath(ValueError):
    pass


class ArmPath:
    def __init__(self, ctrl, arm, start, center, angle, length, settings):
        m, kin = ctrl.model, ctrl.kinematics
        self.m, self.arm, self.center = m, arm, np.array(center)
        self.adr, self.dofs = kin.act_qpos_adr[arm], kin.act_dof_adr[arm]
        self.wrist = kin.right_wrist_body_id
        self.start = start.copy()
        self.d = mujoco.MjData(m)  # IK never writes the execution state
        self.d.qpos[:] = start
        mujoco.mj_kinematics(m, self.d)
        self.rot = self.d.xmat[self.wrist].reshape(3,3).copy()
        self.p0 = self.point().copy()
        self.direction = direction(angle, settings['azimuth_deg'])
        self.length, self.duration, self.brake = length, settings['delivery_s'], settings['brake_s']
        self.settings = settings
        self.end = self.duration+self.brake
        ids = kin.act_joint_ids[arm]
        self.lo = m.jnt_range[ids,0]+settings['joint_margin_rad']
        self.hi = m.jnt_range[ids,1]-settings['joint_margin_rad']
        q0 = start[self.adr]
        if np.any(q0 < self.lo-0.005) or np.any(q0 > self.hi+0.005):
            raise InfeasiblePath('settled arm outside joint range')
        # The initial pose may sit on a margin; allow it, not motion past hard limits.
        self.lo = np.maximum(m.jnt_range[ids,0], np.minimum(q0,self.lo))
        self.hi = np.minimum(m.jnt_range[ids,1], np.maximum(q0,self.hi))
        self.jp, self.jr = np.zeros((3,m.nv)), np.zeros((3,m.nv))
        total = total_stroke(length,self.duration,self.brake)
        s = np.unique(np.r_[np.linspace(0,total,max(5,int(np.ceil(total/settings['ik_spacing_m']))+1)),length])
        qs = [q0.copy()]
        for arc in s[1:]:
            qs.append(self.solve(qs[-1], self.p0+arc*self.direction))
        self.spline = CubicSpline(s, np.array(qs), axis=0)
        self.check(ctrl, s)

    def point(self):
        return self.d.xpos[self.wrist]+self.d.xmat[self.wrist].reshape(3,3)@self.center

    def evaluate(self, q, target, jacobian=False):
        d, m, w = self.d, self.m, self.wrist
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(m,d)
        p = self.point()
        e = target-p
        er = Rotation.from_matrix(self.rot@d.xmat[w].reshape(3,3).T).as_rotvec()
        weight = self.settings['ik_orientation_weight_m']
        err = np.r_[e,weight*er]
        if not jacobian:
            return err
        mujoco.mj_comPos(m,d)
        mujoco.mj_jac(m,d,self.jp,self.jr,p,w)
        return err,np.vstack((self.jp[:,self.dofs],weight*self.jr[:,self.dofs]))

    def converged(self, err):
        return (np.linalg.norm(err[:3]) <= self.settings['ik_position_tol_m'] and
                np.linalg.norm(err[3:])/self.settings['ik_orientation_weight_m'] <= np.deg2rad(self.settings['ik_orientation_tol_deg']))

    def solve(self, seed, target):
        q = np.clip(seed,self.lo,self.hi)
        damping = self.settings['ik_damping']
        for _ in range(self.settings['ik_max_iterations']):
            err,J = self.evaluate(q,target,True)
            # Aim tighter than the acceptance criterion to limit spline derivative noise.
            if np.linalg.norm(err) < 2e-5:
                return q
            lo,hi = np.maximum(self.lo-q,-0.12),np.minimum(self.hi-q,0.12)
            # scipy requires strictly separated bounds even for a joint at a hard stop.
            delta = lsq_linear(np.vstack((J,damping*np.eye(len(q)))),np.r_[err,np.zeros(len(q))],
                               bounds=(lo,hi),lsmr_tol='auto').x
            norm = np.linalg.norm(err)
            for scale in (1.,0.5,0.25,0.125):
                nxt = np.clip(q+scale*delta,self.lo,self.hi)
                if np.linalg.norm(self.evaluate(nxt,target)) < norm-1e-9:
                    q = nxt
                    break
            else:
                break
        if self.converged(self.evaluate(q,target)):
            return q
        raise InfeasiblePath(f'IK residual at target {target.round(4).tolist()}')

    def reference(self,t):
        s,ds,dds = stroke_state(t,self.length,self.duration,self.brake)
        q = self.spline(s)
        dq = self.spline(s,1)*ds
        ddq = self.spline(s,2)*ds**2+self.spline(s,1)*dds
        return q,dq,ddq,self.direction*dds

    def check(self,ctrl, s):
        """Check all IK samples and midpoints, including the braking extension."""
        cfg, m, d = self.settings,self.m,self.d
        sm = ctrl.statics
        sm.center = self.center.copy()
        d.qpos[:] = self.start
        mujoco.mj_kinematics(m,d)
        # StanceModel uses an identical model copy; geom IDs are preserved.
        initial,_ = sm.clearances(d,True)
        names = [g[0] for g in sm.groups]
        if np.min(initial) < -cfg['max_initial_penetration_m']:
            raise InfeasiblePath(f'initial collision: {names[int(np.argmin(initial))]} ({np.min(initial):.4f} m)')
        threshold = np.minimum(initial,cfg['collision_margin_m'])-1e-4
        max_err = max_rot = 0.0
        min_gap = float('inf')
        for arc in np.sort(np.r_[s,(s[1:]+s[:-1])/2]):
            q = self.spline(arc)
            if np.any(q < self.lo-1e-6) or np.any(q > self.hi+1e-6):
                raise InfeasiblePath('interpolated joint range violation')
            err = self.evaluate(q,self.p0+arc*self.direction)
            if not self.converged(err):
                raise InfeasiblePath('interpolated Cartesian/orientation error')
            max_err=max(max_err,float(np.linalg.norm(err[:3])))
            max_rot=max(max_rot,float(np.rad2deg(np.linalg.norm(err[3:])/cfg['ik_orientation_weight_m'])))
            # Carry the nominal shot for a conservative clearance check even during braking.
            gaps,_ = sm.clearances(d,True)
            min_gap=min(min_gap,float(np.min(gaps)))
            if np.any(gaps < threshold):
                raise InfeasiblePath(f'clearance worsens at {names[int(np.argmin(gaps-threshold))]} (s={arc:.3f} m)')
        vmax = urdf_velocity_limits(m,ctrl.kinematics)[self.arm]
        # Bound samples at physics resolution, not just IK knots.
        times = np.linspace(0,self.end,int(np.ceil(self.end/m.opt.timestep))+1)
        peak = np.max([np.abs(self.reference(t)[1]) for t in times],axis=0)
        if np.any(peak > vmax):
            raise InfeasiblePath(f'URDF speed limit: max normalized reference speed {np.max(peak/vmax):.2f}')
        self.diagnostics = dict(max_position_error_m=max_err,max_orientation_error_deg=max_rot,
                                min_clearance_m=min_gap,max_reference_speed_ratio=float(np.max(peak/vmax)))
