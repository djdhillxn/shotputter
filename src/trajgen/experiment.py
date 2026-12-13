"""E0 campaign: prescribed path, torque-limited physical execution, shared start.

No plan/trajectory optimizer is called. The default initial pose uses the same static
stance initialization as the existing project; --start-run optionally uses only qpos[0]
and the measured cradle of a 4 kg archived plan, not its motion or torques.
"""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from ..configuration import load_optimization, load_yaml, repo_path
from ..controller import ThrowTrajectoryParams, WholeBodyShotPutController
from ..dynamics import urdf_velocity_limits
from ..shot import ballistic_flight
from ..traj_opt import keyframe_files, load_run
from ..utils import azimuth_deg, elevation_deg, min_jerk
from .fixed_base import active_names, activate_fixture, fixture_drift, make_model
from .inverse_kinematics import ArmPath, InfeasiblePath
from .path import normalized_effort


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def validate_settings(cfg):
    template = load_yaml(repo_path('configs/trajgen/arm_only.yaml'))
    if set(cfg) != set(template):
        raise ValueError(f'E0 settings: missing {sorted(set(template)-set(cfg))}, unknown {sorted(set(cfg)-set(template))}')
    angles = cfg['angles_deg']
    if len(angles) != 3 or len(set(angles)) != 3 or not all(np.isfinite(a) and 0 <= a < 90 for a in angles):
        raise ValueError('E0 needs three distinct elevations in [0,90) degrees')
    if cfg['shot_mass_kg'] != 4.0 or cfg['shot_diameter_m'] != 0.110:
        raise ValueError('This E0 protocol uses the same 4 kg, 110 mm shot as E1/E2')
    candidates = cfg['stroke_candidates_m']
    if not candidates or any(not np.isfinite(x) or x <= 0 for x in candidates) or any(a <= b for a,b in zip(candidates,candidates[1:])):
        raise ValueError('stroke_candidates_m must be positive and strictly descending')
    for key in template:
        if key in ('angles_deg','stroke_candidates_m','output_dir','azimuth_deg','pd_gain_scale'):
            continue
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if not np.isfinite(cfg['azimuth_deg']):
        raise ValueError('azimuth_deg must be finite')
    if cfg['pd_gain_scale'] is not None and (not np.isfinite(cfg['pd_gain_scale']) or cfg['pd_gain_scale'] <= 0):
        raise ValueError('pd_gain_scale must be positive or null')
    if not isinstance(cfg['ik_max_iterations'],int):
        raise ValueError('ik_max_iterations must be an integer')
    return cfg


def contact_bookkeeping(ctrl):
    """Initialize the existing controller's contact state after a saved-state restore.

    Mirrors reset()'s contact fields, without repositioning the free shot or solving
    another stance. Every subsequent step is WholeBodyShotPutController.apply_torques.
    """
    info = ctrl.shot_contact.summary()
    ctrl.shot_contact.check(info)
    ctrl.contact_info = info
    ctrl.released = ctrl.release_requested = False
    ctrl.release_command_time_s = ctrl.release_reason = ctrl.release_state = ctrl.physics_error = None
    ctrl.max_shot_penetration_m = info['max_penetration_m']
    ctrl.max_shot_robot_penetration_m = info['robot_penetration_m']
    ctrl.post_release_robot_contact = False
    ctrl.max_contact_substeps = 1
    ctrl.step_shot_penetration_m = ctrl.step_shot_robot_penetration_m = 0.0
    ctrl._was_carrying_shot = info['hand_normal_force_n'] > 1e-3
    ctrl._last_hand_contact_s = float(ctrl.data.time) if ctrl._was_carrying_shot else None
    ctrl.prev_wb_com = None


def cradle_center(ctrl):
    d, kin = ctrl.data, ctrl.kinematics
    w = kin.right_wrist_body_id
    pos,_ = kin.get_shot_state()
    return d.xmat[w].reshape(3,3).T@(pos-d.xpos[w])


class Experiment:
    def __init__(self, settings, base_config=None, start_run=None):
        self.cfg = validate_settings(settings)
        self.base = load_optimization(base_config)
        self.base['robot'].update(shot_mass_kg=settings['shot_mass_kg'],shot_diameter_m=settings['shot_diameter_m'],motor_strength=1.0)
        self.playback = self.base['playback']
        self.model = m = make_model(self.base,settings)
        self.data = d = mujoco.MjData(m)
        self.ctrl = ctrl = WholeBodyShotPutController(m,d)
        self.kin = kin = ctrl.kinematics
        self.names,self.arm,self.fingers,self.locked = active_names(m)
        self.adr,self.dofs = kin.act_qpos_adr[self.arm],kin.act_dof_adr[self.arm]
        self.finger_adr,self.finger_dofs = kin.act_qpos_adr[self.fingers],kin.act_dof_adr[self.fingers]
        self.wrist = kin.right_wrist_body_id
        self.dt = float(m.opt.timestep)
        self.caps = np.abs(m.actuator_ctrlrange[self.arm,1]).copy()
        if np.any(self.caps <= 0) or not np.allclose(m.actuator_ctrlrange[self.arm,0],-self.caps):
            raise ValueError('E0 requires the symmetric H1-2 motor torque limits')
        self.speed_caps = urdf_velocity_limits(m,kin)[self.arm]
        params = ThrowTrajectoryParams.from_config(keyframe_files(self.base)[0])
        if not params.settings['start_pose']['holding_shot']:
            raise ValueError('The E0 starting keyframe must hold the shot')
        if start_run is None:
            ctrl.reset(params)
            if ctrl.stance_solution is not None and not ctrl.stance_solution.success:
                raise RuntimeError('Initial stance solve failed; choose a valid 4 kg start-run or keyframe')
            self.source = keyframe_files(self.base)[0]
        else:
            start_run = Path(start_run)
            archived,cradle = load_run(start_run)
            if (float(archived['robot']['shot_mass_kg']) != 4.0 or float(archived['robot']['shot_diameter_m']) != .110
                    or archived['robot']['scene'] != self.base['robot']['scene']):
                raise ValueError('--start-run must use the same scene and 4 kg, 110 mm shot')
            with np.load(start_run/'plan.npz',allow_pickle=False) as plan:
                q = plan['qpos'][0].copy()
            if q.shape != d.qpos.shape or not np.all(np.isfinite(q)):
                raise ValueError('Archived initial pose does not match the scene')
            ctrl._configure_control(params.settings['controller'])
            d.qpos[:] = q
            d.qvel[:] = 0
            mujoco.mj_kinematics(m,d)
            d.qpos[2] -= ctrl.soles.lowest(m,d)
            mujoco.mj_kinematics(m,d)
            # Same initialization convention as PlanFollower._start_state.
            a = kin.shot_qpos_adr
            d.qpos[a:a+3] = d.xpos[self.wrist]+d.xmat[self.wrist].reshape(3,3)@np.asarray(cradle['center_in_wrist_m'])
            d.qpos[a+3:a+7] = d.xquat[self.wrist]
            mujoco.mj_forward(m,d)
            self.source = str(start_run.resolve())+' (initial pose and cradle only)'
        contact_bookkeeping(ctrl)
        self.fixture = activate_fixture(m,d,kin,self.names,self.locked)
        self.drift_limits = np.array([settings['fixture_max_translation_m'],settings['fixture_max_rotation_deg'],settings['fixture_max_joint_rad']])
        scale = settings['pd_gain_scale']
        if scale is None:
            scale = self.playback['pd']['gain_scale']
        self.kp,self.kd = ctrl.kp.copy(),ctrl.kd.copy()
        self.kp[self.arm] *= scale
        self.kd[self.arm] *= scale
        self.held = np.zeros(m.nu)
        ctrl._set_cupped_finger_angles(self.held)
        self.open = self.held.copy()
        ctrl._apply_named_pose(self.open,ctrl.control_settings['posture_defaults']['right_fingers_open'])
        self.center = cradle_center(ctrl)
        self.jac = np.zeros((3,m.nv))
        self.acc = np.zeros(m.nv)
        self.mass_acc = np.zeros(m.nv)
        self.initial_drift = np.zeros(3)
        self.settle()

    def torques(self,qref,dqref,ddqref,cart_acc,finger_target,finger_speed,carrying):
        """Feedforward from robot inertia/bias/passive terms + nominal shot force.

        Evaluated at the actual configuration; the nominal payload is used only in
        the command, never as an external force on the free shot. Fixture motors are zero.
        """
        m,d,kin = self.model,self.data,self.kin
        self.acc.fill(0)
        self.acc[self.dofs] = ddqref
        mujoco.mj_mulM(m,d,self.mass_acc,self.acc)
        ff = self.mass_acc+d.qfrc_bias-d.qfrc_passive
        if carrying:
            p = d.xpos[self.wrist]+d.xmat[self.wrist].reshape(3,3)@self.center
            mujoco.mj_jac(m,d,self.jac,None,p,self.wrist)
            ff = ff+self.jac.T@(kin.SHOT_MASS_KG*(cart_acc-m.opt.gravity))
        tau = np.zeros(m.nu)
        tau[self.arm] = (ff[self.dofs]+self.kp[self.arm]*(qref-d.qpos[self.adr])
                         +self.kd[self.arm]*(dqref-d.qvel[self.dofs]))
        tau[self.fingers] = (self.kp[self.fingers]*(finger_target-d.qpos[self.finger_adr])
                             +self.kd[self.fingers]*(finger_speed-d.qvel[self.finger_dofs]))
        return tau

    def settle(self):
        ctrl,d = self.ctrl,self.data
        q = d.qpos[self.adr].copy()
        zero = np.zeros(len(self.arm))
        for _ in range(int(np.ceil(self.cfg['settle_s']/self.dt))):
            tau = self.torques(q,zero,zero,np.zeros(3),self.held[self.fingers],np.zeros(len(self.fingers)),True)
            ctrl.apply_torques(tau)
            self.initial_drift = np.maximum(self.initial_drift,fixture_drift(d,self.fixture,self.kin,self.locked))
            if ctrl.released or ctrl.contact_info['floor_contact']:
                raise RuntimeError('Shot lost during common fixed-base settling; inspect the grasp')
        _,vel = self.kin.get_shot_state()
        if (ctrl.contact_info['hand_normal_force_n'] <= 1e-3 or np.linalg.norm(vel) > self.cfg['initial_shot_max_speed_m_s']):
            raise RuntimeError('The common initial grasp is not settled in physical contact')
        if np.any(self.initial_drift > self.drift_limits):
            raise RuntimeError(f'Fixture drift during settle: {self.initial_drift.tolist()} exceeds {self.drift_limits.tolist()}')
        # The only data reset here is the clock; the physical state is preserved.
        d.time = 0.0
        self.center = cradle_center(ctrl)
        contact_bookkeeping(ctrl)
        self.start = d.qpos.copy()
        self.snapshot = mujoco.MjData(self.model)
        mujoco.mj_copyData(self.snapshot,self.model,d)

    def preflight(self,out):
        """Choose a shared stroke using geometry and joint speed only, not measured distances."""
        log = []
        for length in self.cfg['stroke_candidates_m']:
            paths,failures = {},{}
            for angle in self.cfg['angles_deg']:
                try:
                    paths[angle] = ArmPath(self.ctrl,self.arm,self.start,self.center,angle,length,self.cfg)
                except InfeasiblePath as exc:
                    failures[str(angle)] = str(exc)
            log.append(dict(stroke_m=length,failures=failures,
                            feasible={str(a):p.diagnostics for a,p in paths.items()}))
            write_json(out/'preflight.json',log)
            if not failures:
                return length,paths
        raise RuntimeError(f'No common feasible path; see {out}/preflight.json. Adjust stroke/timing/initial pose together.')

    def run(self,angle,path,out):
        m,d,ctrl,kin = self.model,self.data,self.ctrl,self.kin
        cfg,dt = self.cfg,self.dt
        mujoco.mj_copyData(d,m,self.snapshot)
        contact_bookkeeping(ctrl)
        t_release,end = path.duration,path.end
        open_start = t_release-self.playback['release']['open_lead_s']
        open_s = self.playback['release']['finger_open_s']
        if open_start <= 0 or open_s <= 0:
            raise ValueError('Release opening must start after delivery begins')
        rows,frames,times = [],[d.qpos.copy()],[0.0]
        drift = self.initial_drift.copy()
        landing = first_floor = None
        error = None
        peak = np.zeros(len(self.arm))
        saturation = np.zeros(len(self.arm))
        max_track = np.zeros(len(self.arm))
        speed_ratio = 0.0
        effort = effort_to_release = 0.0
        pre_release_floor = False
        post_release_robot_contact = False
        for step in range(int(np.ceil((end+cfg['max_flight_s'])/dt))):
            t = float(d.time)
            qref,dqref,ddqref,cart_acc = path.reference(t)
            blend,rate = min_jerk((t-open_start)/open_s,open_s)
            finger_target = ((1-blend)*self.held+blend*self.open)[self.fingers]
            finger_speed = (rate*(self.open-self.held))[self.fingers]
            if t+1e-10 >= open_start and not ctrl.release_requested:
                ctrl.release_requested = True
                ctrl.release_command_time_s = t
            tau = self.torques(qref,dqref,ddqref,cart_acc,finger_target,finger_speed,not ctrl.released)
            try:
                ctrl.apply_torques(tau)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                break
            elapsed = float(d.time)-t
            pos,vel = kin.get_shot_state()
            actual = d.qfrc_actuator[self.dofs].copy()
            actual_q = d.qpos[self.adr].copy()
            actual_dq = d.qvel[self.dofs].copy()
            ref_now,_,_,_ = path.reference(float(d.time))
            drift = np.maximum(drift,fixture_drift(d,self.fixture,kin,self.locked))
            if t < end:
                width = min(elapsed,end-t)
                effort += normalized_effort(actual,self.caps,width)
                peak = np.maximum(peak,np.abs(actual))
                saturation += width*(np.abs(actual)>=.99*self.caps)
                max_track = np.maximum(max_track,np.abs(actual_q-ref_now))
                speed_ratio = max(speed_ratio,float(np.max(np.abs(actual_dq)/self.speed_caps)))
            # Actual-release interval, not planned release; capped at the motion window.
            cutoff = end if ctrl.release_state is None else min(end,ctrl.release_state.time_s)
            if t < cutoff:
                effort_to_release += normalized_effort(actual,self.caps,min(elapsed,cutoff-t))
            rows.append((float(d.time),pos.copy(),vel.copy(),actual_q,actual_dq,ref_now,actual,tau[self.arm].copy(),
                         ctrl.contact_info['hand_normal_force_n'],ctrl.contact_info['robot_contact_count'],ctrl.released))
            if step % self.playback['recording']['every_steps'] == 0:
                frames.append(d.qpos.copy()); times.append(float(d.time))
            if not ctrl.released and ctrl.contact_info['floor_contact']:
                pre_release_floor = True
            if ctrl.released and landing is None and pos[2] <= ctrl.shot_contact.radius_m+self.playback['judging']['landing_height_m']:
                # Identical height criterion to PlanFollower._landing (E1/E2).
                landing = (pos[:2].copy(),float(d.time))
            if ctrl.released and first_floor is None and ctrl.contact_info['floor_contact']:
                first_floor = (pos[:2].copy(),float(d.time))
            if ctrl.post_release_robot_contact and first_floor is None:
                post_release_robot_contact = True
            if np.any(drift > self.drift_limits):
                error = 'Fixture drift exceeds configured tolerance'
                break
            if float(d.time) >= end and first_floor is not None:
                break
            # Give the opened hand time to separate; do not force a release.
            if float(d.time) >= end+0.2 and not ctrl.released:
                break
        if not times or times[-1] < float(d.time)-1e-10:
            frames.append(d.qpos.copy()); times.append(float(d.time))
        rel = ctrl.release_state
        release = None
        ballistic = None
        landing_out = None
        radius = ctrl.shot_contact.radius_m
        circle = float(m.geom_size[m.geom('throwing_circle').id,0])
        if rel is not None:
            p,v = np.asarray(rel.pos_m),np.asarray(rel.vel_m_s)
            release = dict(time_s=float(rel.time_s),planned_time_s=t_release,
                           timing_error_s=float(rel.time_s-t_release),pos_m=p.tolist(),vel_m_s=v.tolist(),
                           speed_m_s=float(np.linalg.norm(v)),elevation_deg=elevation_deg(v),azimuth_deg=azimuth_deg(v),
                           height_m=float(p[2]),effective_height_m=float(p[2]-radius))
            flight,xy = ballistic_flight(p,v,abs(float(m.opt.gravity[2])),radius)
            ballistic = dict(flight_s=float(flight),xy_m=xy.tolist(),distance_past_rim_m=float(np.linalg.norm(xy)-circle),
                             horizontal_range_m=float(np.linalg.norm(xy-p[:2])))
            if landing is not None:
                xy,lt = landing
                sector = azimuth_deg(xy)
                landing_out = dict(measured=True,xy_m=xy.tolist(),time_s=lt,
                                   distance_past_rim_m=float(np.linalg.norm(xy)-circle),
                                   horizontal_range_m=float(np.linalg.norm(xy-p[:2])),sector_angle_deg=sector,
                                   inside_sector=bool(abs(sector)<=self.base['rules']['sector_half_angle_deg']),
                                   beyond_rim=bool(np.linalg.norm(xy)>circle),
                                   first_floor_contact=None if first_floor is None else dict(xy_m=first_floor[0].tolist(),time_s=first_floor[1]))
        reasons = []
        if error: reasons.append(error)
        if rel is None: reasons.append('no physical separation')
        elif ctrl.release_reason != 'commanded_release': reasons.append('premature grip loss')
        elif abs(release['timing_error_s']) > cfg['release_tolerance_s']: reasons.append('release outside E0 timing window')
        if pre_release_floor: reasons.append('floor contact before release')
        if landing is None or first_floor is None: reasons.append('no measured landing with floor contact')
        if post_release_robot_contact or ctrl.post_release_robot_contact: reasons.append('post-release robot contact')
        if float(d.time) < end-1e-9: reasons.append('motion window incomplete')
        if speed_ratio > 1.01: reasons.append('actual arm speed exceeds URDF limit by >1%')
        metrics = dict(angle_deg=angle,nominal_release_speed_m_s=2*path.length/path.duration,
                       stroke_m=path.length,delivery_s=path.duration,brake_s=path.brake,
                       initial_source=self.source,valid=not reasons,invalid_reasons=reasons,
                       release_reason=ctrl.release_reason,release=release,landing=landing_out,ballistic=ballistic,
                       effort_arm_s=effort,effort_to_release_arm_s=effort_to_release,
                       motion_window_complete=bool(float(d.time)>=end-1e-9),
                       peak_torque_nm=dict(zip([self.names[a] for a in self.arm],peak.tolist())),
                       peak_normalized_torque=float(np.max(peak/self.caps)),
                       saturation_s=dict(zip([self.names[a] for a in self.arm],saturation.tolist())),
                       max_tracking_error_rad=dict(zip([self.names[a] for a in self.arm],max_track.tolist())),
                       actual_max_speed_ratio=speed_ratio,fixture_max_translation_m=float(drift[0]),
                       fixture_max_rotation_deg=float(drift[1]),fixture_max_joint_rad=float(drift[2]),
                       max_shot_penetration_m=float(ctrl.max_shot_penetration_m),
                       post_release_robot_contact=bool(ctrl.post_release_robot_contact),ik=path.diagnostics,
                       elapsed_s=float(d.time))
        write_json(out/'metrics.json',metrics)
        self.save_trace(out,rows,frames,times)
        return metrics

    def save_trace(self,out,rows,frames,times):
        names = [self.names[a] for a in self.arm]
        fields = ['time_s',*[f'shot_{x}_m' for x in 'xyz'],*[f'shot_v{x}_m_s' for x in 'xyz']]
        for kind in ('q_rad','dq_rad_s','q_ref_rad','torque_nm','torque_requested_nm'):
            fields.extend(f'{n}:{kind}' for n in names)
        fields += ['hand_normal_force_n','robot_contact_count','released']
        with (out/'trace.csv').open('w',newline='') as f:
            writer = csv.writer(f); writer.writerow(fields)
            for t,p,v,q,dq,ref,actual,request,force,contacts,released in rows:
                writer.writerow([t,*p,*v,*q,*dq,*ref,*actual,*request,force,contacts,int(released)])
        np.savez_compressed(out/'rollout.npz',qpos=np.asarray(frames),t=np.asarray(times),arm_names=np.asarray(names),torque_caps_nm=self.caps)

    def pictures(self,path,out,metrics):
        from ..playback import save_pictures
        with np.load(out/'rollout.npz',allow_pickle=False) as archive:
            frames,times = archive['qpos'],archive['t']
        if len(times)<2: return
        land = metrics['landing']
        follower = SimpleNamespace(model=self.model,config=self.playback,times=times,frames=frames,hold_s=0.,
                                   t_release=path.duration,t_end=path.end,
                                   landing=None if land is None else np.asarray(land['xy_m']),
                                   landing_time=None if land is None else land['time_s'])
        save_pictures(follower,out,label=f'E0: {metrics["angle_deg"]}° prescribed delivery (fixed base)')
