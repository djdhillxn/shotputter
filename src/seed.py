"""Independent keyframe-based guides for the initial trajectory only."""

import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import lsq_linear
from scipy.sparse import block_diag, csr_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve


def path_progress(times, knots, blend):
    """Time on the keyframe path. Ease out of rest, matching physical-time
    slopes on both sides of the turn even when the step sizes differ.
    """
    t = times[:knots[-1]+1]
    s = np.interp(t, times[list(knots)], np.arange(len(knots)))
    u = s[:knots[1]+1].copy()
    s[:len(u)] = u*u*(2-u)
    if blend and len(knots) == 3:
        k = knots[1]
        left, right = max(0, k-6), min(k+6, knots[-1])
        a, b = np.diff(times[list(knots)])
        slopes = [(4*u[left]-3*u[left]**2)/a, 2/(a+b), 1/b]
        nodes = [left, k, right]
        s[left:right+1] = CubicHermiteSpline(t[nodes], s[nodes], slopes)(t[left:right+1])
    return s


def _smooth(t, width):
    """A time-domain averaging matrix on a nonuniform mesh."""
    dt = np.gradient(t)
    weights = np.exp(-.5*((t[:, None]-t)/width)**2)*dt
    return weights / weights.sum(axis=1, keepdims=True)


def _foot_targets(p, X, t, guide):
    """Flat footprints. Finish the step before the recovery load requirement.
    Vertical lift leads horizontal motion, then the order reverses at landing.
    """
    tm = p.tm
    start = tm.fk(X[0])
    left = tm.soles.center_world(start, "left")
    right = tm.soles.center_world(start, "right")
    # Shorten the wide opening stance to allow both hips to rotate within
    # their yaw limits. Keep the lead foot fixed throughout the motion.
    left[1] = .15
    right[:2] = left[:2] - [min(left[0]-right[0], .61), .3]
    left[2] = right[2] = 0.
    end = min(p.two_feet_from-2, p.N-p.rest_knots-1)
    begin = p.na + int(guide["lift_fraction"]*p.nb)
    step = guide["step_m"]
    if not step or end-begin < 6:
        step, u = 0., np.zeros_like(t)
    else:
        u = np.clip((t-t[begin])/(t[end]-t[begin]), 0., 1.)
    v = np.clip((u-.07)/.86, 0., 1.)
    blend = v**3*(10 + v*(-15+6*v))
    lift = .058*(4*u*(1-u))**3
    targets = []
    for side, center, yaw, sl in (
            ("left", left, np.full_like(t, -.17), slice(0, p.per_foot)),
            ("right", right, -.54 + (.35+.18*step)*blend, slice(p.per_foot, None))):
        points = tm.corner_local[sl] - tm.soles.center[side]
        c, s = np.cos(yaw), np.sin(yaw)
        result = np.broadcast_to(center, (len(t), len(points), 3)).copy()
        result[:, :, 0] += np.outer(c, points[:, 0]) - np.outer(s, points[:, 1])
        result[:, :, 1] += np.outer(s, points[:, 0]) + np.outer(c, points[:, 1])
        if side == "right":
            result[:, :, 0] += (step*blend)[:, None]
            result[:, :, 2] += lift[:, None]
        targets.append(result)
    feet = np.concatenate(targets, axis=1)
    # Leave room inside the planning circle for all vertices, including the toe.
    x, y = feet[:, :, 0], feet[:, :, 1]
    room = np.sqrt(np.maximum(0., (math.sqrt(p.limit_r2)-.01)**2-y*y))
    x += min(0., np.min(room-x))
    return feet


def _stencils(times):
    dt = np.diff(times)
    velocity = np.diff(np.eye(len(times)), axis=0)/dt[:, None]
    acceleration = np.vstack((2*velocity[0]/dt[0],
                              np.diff(velocity, axis=0)/np.gradient(times)[1:-1, None],
                              -2*velocity[-1]/dt[-1]))
    return velocity, acceleration


def _bounded_step(y, lo, hi, H, g):
    """Damped Gauss-Newton step. Redistribute after fixing saturated joints."""
    dx = np.zeros(y.size)
    free = np.ones(y.size, bool)
    H = H.tocsr()
    for _ in range(12):
        dx[free] = spsolve(H[free][:, free], (g-H @ dx)[free])
        trial = y+dx.reshape(y.shape)
        clipped = np.clip(trial, lo, hi)
        hit = free & (abs(trial-clipped).ravel() > 1e-10)
        if not hit.any():
            break
        dx[hit] = (clipped-y).ravel()[hit]
        free[hit] = False
        dx[free] = 0.
    return y + (clipped-y)/max(1., abs(clipped-y).max()/.35)


def _fit_feet(p, X, targets, t):
    """Damped two-leg IK with a floating pelvis. Smooth before the final
    projection so averaging cannot move a planted sole off its footprint.
    """
    tm = p.tm
    cols = np.array(tm.feet_x)
    lo, hi = p.lb[p.ix(0)[cols]]+.006, p.ub[p.ix(0)[cols]]-.006
    weights = np.where(cols < 3, 3., 1.)
    halves = (slice(0, p.per_foot), slice(p.per_foot, p.nc))
    # Fit all knots together. Independent IK can flip between valid knee
    # configurations and move the pelvis very abruptly during liftoff.
    times = t[:-p.rest_knots]
    n = len(times)
    _, acceleration = _stencils(times)
    scale = np.where(cols < 3, 6., np.where(cols < 6, 3., 1.))
    smoothness = kron(.115**4 * (acceleration.T @ acceleration), diags(scale**2), format="csr")
    prior = X[:n, cols].copy()
    # The original end pose was grounded on the old left footprint.
    # Move the pelvis guide between the new feet as the arms come to rest.
    u = np.clip((times-times[p.r])/(times[-1]-times[p.r]), 0., 1.)
    blend = u*u*(3-2*u)
    middle = targets[-1, :, :2].mean(axis=0)
    prior[:, :2] += blend[:, None]*(middle-prior[-1, :2])
    w = np.tile(weights**2, (n, 1))
    w[:, :2] *= 1+10*blend[:, None]
    w = w.ravel()
    y = prior.copy()
    for penalty in (5, 10, 20, 30, 50, 80, 120, 200, 300, 500, 750, 1000):
        jac, residuals = [], []
        for x, pose, goal in zip(X, y, targets):
            x[cols] = pose
            d = tm.fk(x, com=True)
            points = tm.corners(d)
            J = np.concatenate([tm.point_jacobians(d, tm.corner_body[sl.start], points[sl])
                                for sl in halves])
            jac.append(tm.to_pose(J, tm.euler_rates(x)).reshape(-1, len(x))[:, cols])
            residuals.append((goal-points).ravel())
        A = block_diag([csr_matrix(j) for j in jac], format="csr")
        H = smoothness + diags(w+(penalty*.09)**2) + penalty**2*(A.T @ A)
        g = w*(prior-y).ravel() - smoothness @ y.ravel() + penalty**2*(A.T @ np.ravel(residuals))
        y = _bounded_step(y, lo, hi, H, g)
    X[:n, cols] = y
    # Remove the small residual of the last soft fit without adding
    # any joint outside its box.
    for x, goal in zip(X[:n], targets):
        for _ in range(8):
            d = tm.fk(x, com=True)
            points = tm.corners(d)
            error = (goal-points).ravel()
            if abs(error).max() < 1e-12:
                break
            J = np.concatenate([tm.point_jacobians(d, tm.corner_body[sl.start], points[sl])
                                for sl in halves])
            J = tm.to_pose(J, tm.euler_rates(x)).reshape(-1, len(x))[:, cols]
            delta = lsq_linear(np.vstack((J, .001*np.eye(len(cols)))), np.r_[error, np.zeros(len(cols))],
                               bounds=(lo-x[cols]-.001, hi-x[cols]+.001), method="bvls")
            x[cols] += delta.x
    X[n:, cols] = X[n-1, cols]


def _clear_arms(p, X, t):
    """Spread active witness-point corrections over nearby knots, keeping
    the feet fixed. Recompute closest pairs as the arms move.
    """
    tm = p.tm
    arms = np.setdiff1d(np.arange(6, X.shape[1]), tm.feet_x)
    lo, hi = p.lb[p.ix(0)[arms]]+.006, p.ub[p.ix(0)[arms]]-.006
    kernel = _smooth(t, .028)
    for _ in range(12):
        update = np.zeros_like(X[:, arms])
        for k, x in enumerate(X):
            d = tm.fk(x, com=True)
            gap, witness = tm.clearances(d, k < p.r)
            for i in np.flatnonzero(gap < tm.group_margin+.003):
                if witness[i] is None:
                    continue
                normal, a, _, pa, b, _, pb = witness[i]
                row = normal @ (tm.point_jacobian(d, pb, b) - tm.point_jacobian(d, pa, a))[:, arms]
                need = tm.group_margin[i]+.004-gap[i]-row @ update[k]
                update[k] += row*max(0., need)/max(row @ row, .001)
        if not update.any():
            break
        X[:, arms] = np.clip(X[:, arms]+kernel @ update, lo, hi)


def _guide_release(p, X, t, dur, guide):
    """Fit the actual backward release stencil with a joint speed penalty.
    A smooth correction extends on both sides of release so the arm
    continues moving as it brakes. The solver has no release-speed target.
    """
    tm, r = p.tm, p.r
    cols = np.array([i for i in tm.hand_x if i >= 6])
    speed = guide["speed_m_s"] * math.sqrt(4./tm.shot_mass)
    theta = math.radians(guide["elevation_deg"])
    direction = np.array([math.cos(theta), 0., math.sin(theta)])
    if p.kind == "target_distance":
        # Aim down the sector from the current release point, toward the
        # target circle. Solve the ballistic equation for this elevation.
        pos = tm.shot_point(tm.fk(X[r]))
        goal = tm.circle_r + p.cfg["objective"]["target_distance_m"]
        delta = np.array([goal, 0.])-pos[:2]
        span = np.linalg.norm(delta)
        if span > 1e-6:
            direction[:2] = math.cos(theta)*delta/span
            speed = math.sqrt(tm.g/(2*max(.01, pos[2]-tm.shot_radius+span*math.tan(theta))))*span/math.cos(theta)
    # Penalize acceleration of both the arm and the carried shot. Include
    # the first part of recovery in the arm fit to avoid a reversal at r.
    times = t[:-p.rest_knots]
    n = len(times)
    velocity, acceleration = _stencils(times)
    prior = X[:n, cols].copy()
    y = prior.copy()
    lower, upper = p.lb[p.ix(0)[cols]]+.02, p.ub[p.ix(0)[cols]]-.02
    vmax = .9*p.vlim[cols-6]
    V = kron(velocity, diags(1/vmax), format="csr")
    Q = kron(.085**4*(acceleration.T @ acceleration), eye(len(cols)), format="csr")
    release_pos = tm.shot_point(tm.fk(X[r]))
    shot = kron(np.vstack((.024*acceleration[:r, :r+1], 7*velocity[r-1, :r+1],
                           7*np.eye(r+1)[-1])), eye(3), format="csr")
    target = np.r_[np.zeros(3*r), 7*(speed*direction-.5*(t[r]-t[r-1])*tm.gravity), 7*release_pos]
    for iteration in range(12):
        X[:n, cols] = y
        jac, points = [], []
        for x in X[:r+1]:
            d = tm.fk(x, com=True)
            points.append(tm.shot_point(d))
            jac.append(tm.shot_jacobians(d)[0][:, cols])
        A = shot @ block_diag([csr_matrix(j) for j in jac], format="csr")
        A.resize((len(target), y.size))
        v = V @ y.ravel()
        over = abs(v) > 1.
        S = 10*V[over]
        H = Q + 2*eye(y.size) + A.T @ A + S.T @ S
        g = (prior-y).ravel() - Q @ y.ravel() + A.T @ (target-shot @ np.ravel(points))
        g -= S.T @ (10*(v[over]-np.sign(v[over])))
        if iteration >= 3 and p.n_sep and r+p.n_sep < n:
            # Linearize the same ball/hand separation rows used by the NLP.
            terms = {}
            for k in range(r-1, r+p.n_sep+1):
                d = tm.fk(X[k], com=True)
                J, R = tm.shot_jacobians(d)
                E = tm.euler_rates(X[k])
                terms[k] = dict(Jshot=tm.to_pose(J, E), Jrw=tm.to_pose(R, E),
                                Rw=d.xmat[tm.wrist].reshape(3, 3).copy(), shot=tm.shot_point(d))
            gap, derivative = p._release_block(X, dur, terms, True)
            rows = np.arange(2, 2+p.n_sep*p.nw)
            rows = rows[gap[rows] < .003]
            if len(rows):
                # The two duration columns between (r-1, r) and recovery are fixed.
                indices = np.concatenate([i*len(X[0])+cols+(2 if i >= 2 else 0)
                                          for i in range(p.n_sep+2)])
                B = np.zeros((len(rows), y.size))
                B[:, (r-1)*len(cols):(r+p.n_sep+1)*len(cols)] = derivative[np.ix_(rows, indices)]
                B = csr_matrix(B)
                H += 900*(B.T @ B)
                g += 900*(B.T @ (.003-gap[rows]))
        y = _bounded_step(y, lower, upper, H, g)
    # A last linear projection enforces the rate box even if a soft speed
    # penalty was still active. Contract about the opening joint angles,
    # preserving bounds and the stationary endpoint.
    fraction = np.max(abs(velocity @ y)/p.vlim[cols-6], axis=0)
    X[:n, cols] = y[0] + (y-y[0])/np.maximum(1., fraction/.97)
    X[n:, cols] = X[n-1, cols]


def shape_motion(p, X, dur, index):
    """Produce one of the configured stance and release guides."""
    guides = p.cfg["initial_guess"]["guides"]
    guide = guides[index % len(guides)]
    t = p.times(dur)
    targets = _foot_targets(p, X, t, guide)
    _fit_feet(p, X, targets, t)
    upper = np.setdiff1d(np.arange(X.shape[1]), p.tm.feet_x)
    X[:, upper] = _smooth(t, .03) @ X[:, upper]
    _guide_release(p, X, t, dur, guide)
    _clear_arms(p, X, t)
    X[-p.rest_knots:] = X[-p.rest_knots-1]
    return guide
