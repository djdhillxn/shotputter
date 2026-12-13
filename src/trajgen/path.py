"""Analytic C2 delivery/braking time law; independent of MuJoCo."""
import numpy as np


def direction(elevation_deg, azimuth_deg=0.0):
    e, a = np.deg2rad([elevation_deg, azimuth_deg])
    return np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])


def stroke_state(t, length, duration, brake):
    """Arc length, velocity, acceleration. Release at duration, not at rest.

    Delivery: L(2u^3-u^4). Brake: velocity v_r*(1-3w^2+2w^3).
    Position, velocity and acceleration agree on both sides of release.
    """
    if min(length, duration, brake) <= 0:
        raise ValueError('length, duration and brake must be positive')
    if t <= 0:
        return 0.0, 0.0, 0.0
    if t < duration:
        u = t/duration
        return (length*(2*u**3-u**4), length/duration*(6*u**2-4*u**3),
                length/duration**2*(12*u-12*u**2))
    v = 2*length/duration
    w = min(1.0, (t-duration)/brake)
    return (length+v*brake*(w-w**3+0.5*w**4), v*(1-3*w**2+2*w**3),
            v/brake*(-6*w+6*w**2))


def total_stroke(length, duration, brake):
    return length*(1+brake/duration)


def normalized_effort(torque, caps, dt):
    """Sum of squared normalized torques integrated over sample intervals (s)."""
    return float(np.sum((np.asarray(torque)/np.asarray(caps))**2)*dt)
