"""Wave-knob teacher for the runtime compiler model (RUNTIME-DESIGN.md §3). NumPy only.

The teacher maps eight knob values c in [-1, 1]^8 (and a pitch q) to unconstrained sound
coordinates u*(c, q). It works on any `space` object with:

    space.K                       number of free coordinates (linked parameter groups)
    space.u0                      [K] the authored sound
    space.u_bounds()              ([K], [K]) lower/upper bounds in u
    space.measure(u, pitch)       (values[8], valid[8]) descriptors of the native render
    space.jacobian(u, pitch)      (Jd [8,K], U [K,r], S [r], lam [K], free [K]) at u
    space.calibration             wave_features.Calibration (shared percentile space)

1. Single-knob paths: from u0, integrate the main-direction teacher of knob k towards the
   descriptor value whose percentile is clip(P(d0) + gain * c), for c = +1 and -1, with
   re-linearisation every step and coordinates that would leave their bounds frozen.
2. Combination: u_c = u0 + sum_k (path_k(c_k) - u0), then one Gauss-Newton step in the
   metric M on the turned descriptors only (percentile units), then clip and measure.
"""
import math

import numpy as np

from . import wave_features as wf

GAIN = wf.DEFAULT_GAIN


def _inverse_percentile(calibration, k, percentile):
    q = np.asarray(calibration.quantiles[k])
    return float(np.interp(np.clip(percentile, 0, 1), np.linspace(0, 1, q.size), q))


def percentile_slope(calibration, values, eps=1e-3):
    """d(percentile)/d(descriptor) per descriptor, by a symmetric difference of the CDF."""
    values = np.asarray(values, dtype=np.float64)
    scale = np.array([max(abs(q[-1] - q[0]), 1e-9) for q in calibration.quantiles]) * eps
    up = calibration.percentile(values + scale)
    down = calibration.percentile(values - scale)
    return (up - down) / (2 * scale)


def _directions(space, u, pitch, *, hold_others=0.0):
    Jd, U, S, lam, free = space.jacobian(u, pitch)
    directions, active = wf.teacher_directions(Jd, U, S, lam, free, hold_others=hold_others)
    return directions, active, (Jd, U, S, lam, free)


def knob_path(space, pitch, k, sign, *, steps=8, d0=None, hold_others=0.0):
    """Path [steps + 1, K] for knob k at c = sign (+1 or -1); stops early when blocked.

    Returns (path, reached) where reached in [0, 1] is the fraction of the requested
    descriptor move the integration could follow before the knob became inactive or every
    useful coordinate hit a bound. Path points beyond that repeat the last point, so
    path_k(c) interpolates to a held value instead of extrapolating.
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    low, high = space.u_bounds()
    if d0 is None:
        d0, _ = space.measure(space.u0, pitch)
    p0 = float(space.calibration.percentile(d0)[k])
    goal = _inverse_percentile(space.calibration, k, p0 + GAIN * sign)
    amount = goal - float(d0[k])
    u = np.asarray(space.u0, dtype=np.float64).copy()
    path, reached = [u.copy()], 0.0
    if abs(amount) < 1e-12:
        return np.repeat(u[None], steps + 1, axis=0), 0.0
    for _ in range(steps):
        Jd, U, S, lam, free = space.jacobian(u, pitch)
        free = np.asarray(free, dtype=bool).copy()
        for _attempt in range(u.size + 1):
            directions, active = wf.teacher_directions(Jd, U, S, lam, free, hold_others=hold_others)
            if not active[k]:
                break
            move = (amount / steps) * directions[:, k]
            blocked = free & (((u >= high - 1e-12) & (move > 0)) | ((u <= low + 1e-12) & (move < 0)))
            if not blocked.any():
                break
            free &= ~blocked
        else:
            active = np.zeros(8, dtype=bool)
        if not active[k]:
            break
        proposed = np.clip(u + move, low, high)
        full = np.linalg.norm(move)
        done = np.linalg.norm(proposed - u) / full if full > 0 else 0.0
        u = proposed
        path.append(u.copy())
        reached += done / steps
        if done < 0.5:
            break
    while len(path) < steps + 1:
        path.append(path[-1].copy())
    return np.array(path), float(min(reached, 1.0))


def knob_paths(space, pitch, *, steps=8, hold_others=0.0):
    """All single-knob paths at one pitch: {(k, sign): (path, reached)} plus d0 and valid."""
    d0, valid = space.measure(space.u0, pitch)
    paths = {}
    for k in range(8):
        for sign in (1, -1):
            if not valid[k]:
                paths[(k, sign)] = (np.repeat(np.asarray(space.u0, float)[None], steps + 1, axis=0), 0.0)
                continue
            paths[(k, sign)] = knob_path(space, pitch, k, sign, steps=steps, d0=d0, hold_others=hold_others)
    return {"pitch": pitch, "d0": d0, "valid": valid, "paths": paths, "steps": steps}


def path_point(path, c):
    """Linear interpolation along a path at |c| in [0, 1]."""
    steps = path.shape[0] - 1
    s = min(abs(float(c)), 1.0) * steps
    i = min(int(math.floor(s)), steps - 1)
    return path[i] + (s - i) * (path[i + 1] - path[i])


def compose(table, u0, c):
    """First-order superposition of the single-knob paths."""
    u = np.asarray(u0, dtype=np.float64).copy()
    for k in range(8):
        if c[k] != 0:
            path, _ = table["paths"][(k, 1 if c[k] > 0 else -1)]
            u += path_point(path, c[k]) - u0
    return u


def reachable_target(table, calibration, c):
    """Percentile targets scaled by how far each single-knob path could actually go.

    A knob whose path stopped at 40 % of its requested move is asked for 40 % of the move at
    |c| = 1, so the correction does not distort the sound chasing an unreachable target.
    Returns (target [8], turned [8]); knobs with no reachable move are not turned.
    """
    c = np.asarray(c, dtype=np.float64)
    reach = np.array([table["paths"][(k, 1 if c[k] >= 0 else -1)][1] for k in range(8)])
    p0 = calibration.percentile(table["d0"])
    turned = (np.abs(c) > 1e-6) & np.asarray(table["valid"], bool) & (reach > 0)
    return np.clip(p0 + GAIN * c * reach, 0, 1), turned


def gauss_newton(space, u, pitch, c, table, jacobian, *, epsilon=1e-4):
    """One metric-constrained step on the turned descriptors, in percentile units.

    e = target - P(d(u)); J_P = diag(dP/dd) Jd; delta = M^-1 J^T (J M^-1 J^T + eps I)^-1 e.
    Only turned, valid descriptors are constrained; the others follow freely.
    Returns (u_corrected, percentile error before, measured values at u).
    """
    Jd, U, S, lam, free = jacobian
    free = np.asarray(free, dtype=bool)
    values, valid = space.measure(u, pitch)
    p = space.calibration.percentile(values)
    target, turned = reachable_target(table, space.calibration, c)
    turned &= np.asarray(valid, bool)
    error = np.where(turned, target - p, 0.0)
    if not turned.any():
        return u, error, values
    slope = percentile_slope(space.calibration, values)
    J = (slope[:, None] * Jd)[turned][:, free]
    rhs = error[turned]
    Minv_Jt = wf._solve(lam[free], U[free], S, J.T)            # [K_free, t]
    gram = J @ Minv_Jt + epsilon * np.eye(J.shape[0])
    delta = np.zeros_like(u)
    delta[free] = Minv_Jt @ np.linalg.solve(gram, rhs)
    low, high = space.u_bounds()
    return np.clip(u + delta, low, high), error, values


def teacher_point(space, table, c, jacobian0, *, correct=True):
    """u*(c) at the table's pitch, its residual percentile error and a sample weight."""
    c = np.clip(np.asarray(c, dtype=np.float64), -1, 1)
    low, high = space.u_bounds()
    u = np.clip(compose(table, space.u0, c), low, high)
    if not np.any(np.abs(c) > 1e-6):
        return u, np.zeros(8), 1.0
    if correct:
        u, _, _ = gauss_newton(space, u, table["pitch"], c, table, jacobian0)
    values, valid = space.measure(u, table["pitch"])
    target, turned = reachable_target(table, space.calibration, c)
    turned &= np.asarray(valid, bool)
    residual = np.where(turned, target - space.calibration.percentile(values), 0.0)
    weight = 1.0 / (1.0 + float(np.abs(residual).max(initial=0.0)) / 0.05)
    return u, residual, weight


def direction_agreement(tables, space):
    """Smallest cosine between the u0 teacher directions of each knob across pitches.

    Used to decide whether the runtime model needs MIDI pitch (RUNTIME-DESIGN.md §3.3).
    Returns (min cosine over active knobs, per-knob minimum, max endpoint spread in u).
    """
    per_knob = np.ones(8)
    spread = 0.0
    for k in range(8):
        vectors, ends = [], []
        for table in tables:
            path, reached = table["paths"][(k, 1)]
            step = path[1] - path[0]
            if reached > 0 and np.linalg.norm(step) > 0:
                vectors.append(step / np.linalg.norm(step))
                ends.append(path[-1])
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                per_knob[k] = min(per_knob[k], float(vectors[i] @ vectors[j]))
                spread = max(spread, float(np.abs(ends[i] - ends[j]).max()))
    return float(per_knob.min()), per_knob, spread


def sample_knobs(rng, count, *, zero_fraction=0.2, max_turned=4):
    """Knob vectors for the teacher pool: some all-zero, others 1..max_turned knobs turned."""
    out = np.zeros((count, 8))
    for i in range(count):
        if rng.random() < zero_fraction:
            continue
        turned = rng.choice(8, size=rng.integers(1, max_turned + 1), replace=False)
        out[i, turned] = rng.uniform(-1, 1, turned.size)
    return out
