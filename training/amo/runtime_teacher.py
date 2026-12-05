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
2. Combination: u_c = u0 + sum_k (path_k(c_k) - u0), clipped. An optional Gauss-Newton step in
   the metric M on the turned descriptors (percentile units) exists, but is off by default: it
   made the teacher discontinuous in c (ill-conditioned Jacobians), which the model cannot learn.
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


def knob_path(space, pitch, k, sign, *, max_steps=24, max_step_fraction=0.1, d0=None,
              hold_others=0.0, tolerance=0.02):
    """Path for knob k at c = sign (+1 or -1), parametrised by measured progress.

    Each step follows the main-direction teacher of knob k towards the descriptor value whose
    percentile is clip(P(d0) + gain * sign), but no coordinate moves more than
    `max_step_fraction` of its span per step (trust region): where the descriptor is weakly
    sensitive the unit-move direction is huge, and an unlimited step would jump a coordinate to
    its bound for an almost-zero knob turn. Coordinates that would leave their bounds are frozen.
    After every step the render is measured and progress f = (P(d) - P0) / (goal - P0) recorded
    as a running maximum, so f is nondecreasing.

    Returns (fractions [n], points [n, K], reached) with fractions[0] = 0 at u0. `path_point`
    interpolates u at f = |c| and holds the last point beyond `reached`.
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    low, high = space.u_bounds()
    span = np.maximum(high - low, 1e-12)
    if d0 is None:
        d0, _ = space.measure(space.u0, pitch)
    p0 = float(space.calibration.percentile(d0)[k])
    goal_p = float(np.clip(p0 + GAIN * sign, 0, 1))
    u = np.asarray(space.u0, dtype=np.float64).copy()
    fractions, points = [0.0], [u.copy()]
    if abs(goal_p - p0) < 1e-6:
        return np.array(fractions), np.array(points), 0.0
    goal = _inverse_percentile(space.calibration, k, goal_p)
    best, stalled, current = 0.0, 0, float(d0[k])
    for step in range(max_steps):
        Jd, U, S, lam, free = space.jacobian(u, pitch)
        free = np.asarray(free, dtype=bool).copy()
        remaining = goal - current
        move, active = None, np.zeros(8, dtype=bool)
        for _attempt in range(u.size + 1):
            directions, active = wf.teacher_directions(Jd, U, S, lam, free, hold_others=hold_others)
            if not active[k]:
                break
            move = remaining * directions[:, k]
            blocked = free & (((u >= high - 1e-12) & (move > 0)) | ((u <= low + 1e-12) & (move < 0)))
            if not blocked.any():
                break
            free &= ~blocked
        if not active[k] or move is None:
            break
        scale = min(1.0, max_step_fraction / max(float(np.max(np.abs(move) / span)), 1e-12))
        proposed = np.clip(u + scale * move, low, high)
        if np.max(np.abs(proposed - u) / span) < 1e-6:
            break
        u = proposed
        values, valid = space.measure(u, pitch)
        if not valid[k]:
            break
        current = float(values[k])
        progress = (float(space.calibration.percentile(values)[k]) - p0) / (goal_p - p0)
        if progress > best + 1e-3:
            best, stalled = min(progress, 1.0), 0
            fractions.append(best)
            points.append(u.copy())
        else:
            stalled += 1
            if stalled >= 2:
                break
        if best >= 1.0 - tolerance:
            break
    return np.array(fractions), np.array(points), float(best)


def knob_paths(space, pitch, *, hold_others=0.0, **options):
    """All single-knob paths at one pitch: {(k, sign): (fractions, points, reached)} plus d0."""
    d0, valid = space.measure(space.u0, pitch)
    paths = {}
    u0 = np.asarray(space.u0, float)
    for k in range(8):
        for sign in (1, -1):
            if not valid[k]:
                paths[(k, sign)] = (np.array([0.0]), u0[None].copy(), 0.0)
                continue
            paths[(k, sign)] = knob_path(space, pitch, k, sign, d0=d0, hold_others=hold_others, **options)
    return {"pitch": pitch, "d0": d0, "valid": valid, "paths": paths}


def path_point(path, c):
    """u at progress |c| along a (fractions, points, reached) path; held beyond its end."""
    fractions, points = path[0], path[1]
    f = min(abs(float(c)), float(fractions[-1]))
    if fractions.size == 1:
        return points[0].copy()
    i = int(np.clip(np.searchsorted(fractions, f, side="right") - 1, 0, fractions.size - 2))
    a = (f - fractions[i]) / max(fractions[i + 1] - fractions[i], 1e-12)
    return points[i] + min(a, 1.0) * (points[i + 1] - points[i])


def compose(table, u0, c):
    """First-order superposition of the single-knob paths."""
    u = np.asarray(u0, dtype=np.float64).copy()
    for k in range(8):
        if c[k] != 0:
            u += path_point(table["paths"][(k, 1 if c[k] > 0 else -1)], c[k]) - u0
    return u


def reachable_target(table, calibration, c):
    """Percentile targets scaled by how far each single-knob path could actually go.

    A knob whose path stopped at 40 % of its requested move is asked for 40 % of the move at
    |c| = 1, so the correction does not distort the sound chasing an unreachable target.
    Returns (target [8], turned [8]); knobs with no reachable move are not turned.
    """
    c = np.asarray(c, dtype=np.float64)
    reach = np.array([table["paths"][(k, 1 if c[k] >= 0 else -1)][2] for k in range(8)])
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


def teacher_point(space, table, c, jacobian0, *, correct=False):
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
    """Smallest cosine between the first-step directions of each knob across pitches.

    Used to decide whether the runtime model needs MIDI pitch (RUNTIME-DESIGN.md §3.3).
    Returns (min cosine over active knobs, per-knob minimum, max endpoint spread in u).
    """
    per_knob = np.ones(8)
    spread = 0.0
    for k in range(8):
        for sign in (1, -1):
            vectors, ends = [], []
            for table in tables:
                fractions, points, reached = table["paths"][(k, sign)]
                if reached > 0 and points.shape[0] > 1:
                    step = points[1] - points[0]
                    if np.linalg.norm(step) > 0:
                        vectors.append(step / np.linalg.norm(step))
                        ends.append(points[-1])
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
