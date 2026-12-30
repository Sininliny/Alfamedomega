"""Complexity of one note: how much its timbre keeps doing something new (amo.complexity/1).

Timbre saturation (controls.py) asks how full a sound is. Complexity asks how much there is to
follow, so every measure here comes from the path the timbre takes through time:

    s_t   compressed spectrum of frame t, E_b^0.3 over 48 log bands, unit length. A level
          change does not move it; a 1 dB change of its shape moves it by about DB.
    d     D(t, s)^2 = |s_t - s_s|^2 - 2 jitter^2, jitter the typical distance between
          neighbouring windows. A steady noise jitters everywhere and goes nowhere: D <= 0.
    new   the sequence of new states: frame t is new when it is further than eps from every
          state the note has already been in, and not just passing in a jump. A vibrato
          stops being new after half a cycle.

early_change   seconds, out of the first EARLY of the note, during which new states keep
               appearing. Each new state counts the time since the previous one, at most MAX_GAP.
late_change    the same for the rest of the note, on its own: a timbre the first part has
               already passed through is new here once.
states         how many distinguishable timbres the note passes through, beyond the first.
independence   how many separate movements the path is made of: the effective rank of the
               path's covariance. A fade of the highs is 1, partials each going their own
               way is more, a static or merely noisy sound is 0.
turns          how often the path of new states changes direction, in half turns. One long
               sweep stays under 1 however far it goes.

All are averaged over several eps so that they move smoothly when a knob moves. NumPy only.
"""
import math

import numpy as np

from . import perceptual

SCHEMA = "amo.complexity/1"
KINDS = ("early_change", "late_change", "states", "independence", "turns")
UNITS = ("s", "s", "timbres", "movements", "half turns")
WINDOW = 1024                # at 16 kHz: 64 ms
DB = 0.3 * math.log(10) / 10               # |ds| for a 1 dB rms change of spectral shape
EPSILONS_DB = (1.5, 2.0, 3.0, 4.0, 6.0)
EARLY = 0.8                  # seconds: where the early part of a note ends
MAX_GAP = 0.5                # seconds: a jump after a long rest counts this much
LAG = 8                      # frames (two windows): neighbours that share no samples
GATE = 1e-5                  # frames 50 dB under the loudest are silence


def trajectory(audio, sample_rate):
    """(s [frame, band], jitter, seconds per frame) of the audible part of `audio`."""
    x = np.asarray(audio, np.float64)
    x = x.mean(1) if x.ndim == 2 else x
    size = 1 << int(round(math.log2(WINDOW * sample_rate / 16000.0)))
    energy = perceptual._spectra(x, size) @ perceptual._band_matrix(size, sample_rate).T
    # A frame per half window after a ~100 ms mean: neighbours one window apart share no noise.
    kernel = np.hanning(9)[1:-1]
    kernel /= kernel.sum()
    energy = np.stack([np.convolve(b, kernel, mode="same") for b in energy.T], 1)
    step = size // 4 / sample_rate
    level = energy.sum(1)
    if level.max() <= 1e-16:
        return np.zeros((0, energy.shape[1])), 0.0, step
    keep = np.flatnonzero(level > GATE * level.max())
    energy = energy[keep[0]:keep[-1] + 1]
    level = np.maximum(level[keep[0]:keep[-1] + 1], 1e-30)
    s = (energy / level[:, None] + 1e-6) ** 0.3               # 60 dB of spectral range
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    if len(s) <= 2 * LAG:
        return s, 0.0, step
    jitter = math.sqrt(2.0 * float(np.median((_bend(s) ** 2).sum(1))) / 6.0)
    return s, jitter, step


def _bend(s):
    """Second difference over LAG: a steady movement cancels, independent noise adds up to 6 variances."""
    return s[2 * LAG:] - 2 * s[LAG:-LAG] + s[:-2 * LAG]


def new_states(s, jitter, eps):
    """Frame indices of the states, first frame included, at resolution eps."""
    if not len(s):
        return []
    found = [0]
    # Movement across the smoothing window: inside a jump the frames are blends, not states.
    ends = np.arange(len(s))
    passing = ((s[np.minimum(ends + 3, len(s) - 1)] - s[np.maximum(ends - 3, 0)]) ** 2).sum(1) - 2 * jitter ** 2
    for t in range(1, len(s)):
        if passing[t] > 4 * eps ** 2:
            continue
        d2 = ((s[found] - s[t]) ** 2).sum(1) - 2 * jitter ** 2
        if d2.min() > eps ** 2:
            found.append(t)
    return found


def measure(audio, sample_rate):
    """The KINDS of one note."""
    s, jitter, step = trajectory(audio, sample_rate)
    if len(s) < 3:
        return np.zeros(len(KINDS))
    split = int(round(EARLY / step))         # and the last windows, where the sound breaks off, are no state
    early, late, count, turns = [], [], [], []
    for eps in (e * DB for e in EPSILONS_DB):
        found = new_states(s, jitter, eps)
        for part, length in ((s[:split], early), (s[split:-LAG], late)):
            length.append(np.minimum(np.diff(new_states(part, jitter, eps)) * step, MAX_GAP).sum())
        count.append(len(found) - 1)
        moves = np.diff(s[found], axis=0)
        if len(moves) > 1:
            unit = moves / np.linalg.norm(moves, axis=1, keepdims=True)
            cosine = np.clip((unit[1:] * unit[:-1]).sum(1), -1, 1)
            turns.append(np.arccos(cosine).sum() / math.pi)
        else:
            turns.append(0.0)
    centred = s - s.mean(0)
    covariance = centred.T @ centred / len(s)
    if len(s) > 2 * LAG:                                      # take out what noise contributes
        bend = _bend(s)
        covariance -= bend.T @ bend / len(bend) / 6
    values = np.maximum(np.linalg.eigvalsh(covariance), 0)
    total = values.sum()
    rank = total ** 2 / max((values ** 2).sum(), 1e-30)
    moved = max(total - jitter ** 2 / 2, 0)
    audible = moved / (moved + (EPSILONS_DB[0] * DB) ** 2)
    return np.array([np.mean(early), np.mean(late), np.mean(count), rank * audible, np.mean(turns)])
