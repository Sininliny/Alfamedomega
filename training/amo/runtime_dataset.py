"""Event-sequence dataset for the runtime compiler model (RUNTIME-DESIGN.md §4). NumPy only.

A teacher pool holds knob vectors c[n] and, per lattice pitch q[p], corrected coordinates
u*[p, n] with weights w[p, n]. Sequences are piecewise-constant chains of pool entries
(still, step and ramp-like automation) played against a random voice_indexed note timeline.
At each model event the target is u* interpolated linearly in pitch at the event's pitch
(mean MIDI key of the gated rows, holding the last value when no row is gated), mapped to
the sound's flattened base tensors by the caller.

The file written by `save` is the input of `runtime_train.py`:

    inputs   [N, T, I]  raw host features in INPUT_CATEGORIES order (only nonzero widths)
    targets  [N, T, O]  raw base tensors (schema order), what the plugin receives
    weights  [N, T]     teacher sample weights
    split    [N]        0 train, 1 validation
    meta.json           schemas, widths, input mask, bounds, presence, clock, provenance
"""
import json
from pathlib import Path

import numpy as np

VOICE_STRIDE = 10   # frequency, velocity, gate, duration, pressure, bend, cc74, onset, channel, key
# Columns the model may read. duration and onset grow without bound in the host, channel is
# an identity, frequency duplicates key on a nonlinear scale: their input weights are zero.
READ_FIELDS = (1, 2, 9)


def midi_input_mask(voices):
    mask = np.zeros(voices * VOICE_STRIDE, dtype=bool)
    for v in range(voices):
        for field in READ_FIELDS:
            mask[v * VOICE_STRIDE + field] = True
    return mask


def note_timeline(rng, events, voices, *, period_seconds, low=36, high=84):
    """Voice rows [events, voices * 10] and the teacher pitch per event.

    Notes start at random events, hold 4..120 events, and use the lowest free row like the
    host (released rows keep frequency, velocity and key until the release ends; this
    timeline frees them immediately after a short release). Chords and rests both occur.
    """
    rows = np.zeros((events, voices * VOICE_STRIDE), dtype=np.float32)
    held = [None] * voices          # (key, velocity, start, end, release_end)
    pitch = np.zeros(events)
    last = float(rng.uniform(low, high))
    rate = rng.uniform(0.02, 0.15)
    for t in range(events):
        for v in range(voices):
            if held[v] is not None and t >= held[v][4]:
                held[v] = None
        if rng.random() < rate:
            for _ in range(rng.integers(1, 4)):
                free = [v for v in range(voices) if held[v] is None]
                if not free:
                    break
                length = int(rng.integers(4, 121))
                held[free[0]] = (int(rng.integers(low, high + 1)), float(rng.uniform(0.2, 1.0)),
                                 t, t + length, t + length + int(rng.integers(2, 20)))
        keys = []
        for v, note in enumerate(held):
            if note is None:
                continue
            key, velocity, start, end, _ = note
            gate = 1.0 if t < end else 0.0
            base = v * VOICE_STRIDE
            rows[t, base + 0] = 440.0 * 2 ** ((key - 69) / 12)
            rows[t, base + 1] = velocity
            rows[t, base + 2] = gate
            rows[t, base + 3] = (t - start) * period_seconds
            rows[t, base + 7] = start * period_seconds
            rows[t, base + 8] = 1.0
            rows[t, base + 9] = key
            if gate:
                keys.append(key)
        if keys:
            last = float(np.mean(keys))
        pitch[t] = last
    return rows, pitch


def knob_schedule(rng, events, pool_size, *, min_hold=1, max_hold=12, zero_indices=()):
    """Pool index per event: held for random spans; sometimes neighbouring entries in turn."""
    out = np.empty(events, dtype=np.int64)
    t = 0
    zero_indices = np.asarray(zero_indices, dtype=np.int64)
    while t < events:
        hold = int(rng.integers(min_hold, max_hold + 1))
        if zero_indices.size and rng.random() < 0.15:
            index = int(rng.choice(zero_indices))
        else:
            index = int(rng.integers(pool_size))
        out[t:t + hold] = index
        t += hold
    return out


def interpolate_pitch(lattice, values, pitch):
    """values [P, ...] at lattice pitches -> value at `pitch` (clamped, linear)."""
    lattice = np.asarray(lattice, dtype=np.float64)
    if lattice.size == 1:
        return values[0]
    q = float(np.clip(pitch, lattice[0], lattice[-1]))
    i = int(np.clip(np.searchsorted(lattice, q) - 1, 0, lattice.size - 2))
    a = (q - lattice[i]) / (lattice[i + 1] - lattice[i])
    return (1 - a) * values[i] + a * values[i + 1]


def build_sequences(rng, pool, *, count, events, voices, period_seconds, reads_midi, target_of):
    """Arrays (wave [N,T,8], midi [N,T,V*10], targets [N,T,O], weights [N,T]).

    pool: dict with c [n, 8], u [P, n, K], weight [P, n], lattice [P].
    target_of(u) -> flattened raw base tensors [O].
    """
    c, u, w, lattice = (np.asarray(pool[k]) for k in ("c", "u", "weight", "lattice"))
    zero = np.flatnonzero(~np.any(np.abs(c) > 1e-6, axis=1))
    width = voices * VOICE_STRIDE
    wave = np.zeros((count, events, 8), np.float32)
    midi = np.zeros((count, events, width), np.float32)
    weights = np.zeros((count, events), np.float32)
    targets = None
    cache = {}
    for n in range(count):
        rows, pitch = note_timeline(rng, events, voices, period_seconds=period_seconds)
        if not reads_midi:
            pitch[:] = lattice[0] if lattice.size == 1 else pitch
        schedule = knob_schedule(rng, events, c.shape[0], zero_indices=zero)
        for t in range(events):
            index = int(schedule[t])
            q = round(float(pitch[t]), 3) if reads_midi else float(lattice[0])
            key = (index, q)
            if key not in cache:
                ut = interpolate_pitch(lattice, u[:, index], q)
                wt = float(interpolate_pitch(lattice, w[:, index], q))
                cache[key] = (np.asarray(target_of(ut), np.float32), wt)
            vector, wt = cache[key]
            if targets is None:
                targets = np.zeros((count, events, vector.size), np.float32)
            targets[n, t] = vector
            weights[n, t] = wt
            wave[n, t] = c[index]
        midi[n] = rows
    return wave, midi, targets, weights


def save(directory, *, wave, midi, targets, weights, split, meta):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # INPUT_CATEGORIES order: audio, midi, gesture, user_preference, latent, context, wave_feature
    order = [midi] if meta["input_widths"]["midi"] else []
    order.append(wave)
    inputs = np.concatenate(order, axis=-1).astype(np.float32)
    np.savez_compressed(directory / "sequences.npz", inputs=inputs, targets=targets.astype(np.float32),
                        weights=weights.astype(np.float32), split=np.asarray(split, np.int8))
    (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return directory
