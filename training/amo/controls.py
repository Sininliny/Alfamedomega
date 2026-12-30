"""Export-time controls for a construction (amo.controls/1, CONTROL-DESIGN.md §9 step 1).

Every editable coordinate of a guessed construction (parameters, routing and modulation
weights, inside the family's declared bounds) is measured on the native renderer at five
pitch anchors. From those measurements this module builds two banks of eight knobs:

Bank B "controllable" (measured): for each wave feature descriptor d_k, the move of least
    perceptual change that raises d_k by one unit while pitch and loudness stay put:
    w = G^-1 A^T (A G^-1 A^T)^-1 e_1 with A = [grad d_k; C]. Kept only if render
    verification shows d_k moving the right way on most notes, d_k moving most (in
    calibrated percentiles) and pitch/loudness unchanged.
Bank A "novel": single coordinates plus the closed-form most novel directions (novel_modes),
    ranked by how much of the change an effects chain on the original cannot imitate:

        N_rel = D(x1, best FX(x0)) / D(x1, x0),    N_abs = D(x1, best FX(x0)) / JND

    The FX chain has one setting for every note and velocity, as a sampler with effects has:
    a match EQ, a gain envelope over time, a filter envelope, a sustain loop, saturation,
    reverb, time stretch, chorus and octave layers (EffectsChain). Bank A needs
    N_rel >= 0.5, N_abs >= 3 and the invariants; it is filled greedily by the part of the
    rendered inimitable change that the knobs already chosen do not give (select_a).
Bank C "timbre saturation" (not the SATURATION effect, which is drive): one-sided knobs,
    0 = the loaded sound, 1 = most saturated. Each raises one measured kind of timbre
    saturation (TIMBRE_SATURATION) while the other kinds, pitch and loudness are held back,
    and is cut where rendering stops showing it rise.
Bank D "complexity": built the same way, for how much the timbre keeps doing something new
    during a long held note: change_length, states, independence, turns (complexity.py).
    Held sounds hardly move by themselves, so these knobs turn up slow oscillators that the
    preset carries at zero depth (modulators.py); attach() also writes them as X controls,
    which the plugin can turn today.

Notation: z is a per-coordinate normalised position, (u - u0) / (u_max - u_min), where u is
the value (linear) or its logarithm (log coordinates). G_a = J_a^T J_a + lambda I is the
Gauss-Newton metric of the perceptual features phi at anchor a; C are the pitch (cents) and
loudness (dB) gradients scaled by their tolerances (5 cents, 1 dB).

The result goes into the preset as `controls` (per-anchor directions in u, for the residual
runtime of step 4) and, for Bank B, a note-independent linear `wave_features` fallback over
the parameter tensor that the plugin reads today.

    python -m training.amo.controls calibrate      # once: training/amo/controls_calibration.json
    python -m training.amo.controls report FAMILY [--seed N]   # measure one random construction
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from . import complexity
from . import modulators as slow
from . import perceptual
from . import wave_features as wf

SCHEMA = "amo.controls/1"
SR = 16000.0
SECONDS = 1.2
NOTE_OFF = 0.6
ANCHORS = (36, 48, 60, 72, 84)
JACOBIAN_VELOCITY = 0.75
VELOCITIES = (0.45, 0.9)
STEP = 0.04                  # finite difference step in z
RIDGE = 0.05                 # lambda = RIDGE * largest eigenvalue of J^T J
MIN_ROOM = 0.05              # a coordinate this close to a bound is not moved
TRUST = 0.35                 # largest z move of any coordinate at |knob| = 1
PITCH_TOLERANCE = 5.0        # cents
LOUDNESS_TOLERANCE = 1.0     # dB
CONSTRAINT_SINGULAR = 1.0    # keep invariant directions that move more than one tolerance per unit z
JND = 0.2303                 # 1 dB (natural log of power) of audibility-weighted rms, provisional
N_REL_MIN, N_ABS_MIN = 0.5, 3.0
COSINE_MAX = 0.7
CONSISTENCY = 0.8            # share of notes on which a Bank B descriptor moves the right way
PITCH_LIMIT, LOUDNESS_LIMIT = 10.0, 1.5   # 90th percentile at |knob| = 1
NOVELTY_FFT = 1024
SATURATION = (0.0, 3.0, 8.0)
REVERB = ((0.0, 0.0), (0.4, 0.25), (0.4, 0.6), (1.5, 0.25), (1.5, 0.6))   # (T60 s, wet)
STRETCH = (0.8, 0.9, 1.0, 1.12, 1.25)
LAYERS = ("none", "chorus", "octave_up", "octave_down")
HOLD = (False, True)         # sampler sustain loop: the frame before note-off is held on
EQ_SMOOTHING = 0.02          # second-difference penalty of the match EQ, relative to its data weight
GAIN_LIMIT = 24.0 * math.log(10) / 10     # no EQ band or envelope boosts by more than 24 dB
MARGINAL_MIN = math.sqrt(1 - COSINE_MAX ** 2)   # share of a knob's inimitable change that must be new
NOVEL_MODES = 12
# Kinds of timbre saturation, with the unit of each raw measure (timbre_saturation()).
TIMBRE_SATURATION = ("density", "inharmonicity", "evolution", "texture")
TIMBRE_SATURATION_UNITS = ("bits", "share of f0", "0..1", "modulation depth")
RISING_TRUST = 0.6           # largest z move of any coordinate at knob = 1 (one-sided)
RISING_GRID = (0.25, 0.5, 0.75, 1.0)
RISING_CROSS = 1.0           # weight of the squared move of the other kinds, relative to G
RISING_MIN = 0.1             # smallest rise at knob = 1, in calibrated spreads
LONG_SECONDS, LONG_NOTE_OFF = 3.5, 2.5     # the held note complexity is measured on
CALIBRATION = Path(__file__).resolve().parent / "controls_calibration.json"
LOG_UNITS = ("attack", "decay", "release", "T60", "seconds", "Hz", "delay")


@dataclass(frozen=True)
class Rising:
    """A bank of one-sided knobs that each raise one measured kind (banks C and D)."""
    key: str                 # name in measurements, records and the calibration file
    label: str
    kinds: tuple
    units: tuple
    cross: float             # cost of moving the other kinds, see specific_rise


TIMBRE = Rising("timbre_saturation", "timbre saturation", TIMBRE_SATURATION, TIMBRE_SATURATION_UNITS, 0.5)
# More states usually take more time, so the kinds of complexity may rise together more freely.
COMPLEXITY = Rising("complexity", "complexity", complexity.KINDS, complexity.UNITS, 0.25)


def _lib():
    from .corpus import prepare
    return prepare


# ----------------------------------------------------------------------------- coordinates

def weight_name(doc, metadata, tensor, index):
    """Readable name of a routing/modulation weight from the projection or binding it scales."""
    def param(p):
        meta = metadata.get(p)
        return meta["name"].removesuffix(" base") if meta else f"parameter {p}"

    for projection in doc.get("projections", []):
        if projection["weights"] != tensor or projection["weight_element"] != index:
            continue
        target = param(projection["parameter_element"])
        source, element = projection["source"], projection["source_element"]
        if source == "midi" and element == 0:
            return f"{target} ratio"
        if source == "midi" and element == 1:
            return f"velocity to {target}"
        if source == "midi" and element == 2:
            return f"gate to {target}"
        if source == "state":
            return f"envelope to {target}"
        if source == "output_history":
            return f"FM depth into {target}"
        return f"{source} to {target}"
    for node in doc.get("instances", []):
        for binding in node.get("audio_bindings", []):
            if binding["weights"] == tensor and binding["weight_element"] == index:
                return f"{binding['source']} {binding['source_element']} into {node['primitive'].split('.')[-1]}"
    return f"{tensor}[{index}]"


class Space:
    """Editable coordinates of a monophonic construction of corpus family `family`."""

    def __init__(self, doc, family, modulators=()):
        prepare = _lib()
        _, bounds, editable, metadata = prepare.make_document(family, np.full(64, 0.5))
        names = {m["index"]: m for m in metadata}
        self.doc, self.family = doc, family
        self.coords = []
        for tensor, index in editable:
            lo, hi = (float(v) for v in bounds[tensor][index])
            if not hi > lo:
                continue
            # Pitch normalisation may map a value outside the family bounds: keep it (z = 0 is
            # the loaded sound exactly); such a coordinate has no room and is not moved.
            value = float(doc["tensors"][tensor]["values"][index])
            meta = names.get(index) if tensor == "parameters" else None
            name = (f"{meta['name']} ({meta['primitive'].split('.')[-1]})" if meta
                    else weight_name(doc, names, tensor, index))
            # Log for positive ranges like times and frequencies; a range reaching down to ~0
            # (amplitudes with a 1e-6 floor) stays linear, or one z step would be decades.
            log = lo > 0 and 4 <= hi / lo <= 1e4 and value > 0
            self.coords.append({"tensor": tensor, "index": index, "min": lo, "max": hi, "value": value,
                                "log": log, "name": name})
        # Depths start at their lower bound, so banks A, B and C leave them alone (no room).
        self.modulators = np.arange(len(self.coords), len(self.coords) + len(modulators))
        for m in modulators:
            self.coords.append({"tensor": "parameters", "index": m["index"], "min": 0.0, "max": 1.0, "value": 0.0,
                                "log": False, "name": m["name"]})
        self.K = len(self.coords)

    def _u(self, c, v):
        return math.log(v) if c["log"] else v

    def span(self, c):
        return self._u(c, c["max"]) - self._u(c, c["min"])

    def z_bounds(self):
        return np.array([[(self._u(c, c["min"]) - self._u(c, c["value"])) / self.span(c),
                          (self._u(c, c["max"]) - self._u(c, c["value"])) / self.span(c)] for c in self.coords])

    def room(self):
        b = self.z_bounds()
        return np.minimum(-b[:, 0], b[:, 1])

    def values(self, z):
        out = []
        for c, zz in zip(self.coords, z):
            if zz == 0:
                out.append(c["value"])
                continue
            u = self._u(c, c["value"]) + zz * self.span(c)
            out.append(float(np.clip(math.exp(u) if c["log"] else u, min(c["min"], c["value"]),
                                     max(c["max"], c["value"]))))
        return out

    def du(self, z):
        """Coordinate deltas in u (value or log value) for a z move."""
        return [float(zz * self.span(c)) for c, zz in zip(self.coords, z)]

    def dp_dz(self):
        return np.array([c["value"] * self.span(c) if c["log"] else self.span(c) for c in self.coords])

    def document(self, z=None, parameters=None):
        doc = dict(self.doc)
        doc["tensors"] = {k: dict(v) for k, v in self.doc["tensors"].items()}
        for name in doc["tensors"]:
            doc["tensors"][name]["values"] = list(doc["tensors"][name]["values"])
        if z is not None:
            for c, v in zip(self.coords, self.values(z)):
                doc["tensors"][c["tensor"]]["values"][c["index"]] = v
        if parameters is not None:
            doc["tensors"]["parameters"]["values"] = [float(v) for v in parameters]
        return doc


# ----------------------------------------------------------------------------- measurement

def performance(note, velocity, seconds=None, note_off=None):
    seconds, note_off = seconds or SECONDS, note_off or NOTE_OFF
    frames = int(round(seconds * SR))
    midi = np.zeros((frames, 3), np.float32)
    midi[:, 0] = 440.0 * 2 ** ((note - 69) / 12)
    midi[:, 1] = velocity
    midi[:int(round(note_off * SR)), 2] = 1.0
    return midi


def render(doc, note, velocity, *timing):
    from .native import NativeRuntime
    prepare = _lib()
    with NativeRuntime(doc, SR, prepare.LIB) as runtime:
        audio = prepare.audible(doc, runtime.render(midi=performance(note, velocity, *timing)))
    if not np.isfinite(audio).all():
        raise ValueError("nonfinite render")
    return audio


def pitch_cents(audio, note):
    """Cents of the spectral peak nearest the played note (within 3 semitones), or None."""
    x = audio.mean(1)[int(0.1 * SR):int(NOTE_OFF * SR)]
    size = 8192
    spectrum = np.abs(np.fft.rfft(np.pad(x * np.hanning(x.size), (0, max(0, size - x.size)))[:size])) ** 2
    bins = np.fft.rfftfreq(size, 1 / SR)
    f = 440.0 * 2 ** ((note - 69) / 12)
    band = np.flatnonzero((bins > f * 2 ** (-3 / 12)) & (bins < f * 2 ** (3 / 12)))
    if band.size < 3 or spectrum.max() <= 0:
        return None
    k = band[np.argmax(spectrum[band])]
    if spectrum[k] < 1e-4 * spectrum.max() or k in (band[0], band[-1]):
        return None
    a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-30)
    shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
    return float(1200 * math.log2((bins[k] + shift * (bins[1] - bins[0])) / f))


def loudness_db(audio, note_off=None):
    x = audio[:int(((note_off or NOTE_OFF) + 0.2) * SR)]
    return float(10 * math.log10(np.mean(x ** 2) + 1e-12))


def log_bands(audio, floor=None):
    """[frame, band] log band power of the mid signal (the novelty representation).

    Without `floor` the log is raw (a tiny epsilon only); the novelty fit applies each
    note's audibility floor itself, after the effects chain's gains.
    """
    x = audio.mean(1) if audio.ndim == 2 else audio
    energy = perceptual._spectra(x, NOVELTY_FFT) @ perceptual._band_matrix(NOVELTY_FFT, SR).T
    return np.log(energy + (1e-30 if floor is None else floor))


def band_floor(audio):
    """Audibility floor of one note: 60 dB under its loudest band frame."""
    x = audio.mean(1)
    energy = perceptual._spectra(x, NOVELTY_FFT) @ perceptual._band_matrix(NOVELTY_FFT, SR).T
    return max(float(energy.max()) * 1e-6, 1e-20)


def measure(audio, note, phi=False):
    values, valid = wf.measure(audio.T, SR, [wf.Segment(0.0, NOTE_OFF)])
    out = {"d": values, "d_valid": valid, "pitch": pitch_cents(audio, note), "loudness": loudness_db(audio),
           "timbre_saturation": timbre_saturation(audio, note), "L": log_bands(audio)}
    if phi:
        out["phi"] = perceptual.features(audio, SR)
        out["path"] = path_features(audio)
    return out


def timbre_saturation(audio, note):
    """Four kinds of timbre saturation of one held note, each higher = more saturated, none level-dependent.

    density: entropy (bits) of the amplitude spectrum over 1/12-octave bands, how many
        separate places in the spectrum sound at once.
    inharmonicity: amplitude-weighted distance of the spectrum from the harmonics of the
        played note, in units of f0 / 2 (0 on the harmonics, 1 half way between them).
    evolution: how far the spectrum's shape travels during the sound: mean total variation
        distance between a frame's spectrum and the energy-weighted mean spectrum.
    texture: depth of fluctuation faster than ~150 ms inside bands, amplitude-weighted.
    """
    x = audio.mean(1)
    held = x[int(0.05 * SR):int(NOTE_OFF * SR)]
    power = np.abs(np.fft.rfft(held * np.hanning(held.size), 16384)) ** 2
    if power.max() <= 1e-16:
        return np.zeros(len(TIMBRE_SATURATION))
    f = np.fft.rfftfreq(16384, 1 / SR)
    f0 = 440.0 * 2 ** ((note - 69) / 12)
    amp = np.sqrt(np.maximum(power - 1e-6 * power.max(), 0))
    keep = f > 0.5 * f0
    octave = np.floor(12 * np.log2(f[keep] / 20.0)).astype(int)
    band = np.sqrt(np.bincount(octave - octave.min(), weights=power[keep]))
    p = band / max(band.sum(), 1e-30)
    density = float(-(p * np.log2(p + 1e-30)).sum())
    ratio = f[keep] / f0
    off = 2 * np.abs(ratio - np.maximum(np.round(ratio), 1))
    inharmonicity = float((amp[keep] * np.minimum(off, 1)).sum() / max(amp[keep].sum(), 1e-30))
    frames = np.sqrt(perceptual._spectra(x, 512) @ perceptual._band_matrix(512, SR).T)
    level = frames.sum(1)
    shape = frames / np.maximum(level, 1e-30)[:, None]
    mean = (level[:, None] * shape).sum(0) / level.sum()
    evolution = float((level * 0.5 * np.abs(shape - mean).sum(1)).sum() / level.sum())
    # fluctuation around a 19-frame (~150 ms) moving mean, away from the onset and the note-off
    hop = 128 / SR
    kernel = np.hanning(21)[1:-1] / np.hanning(21).sum()
    smooth = np.stack([np.convolve(b, kernel, mode="same") for b in frames.T], 1)
    part = slice(int(0.12 / hop), int((NOTE_OFF - 0.1) / hop))
    texture = float(np.sqrt(np.mean((frames[part] - smooth[part]) ** 2, 0)).sum()
                    / max(smooth[part].mean(0).sum(), 1e-30))
    return np.array([density, inharmonicity, evolution, texture])


def path_features(audio):
    """Quantile function of power over log frequency, plus the log envelope, of the mid signal.

    When a partial glides, the quantiles inside its share of the power move linearly with it
    (the 1-D Wasserstein geodesic), so a gliding path has no second difference here while a
    change that breaks up or jumps does.
    """
    x = audio.mean(1)
    cdf, octaves = perceptual._log_frequency_cdf(x, SR)
    grid = np.linspace(0.0, octaves, cdf.size)
    cdf = np.maximum.accumulate(cdf) + np.arange(cdf.size) * 1e-12
    quantiles = np.interp(np.linspace(0.01, 0.99, 99), cdf, grid)
    hop = perceptual.ENVELOPE_HOP
    frames = max(1, x.size // hop)
    envelope = np.log(np.sqrt(np.mean(x[:frames * hop].reshape(frames, -1) ** 2, axis=1)) + 1e-5)
    return np.concatenate([quantiles / math.sqrt(quantiles.size), 0.1 * envelope / math.sqrt(envelope.size)])


_WORKER = {}


def _init(space):
    _WORKER["space"] = space


def _task(job):
    """job: (kind, payload, note, velocity, phi) -> measurement or None if it does not render.

    phi: True for everything; the key of a Rising bank for its kinds, pitch and loudness only.
    Complexity is measured on the long held note, with its log bands.
    """
    kind, payload, note, velocity, phi = job
    space = _WORKER["space"]
    doc = space.document(z=payload) if kind == "z" else space.document(parameters=payload)
    try:
        audio = render(doc, note, velocity, *((LONG_SECONDS, LONG_NOTE_OFF) if phi == COMPLEXITY.key else ()))
    except ValueError:
        return None
    if phi == TIMBRE.key:
        return {phi: timbre_saturation(audio, note), "pitch": pitch_cents(audio, note), "loudness": loudness_db(audio)}
    if phi == COMPLEXITY.key:
        result = {phi: complexity.measure(audio, SR), "pitch": pitch_cents(audio, note),
                  "loudness": loudness_db(audio, LONG_NOTE_OFF), "L": log_bands(audio)}
        return result if np.any(payload) else dict(result, audio=audio)
    result = measure(audio, note, phi)
    if kind == "z" and payload is not None and not np.any(payload):
        result["audio"] = audio
    return result


class Pool:
    def __init__(self, space, workers):
        self.space = space
        self.executor = (ProcessPoolExecutor(workers, initializer=_init, initargs=(space,))
                         if workers > 1 else None)
        if self.executor is None:
            _init(space)

    def map(self, jobs):
        if self.executor is None:
            return [_task(j) for j in jobs]
        return list(self.executor.map(_task, jobs, chunksize=4))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()


# ----------------------------------------------------------------------------- calibration

def calibrate(draws=6, notes=(48, 72), seed=20261206):
    """Descriptor percentiles and the spreads of banks C and D over random constructions of every family."""
    prepare = _lib()
    rng = np.random.default_rng(seed)
    samples, valid, kinds, long = [], [], [], []
    for name in prepare.NAMES:
        if name.startswith("fx_"):
            continue
        for _ in range(draws):
            doc, *_ = prepare.make_document(name, rng.random(64))
            for note in notes:
                try:
                    audio = render(doc, note, JACOBIAN_VELOCITY)
                    held = render(doc, note, JACOBIAN_VELOCITY, LONG_SECONDS, LONG_NOTE_OFF)
                except ValueError:
                    continue
                v, ok = wf.measure(audio.T, SR, [wf.Segment(0.0, NOTE_OFF)])
                kinds.append(timbre_saturation(audio, note))
                long.append(complexity.measure(held, SR))
                samples.append(v)
                valid.append(ok)
    spreads = {}
    for bank, values in ((TIMBRE, kinds), (COMPLEXITY, long)):
        low, high = np.percentile(np.array(values), (25, 75), axis=0)
        spreads[bank.key] = high - low
    lengths = np.array(long)[:, :2].sum(1)    # early and late change share the unit of their sum
    spreads[COMPLEXITY.key][:2] = np.subtract(*np.percentile(lengths, (75, 25)))
    return wf.Calibration.fit(np.array(samples), np.array(valid)), spreads


def load_calibration(path=CALIBRATION):
    path = Path(path)
    if not path.exists():
        return None
    return wf.Calibration.from_json(json.loads(path.read_text(encoding="utf-8")))


def load_spread(bank, path=CALIBRATION):
    """Interquartile range of every kind of `bank` over the corpus families."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))[f"{bank.key}_spread"]
    return np.array([float(data[name]) for name in bank.kinds])


# ----------------------------------------------------------------------------- directions

def constrained(G, rows, targets):
    """argmin w^T G w subject to rows w = targets (least squares on targets if inconsistent)."""
    Gi = np.linalg.pinv(G)
    A = np.atleast_2d(rows)
    M = A @ Gi @ A.T
    return Gi @ A.T @ (np.linalg.pinv(M, rcond=1e-9) @ np.asarray(targets, np.float64))


def invariant_rows(C, threshold=CONSTRAINT_SINGULAR):
    """Orthonormal invariant directions (in tolerance units per unit z) worth enforcing."""
    if C is None or not len(C):
        return np.zeros((0, 0))
    _, s, vt = np.linalg.svd(np.atleast_2d(C), full_matrices=False)
    keep = s > threshold
    return vt[keep] * s[keep, None]


def scale(w, room, trust=TRUST):
    """Knob scale: |knob| = 1 moves no coordinate past `trust` or past its nearer bound."""
    a = np.abs(w)
    if a.max() <= 1e-12:
        return 0.0
    limits = [trust / a.max()] + [room[i] / a[i] for i in np.flatnonzero(a > 1e-12)]
    return float(min(limits))


class Measurement:
    """Jacobians at every anchor and the base renders the candidates are judged against."""

    def __init__(self, space, pool):
        self.space, self.pool = space, pool
        K = space.K
        room = space.room()
        self.free = room >= MIN_ROOM
        zero = np.zeros(K)
        base_jobs = [("z", zero, n, v, True) for n in ANCHORS for v in VELOCITIES]
        bases = pool.map(base_jobs)
        self.anchors = [n for n in ANCHORS if all(bases[i] is not None for i, j in enumerate(base_jobs) if j[2] == n)]
        if not self.anchors:
            raise ValueError("the construction does not render at any anchor note")
        self.floor = {}
        self.base = {}
        for job, result in zip(base_jobs, bases):
            if job[2] in self.anchors:
                key = (job[2], job[3])
                self.floor[key] = band_floor(result["audio"])
                self.base[key] = result
        # central differences at each anchor (one-sided at bounds; fixed coordinates stay 0)
        bounds = space.z_bounds()
        jobs, layout = [], []
        for n in self.anchors:
            jobs.append(("z", zero, n, JACOBIAN_VELOCITY, True))
            layout.append((n, None, 0))
            for i in np.flatnonzero(self.free):
                for sign in (1, -1):
                    z = zero.copy()
                    z[i] = float(np.clip(sign * STEP, bounds[i, 0], bounds[i, 1]))
                    jobs.append(("z", z, n, JACOBIAN_VELOCITY, True))
                    layout.append((n, i, z[i]))
        results = pool.map(jobs)
        self.J, self.Jd, self.Jd_valid, self.C, self.G = {}, {}, {}, {}, {}
        self.Jk, self.JL, self.L = {}, {}, {}      # timbre saturation and log band Jacobians, log bands
        plus = {}
        for (n, i, dz), r in zip(layout, results):
            if r is None:
                raise ValueError(f"a {STEP} step of {space.coords[i]['name']} does not render at note {n}")
            plus.setdefault(n, {}).setdefault(i, []).append((dz, r))
        for n in self.anchors:
            ref = plus[n][None][0][1]
            F = ref["phi"].size
            J, Jd = np.zeros((F, K)), np.zeros((8, K))
            Jp, Jl = np.zeros(K), np.zeros(K)
            Jk, JL = np.zeros((len(TIMBRE_SATURATION), K)), np.zeros((ref["L"].size, K))
            level = math.log(band_floor(ref["audio"]))
            d_valid = ref["d_valid"].copy()
            p_valid = ref["pitch"] is not None
            for i in np.flatnonzero(self.free):
                (z1, a), (z2, b) = plus[n][i]
                span = z1 - z2
                J[:, i] = (a["phi"] - b["phi"]) / span
                Jd[:, i] = (a["d"] - b["d"]) / span
                Jk[:, i] = (a["timbre_saturation"] - b["timbre_saturation"]) / span
                JL[:, i] = (np.logaddexp(a["L"], level) - np.logaddexp(b["L"], level)).ravel() / span
                d_valid &= a["d_valid"] & b["d_valid"]
                Jl[i] = (a["loudness"] - b["loudness"]) / span
                if p_valid and a["pitch"] is not None and b["pitch"] is not None:
                    Jp[i] = (a["pitch"] - b["pitch"]) / span
                else:
                    p_valid = False
            JtJ = J.T @ J
            lam = RIDGE * max(float(np.linalg.eigvalsh(JtJ).max()), 1e-12)
            self.G[n] = JtJ + lam * np.diag(np.where(self.free, 1.0, 1e6))
            self.J[n], self.Jd[n], self.Jd_valid[n] = J, Jd, d_valid
            self.Jk[n], self.JL[n], self.L[n] = Jk, JL, (ref["L"], level)
            rows = [Jl / LOUDNESS_TOLERANCE] + ([Jp / PITCH_TOLERANCE] if p_valid else [])
            self.C[n] = invariant_rows(np.array(rows))

    def project(self, n, w):
        """w with its pitch/loudness component removed in the metric: the nearest move (in G)
        that keeps the invariants, w - G^-1 C^T (C G^-1 C^T)^-1 C w (CONTROL-DESIGN.md §4)."""
        w = np.where(self.free, w, 0.0)
        C = self.C[n]
        if C.size:
            Gi = np.linalg.pinv(self.G[n])
            w = w - Gi @ C.T @ np.linalg.pinv(C @ Gi @ C.T, rcond=1e-9) @ (C @ w)
        w[~self.free] = 0.0
        return w

    def direction(self, n, target_row, extra_rows=()):
        """Least-change z move with target_row . w = 1, invariants and extra rows held at 0."""
        rows = [target_row] + list(extra_rows) + list(self.C[n])
        w = constrained(self.G[n], np.array(rows), [1.0] + [0.0] * (len(rows) - 1))
        w[~self.free] = 0.0
        return w


# ----------------------------------------------------------------------------- novelty

def _stretch(L, r):
    if r == 1.0:
        return L
    t = np.arange(L.shape[0])
    source = np.clip(t / r, 0, L.shape[0] - 1)
    return np.stack([np.interp(source, t, L[:, b]) for b in range(L.shape[1])], 1)


def _reverb(x, t60, wet, seed=7):
    from scipy.signal import fftconvolve
    if t60 <= 0 or wet <= 0:
        return x
    n = int(min(t60, 1.2) * SR)
    rng = np.random.default_rng(seed)
    ir = rng.standard_normal(n) * np.exp(-6.91 * np.arange(n) / (t60 * SR))
    ir /= np.sqrt((ir ** 2).sum())
    return x + wet * fftconvolve(x, ir)[:x.size]


def _saturate(x, drive):
    if drive <= 0:
        return x
    peak = max(float(np.abs(x).max()), 1e-9)
    return np.tanh(drive * x / peak) / math.tanh(drive) * peak


def _chorus(x, seed_phase=0.0):
    """Two modulated delay voices (10 and 14 ms, 3 ms deep) under the dry sound."""
    t = np.arange(x.size)
    out = x.copy()
    for delay, rate, phase in ((0.010, 0.7, 0.0), (0.014, 1.1, 1.7)):
        d = (delay + 0.003 * np.sin(2 * np.pi * rate * t / SR + phase + seed_phase)) * SR
        out = out + 0.7 * np.interp(t - d, t, x, left=0.0)
    return out / 1.4


def _octave_layer(L, direction):
    """Log bands of the sound plus a copy one octave up or down at the same level."""
    bands = np.arange(L.shape[1])
    per_octave = (perceptual.BANDS + 1) / math.log2(SR / 2 / perceptual.MINIMUM_HZ)
    source = bands - direction * per_octave
    moved = np.stack([np.interp(source, bands, row, left=-69.0, right=-69.0) for row in L])
    return np.logaddexp(L, moved)


def _hold(L, note_off):
    """A sampler's sustain loop: from just before note-off the last held frames go on."""
    stop = int((note_off - 0.05) * SR / (NOVELTY_FFT // 4))
    out = L.copy()
    out[stop:] = L[max(stop - 4, 0):stop].mean(0)
    return out


class EffectsChain:
    """The best imitation of a changed sound by one sampler + effects setting on the original.

    All arrays are [note x velocity, frame, band] raw log band power. The discrete effects
    (saturation, reverb, chorus or octave layer, time stretch, sustain loop) run on the base
    renders; on top the chain adds the gain

        Gamma[t, b] = g[b] + h[t] + u[t] p[b]      (match EQ, gain envelope, filter envelope),

    shared by every note and velocity, and then each note's audibility floor is applied, so a
    gain cannot conjure sound out of silence. g, h, u, p minimise the reported distance D
    itself (Gauss-Newton through the floor). The discrete settings are searched one effect at
    a time from the neutral chain until none improves.
    Distances are rms differences of floored log power weighted by audibility (0 at the
    floor, 1 at the loudest band frame), so a uniform 1 dB change is D = 1 dB = JND.
    """

    def __init__(self, measurement, note_off=None):
        self.note_off = note_off or NOTE_OFF
        self.base = measurement.base
        self.keys = sorted(measurement.base)
        self.raw0 = np.stack([measurement.base[k]["L"] for k in self.keys])
        self.floor = np.log(np.array([measurement.floor[k] for k in self.keys]))[:, None, None]
        self.top = self.floor + math.log(1e6)
        self.audio = [measurement.base[k]["audio"].mean(1) for k in self.keys]
        self.axes = {"saturation": SATURATION, "reverb": REVERB, "layer": LAYERS, "stretch": STRETCH, "hold": HOLD}
        self.neutral = {"saturation": 0.0, "reverb": (0.0, 0.0), "layer": "none", "stretch": 1.0, "hold": False}
        D2 = np.diff(np.eye(self.raw0.shape[2]), 2, axis=0)
        self.smooth = D2.T @ D2
        self._cache = {}

    def processed(self, setting):
        """Base renders through the discrete effects of `setting`."""
        audio_key = (setting["saturation"], setting["reverb"], setting["layer"])
        if audio_key not in self._cache:
            out = []
            for x in self.audio:
                y = _saturate(x, setting["saturation"])
                if setting["layer"] == "chorus":
                    y = _chorus(y)
                L = log_bands(_reverb(y, *setting["reverb"]))
                if setting["layer"].startswith("octave"):
                    L = _octave_layer(L, 1 if setting["layer"] == "octave_up" else -1)
                out.append(L)
            self._cache[audio_key] = np.stack(out)
        X = self._cache[audio_key]
        if setting["stretch"] != 1.0:
            X = np.stack([_stretch(L, setting["stretch"]) for L in X])
        if setting["hold"]:
            X = np.stack([_hold(L, self.note_off) for L in X])
        return X

    def floored(self, raw):
        return np.logaddexp(raw, self.floor)

    def audibility(self, *raws):
        level = np.maximum.reduce([self.floored(r) for r in raws])
        return np.clip((level - self.floor) / (self.top - self.floor), 0.0, 1.0)

    def residual(self, raw_a, raw_b):
        """Weighted difference whose Euclidean norm is distance(raw_a, raw_b)."""
        a, b = self.floored(raw_a), self.floored(raw_b)
        w = np.clip((np.maximum(a, b) - self.floor) / (self.top - self.floor), 0.0, 1.0)
        return np.sqrt(w / max(w.sum(), 1e-12)) * (a - b)

    def distance(self, raw_a, raw_b):
        return float(np.linalg.norm(self.residual(raw_a, raw_b)))

    def match(self, Y, X, iterations=6):
        """(D, X + Gamma) for the gains that bring X closest to Y."""
        g, h = np.zeros(X.shape[2]), np.zeros(X.shape[1])
        u, p = np.zeros(X.shape[1]), np.zeros(X.shape[2])
        fy = self.floored(Y)
        span = self.top - self.floor
        best, best_Z = math.inf, X
        for it in range(iterations + 1):
            gamma = g[None, :] + h[:, None] + np.outer(u, p)
            Z = X + gamma
            fz = np.logaddexp(Z, self.floor)
            w = np.clip((np.maximum(fy, fz) - self.floor) / span, 0.0, 1.0)
            d = math.sqrt((w * (fy - fz) ** 2).sum() / max(w.sum(), 1e-12))
            if d < best:
                best, best_Z = d, Z
            if it == iterations:
                break
            # d floored / d raw = s; weighted normal equations summed over notes
            s = np.exp(Z - fz)
            W = (w * s * s).sum(0) + 1e-9
            T = gamma + (w * s * (fy - fz)).sum(0) / W        # [frame, band] target for Gamma
            for _ in range(3):
                h = (W * (T - g - np.outer(u, p))).sum(1) / W.sum(1)
                h = np.minimum(h, GAIN_LIMIT)
                wb = W.sum(0)
                rb = (W * (T - h[:, None] - np.outer(u, p))).sum(0)
                g = np.linalg.solve(np.diag(wb) + EQ_SMOOTHING * wb.mean() * self.smooth, rb)
                g = np.clip(g, -math.inf, GAIN_LIMIT)
                E = T - g - h[:, None]
                if not p.any():
                    p = np.linspace(-1.0, 1.0, p.size)        # start as a tilt that moves in time
                u = (W * E * p).sum(1) / np.maximum((W * p * p).sum(1), 1e-9)
                u = np.convolve(np.pad(u, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid")
                p = np.linalg.solve(np.diag((W * (u * u)[:, None]).sum(0) + 1e-9)
                                    + EQ_SMOOTHING * max((W * (u * u)[:, None]).sum(0).mean(), 1e-9) * self.smooth,
                                    (W * E * u[:, None]).sum(0))
                peak = np.abs(p).max()
                if peak > 0:
                    p, u = p / peak, np.clip(u * peak, -GAIN_LIMIT, GAIN_LIMIT)
        return best, best_Z

    def fit(self, Y, full=False):
        """(D(Y, best chain), D(Y, base), chain setting) over all notes and velocities at once.

        With full=True also the residual Y - best chain as a unit-D vector (see residual).
        """
        base = self.distance(Y, self.raw0)
        setting = dict(self.neutral)
        best, Z = self.match(Y, self.processed(setting))
        improved = True
        while improved and base > 0:
            improved = False
            for axis, options in self.axes.items():
                for option in options:
                    if option == setting[axis]:
                        continue
                    trial = dict(setting, **{axis: option})
                    d, trial_Z = self.match(Y, self.processed(trial))
                    if d < best * (1 - 1e-3):
                        best, Z, setting, improved = d, trial_Z, trial, True
        if best >= base:
            best, Z, setting = base, self.raw0, None
        if full:
            return best, base, setting, self.residual(Y, Z).astype(np.float32).ravel()
        return best, base, setting


def _fit_task(Y):
    return _WORKER["chain"].fit(Y, full=True)


def _init_chain(chain):
    _WORKER["chain"] = chain


class FitPool:
    """Effects chain fits, in parallel when workers > 1."""

    def __init__(self, chain, workers):
        self.chain = chain
        self.executor = (ProcessPoolExecutor(workers, initializer=_init_chain, initargs=(chain,))
                         if workers > 1 else None)

    def map(self, targets):
        if self.executor is None:
            return [self.chain.fit(Y, full=True) for Y in targets]
        return list(self.executor.map(_fit_task, targets))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()


# ----------------------------------------------------------------------------- candidates

def evaluate(measurement, fits, calibration, candidates):
    """Render every candidate at c = -1, -.5, .5, 1 on every note and velocity and score it."""
    space, pool, chain = measurement.space, measurement.pool, fits.chain
    jobs, layout = [], []
    for ci, cand in enumerate(candidates):
        for n in measurement.anchors:
            zdir = cand["z"][n] * cand["scale"][n]
            for v in VELOCITIES:
                for c in (-1.0, -0.5, 0.5, 1.0):
                    if cand.get("linear") is not None:
                        p = np.asarray(space.doc["tensors"]["parameters"]["values"], np.float64) + c * cand["linear"]
                        jobs.append(("p", p, n, v, True))
                    else:
                        jobs.append(("z", c * zdir, n, v, True))
                    layout.append((ci, n, v, c))
    results = pool.map(jobs)
    table = {}
    for (ci, n, v, c), r in zip(layout, results):
        table[(ci, n, v, c)] = r
    for ci, cand in enumerate(candidates):
        cand["renders"] = all(table[(ci, n, v, c)] is not None for n in measurement.anchors for v in VELOCITIES
                              for c in (-1.0, -0.5, 0.5, 1.0))
    sided = [(ci, c) for ci, cand in enumerate(candidates) if cand["renders"] for c in (-1.0, 1.0)]
    fitted = dict(zip(sided, fits.map([np.stack([table[(ci, n, v, c)]["L"] for n, v in chain.keys])
                                       for ci, c in sided])))
    for ci, cand in enumerate(candidates):
        if not cand["renders"]:
            continue
        keys = chain.keys
        sides = {}
        for c in (-1.0, 1.0):
            fit, base, setting, residual = fitted[(ci, c)]
            curvature = _curvature([table[(ci, n, v, c)]["path"] for n, v in keys],
                                   [table[(ci, n, v, c / 2)]["path"] for n, v in keys],
                                   [measurement.base[k]["path"] for k in keys])
            sides[c] = {"effect": base / JND, "n_rel": fit / max(base, 1e-12), "n_abs": fit / JND,
                        "curvature": curvature, "chain": setting, "residual": residual}
        cand["effect"] = float(np.mean([s["effect"] for s in sides.values()]))
        cand["n_rel"] = float(np.mean([s["n_rel"] for s in sides.values()]))
        cand["n_abs"] = float(np.mean([s["n_abs"] for s in sides.values()]))
        cand["curvature"] = float(max(s["curvature"] for s in sides.values()))
        cand["chain"] = {str(int(c)): s["chain"] for c, s in sides.items()}
        # Both knob ends as one vector of what no effects setting gives, in JND.
        cand["residual"] = np.concatenate([s["residual"] for s in sides.values()]) / (math.sqrt(2) * JND)
        cand["timbre_saturation_moves"] = {
            c: np.mean([table[(ci, n, v, c)]["timbre_saturation"] - measurement.base[(n, v)]["timbre_saturation"]
                        for n, v in keys], axis=0) for c in (-1.0, 1.0)}
        pitch, loud = [], []
        moves = []
        for n, v in keys:
            b = measurement.base[(n, v)]
            for c in (-1.0, 1.0):
                r = table[(ci, n, v, c)]
                loud.append(abs(r["loudness"] - b["loudness"]))
                if r["pitch"] is not None and b["pitch"] is not None:
                    pitch.append(abs(r["pitch"] - b["pitch"]))
            moves.append((table[(ci, n, v, 1.0)], table[(ci, n, v, -1.0)], b))
        cand["pitch_cents_p90"] = float(np.percentile(pitch, 90)) if pitch else None
        cand["loudness_db_p90"] = float(np.percentile(loud, 90))
        cand["invariant"] = ((cand["pitch_cents_p90"] is None or cand["pitch_cents_p90"] <= PITCH_LIMIT)
                             and cand["loudness_db_p90"] <= LOUDNESS_LIMIT)
        cand["descriptor_moves"] = _descriptor_moves(moves, calibration)
    return candidates


def _curvature(one, half, zero):
    """Second difference along the knob path (path_features), relative to the first: 0 when straight."""
    one, half, zero = (np.concatenate(x) for x in (one, half, zero))
    return float(np.linalg.norm(one - 2 * half + zero) / max(np.linalg.norm(one - zero), 1e-12))


def _descriptor_moves(moves, calibration):
    """Mean percentile (or raw, without calibration) change of each descriptor at +1 and -1."""
    up, down, ok = [], [], []
    for plus, minus, base in moves:
        valid = plus["d_valid"] & minus["d_valid"] & base["d_valid"]
        if calibration is not None:
            p, m, b = (calibration.percentile(x["d"]) for x in (plus, minus, base))
        else:
            p, m, b = plus["d"], minus["d"], base["d"]
        up.append(p - b)
        down.append(m - b)
        ok.append(valid)
    up, down, ok = np.array(up), np.array(down), np.array(ok)
    out = {}
    for k, name in enumerate(wf.DESCRIPTORS):
        if ok[:, k].sum() == 0:
            continue
        u, d = up[ok[:, k], k], down[ok[:, k], k]
        out[name] = {"up": float(u.mean()), "down": float(d.mean()),
                     "right_way": float(np.mean((u > 0) & (d < 0)))}
    return out


def bank_b(measurement, calibration):
    """Measured wave knobs: one per descriptor, per-anchor directions."""
    space = measurement.space
    room = space.room()
    candidates = []
    for k, name in enumerate(wf.DESCRIPTORS):
        z, s = {}, {}
        for n in measurement.anchors:
            if not measurement.Jd_valid[n][k] or not np.any(measurement.Jd[n][k]):
                break
            w = measurement.direction(n, measurement.Jd[n][k])
            z[n], s[n] = w, scale(w, room)
        else:
            if all(s[n] > 0 for n in measurement.anchors):
                candidates.append({"name": name, "source": "measured", "descriptor": k, "z": z, "scale": s})
    return candidates


def bank_a_candidates(measurement):
    """Every free coordinate moved alone, then projected onto the invariants.

    The projection keeps the move as close to the coordinate's own move as the metric allows;
    a least-norm solve with w_i = 1 would instead recruit the other coordinates to cancel it.
    """
    space = measurement.space
    room = space.room()
    candidates = []
    for i in np.flatnonzero(measurement.free):
        unit = np.zeros(space.K)
        unit[i] = 1.0
        z, s = {}, {}
        for n in measurement.anchors:
            w = measurement.project(n, unit)
            z[n], s[n] = w, scale(w, room)
        if all(s[n] > 0 for n in measurement.anchors):
            candidates.append({"name": space.coords[i]["name"], "source": "coordinate", "coordinate": int(i),
                               "z": z, "scale": s})
    return candidates


def novel_modes(measurement, chain, count=NOVEL_MODES):
    """Directions whose inimitable change is largest, in closed form at the loaded sound.

    With J the audibility-weighted log band Jacobian over all anchors, T the changes the
    effects chain can make to first order (any EQ, any gain envelope, a little of every
    discrete effect) and R = diag(largest allowed move of each coordinate), the directions
    are w = R y for the top eigenvectors y of

        N J_perp^T J_perp N,    J_perp = (I - T T^+) J R,    N = projector off the invariants.

    They mix coordinates, so one knob moves together what is novel together; the render
    check in evaluate() still decides whether they are kept.
    """
    space = measurement.space
    room = space.room()
    reach = np.where(measurement.free, np.minimum(room, TRUST), 0.0)
    loud = max(VELOCITIES)
    J, tangents, weights = [], [], []
    settings = [dict(chain.neutral, saturation=SATURATION[1] if len(SATURATION) > 1 else 0.0),
                dict(chain.neutral, reverb=REVERB[1] if len(REVERB) > 1 else (0.0, 0.0)),
                dict(chain.neutral, layer="chorus"), dict(chain.neutral, stretch=1.05), dict(chain.neutral, hold=True)]
    effects = [chain.floored(chain.processed(s)) - chain.floored(chain.raw0) for s in settings]
    for n in measurement.anchors:
        raw, level = measurement.L[n]
        floored = np.logaddexp(raw, level)
        weights.append(np.clip((floored - level) / math.log(1e6), 0.0, 1.0))
        J.append(measurement.JL[n] * reach)
        k = chain.keys.index((n, loud))
        frames, bands = raw.shape
        s = np.exp(raw - floored)
        T = np.zeros((frames * bands, bands + frames + len(effects)))
        for b in range(bands):
            T[np.arange(frames) * bands + b, b] = s[:, b]
        for t in range(frames):
            T[t * bands:(t + 1) * bands, bands + t] = s[t]
        for e, effect in enumerate(effects):
            T[:, bands + frames + e] = effect[k].ravel()
        tangents.append(T)
    w = np.sqrt(np.concatenate([x.ravel() for x in weights]))
    w /= math.sqrt(max((w ** 2).sum(), 1e-12))
    J = np.concatenate(J) * w[:, None]
    T = np.concatenate(tangents) * w[:, None]
    TtT = T.T @ T
    TtT += 1e-6 * max(float(np.trace(TtT)) / TtT.shape[0], 1e-12) * np.eye(TtT.shape[0])
    J = J - T @ np.linalg.solve(TtT, T.T @ J)
    rows = [measurement.C[n] * reach for n in measurement.anchors if measurement.C[n].size]
    N = np.eye(space.K)
    if rows:
        _, sv, vt = np.linalg.svd(np.vstack(rows) / math.sqrt(len(rows)), full_matrices=False)
        V = vt[sv > 1.0]                                      # moves pitch or loudness past one tolerance
        N = N - V.T @ V
    JN = J @ N
    values, vectors = np.linalg.eigh(JN.T @ JN)
    out = []
    for value, y in sorted(zip(values, vectors.T), key=lambda p: -p[0])[:count]:
        if value <= 1e-8 * max(values.max(), 1e-30) or value <= 0:
            break
        shared = reach * y
        z = {n: measurement.project(n, shared) for n in measurement.anchors}
        size = {n: scale(z[n], room) for n in measurement.anchors}
        if all(size[n] > 0 for n in measurement.anchors):
            main = np.argsort(-np.abs(y))[:3]
            name = " + ".join(("-" if y[i] * y[main[0]] < 0 else "") + space.coords[i]["name"]
                              for i in main if abs(y[i]) >= 0.35 * abs(y[main[0]]))
            out.append({"name": name, "source": "novel-mode", "z": z, "scale": size})
    return out


# ----------------------------------------------------------------------------- timbre saturation

def one_sided_scale(w, bounds, trust=RISING_TRUST):
    """Like scale(), but only the bounds the move heads for count."""
    if np.abs(w).max() <= 1e-12:
        return 0.0
    moved = np.flatnonzero(np.abs(w) > 1e-9 * np.abs(w).max())
    limits = [bounds[i, 1] / w[i] if w[i] > 0 else bounds[i, 0] / w[i] for i in moved]
    return float(max(min([trust / np.abs(w).max()] + limits), 0.0))


def specific_rise(rise, k, cross=TIMBRE.cross):
    """Rise of kind k minus `cross` times the mean absolute move of the other kinds (last axis = kinds)."""
    rise = np.asarray(rise)
    return rise[..., k] - cross * np.abs(np.delete(rise, k, axis=-1)).mean(-1)


def _depths_only(space, moves):
    """Whether the z moves turn nothing but modulator depths. Those reach no pitch parameter, so
    pitch holds by construction, while the peak a deep FM spectrum is read at may still jump."""
    rest = np.setdiff1d(np.arange(space.K), space.modulators)
    return not any(np.any(z[rest]) for z in moves)


def search_rising(measurement, bank, spread, extra=(), moves=None):
    """One full-range direction per kind, found on renders instead of gradients.

    The kinds bend along long moves (a partial that leaves one harmonic nears the next), so a
    gradient at the loaded sound misses most of the range. From the loaded sound, every free
    coordinate, and every whole z move in `extra`, is tried at its far positions; those that
    raise kind k specifically are then added one at a time, best first, and kept only if the
    combination scores higher. Pitch and loudness past their tolerance cost score. One z for
    all notes, judged on two of them. `moves` replaces the coordinate moves.
    """
    space, pool = measurement.space, measurement.pool
    notes = [measurement.anchors[i] for i in sorted({len(measurement.anchors) // 4,
                                                     3 * (len(measurement.anchors) - 1) // 4})]
    bounds = np.clip(space.z_bounds(), -RISING_TRUST, RISING_TRUST)
    K, kinds = space.K, range(len(bank.kinds))
    steady = moves is not None and _depths_only(space, moves)

    def scores(points):
        jobs = [("z", z, n, JACOBIAN_VELOCITY, bank.key) for z in points for n in notes]
        results = pool.map(jobs)
        out = np.full((len(points), len(bank.kinds)), -np.inf)
        for i in range(len(points)):
            rows = results[i * len(notes):(i + 1) * len(notes)]
            if any(r is None for r in rows):
                continue
            rise = np.mean([(r[bank.key] - b[bank.key]) / spread
                            for r, b in zip(rows, base)], axis=0)
            cost = 0.0                        # of the worst note, in tolerances past the first
            for r, b in zip(rows, base):
                cost = max(cost, abs(r["loudness"] - b["loudness"]) / LOUDNESS_TOLERANCE - 1)
                if not steady and r["pitch"] is not None and b["pitch"] is not None:
                    cost = max(cost, abs(r["pitch"] - b["pitch"]) / PITCH_TOLERANCE - 1)
            out[i] = [float(specific_rise(rise, k, bank.cross)) - 0.5 * cost for k in kinds]
        return out

    base = pool.map([("z", np.zeros(K), n, JACOBIAN_VELOCITY, bank.key) for n in notes])
    singles = list(moves or ())
    for i in np.flatnonzero(measurement.free) if moves is None else ():
        for side in (0, 1):
            for f in (0.5, 1.0):
                if abs(f * bounds[i, side]) > 1e-6:
                    z = np.zeros(K)
                    z[i] = f * bounds[i, side]
                    singles.append(z)
    singles += [np.clip(z, bounds[:, 0], bounds[:, 1]) for z in extra]
    if not singles:
        return {}
    alone = scores(singles)
    order = {k: [j for j in np.argsort(-alone[:, k]) if alone[j, k] > 0] for k in kinds}
    best = {k: (np.zeros(K), 0.0) for k in kinds}
    for step in range(max((len(o) for o in order.values()), default=0)):
        trial = {}
        for k in kinds:                       # the kinds advance together: one parallel batch
            if step < len(order[k]):
                move = singles[order[k][step]]
                trial[k] = np.where(move != 0, move, best[k][0])
        result = scores(list(trial.values()))
        for row, (k, z) in enumerate(trial.items()):
            if result[row, k] > best[k][1]:
                best[k] = (z, float(result[row, k]))
    return {k: z for k, (z, value) in best.items() if value > 0}


def searched_candidates(measurement, bank, spread, extra=(), moves=None):
    """search_rising's directions as candidates; all there is for Bank D, whose kinds count states
    and so have no useful gradient."""
    return [{"name": bank.kinds[k], "kind": k, "source": "search", "z": {n: z for n in measurement.anchors},
             "scale": {n: 1.0 for n in measurement.anchors}}
            for k, z in search_rising(measurement, bank, spread, extra, moves).items()]


def modulator_candidates(measurement, spread):
    """Bank D over the depths of the modulators.

    Early and late change have a source of their own and turn nothing else, so neither knob
    reaches into the other's part of the note. The other kinds choose among the oscillators:
    each group, their sum, and what the search adds.
    """
    space = measurement.space
    groups = {}
    for i in space.modulators:
        groups.setdefault(space.coords[i]["name"].split(" ")[0], np.zeros(space.K))[i] = 1.0
    own = {name: groups.pop(name) for name in ("early", "late") if name in groups}
    names = list(groups)
    moves = {" + ".join(names[j] for j in range(len(names)) if mask >> j & 1):
             sum(groups[names[j]] for j in range(len(names)) if mask >> j & 1) for mask in range(1, 2 ** len(names))}
    alone = [f * np.eye(space.K)[i] for i in space.modulators for f in (0.5, 1.0)
             if any(z[i] for z in groups.values())]
    out = searched_candidates(measurement, COMPLEXITY, spread, moves=alone + [f * z for z in moves.values()
                                                                              for f in (0.5, 1.0)])
    out = [c for c in out if c["name"].split("_")[0] not in own]
    return out + [{"name": kind, "kind": k, "source": name, "z": {n: z for n in measurement.anchors},
                   "scale": {n: 1.0 for n in measurement.anchors}}
                  for k, kind in enumerate(COMPLEXITY.kinds)
                  for name, z in ({kind: own[kind.split("_")[0]]} if kind.split("_")[0] in own else moves).items()]


def bank_c_candidates(measurement, spread, others=()):
    """Upward directions for every kind of timbre saturation (Bank C).

    Per kind k, the best full-range move search_rising finds, and the least perceptual change per
    unit of rise that pays for moving the other kinds:

        min_w w^T (G + mu sum_{j != k} a_j a_j^T) w   s.t.  a_k w = 1,  C w = 0,

    a_j the calibrated gradient of kind j. `others` are already rendered Bank A candidates;
    the two whose rendered ends raised kind k most specifically join.
    """
    space = measurement.space
    bounds = space.z_bounds()
    out = []

    def add(k, z, source):
        size = {n: one_sided_scale(z[n], bounds) for n in measurement.anchors}
        if all(v > 0 for v in size.values()):
            out.append({"name": TIMBRE_SATURATION[k], "kind": k, "source": source, "z": z, "scale": size})

    out.extend(searched_candidates(measurement, TIMBRE, spread))
    for k in range(len(TIMBRE_SATURATION)):
        least = {}
        for n in measurement.anchors:
            a = measurement.Jk[n] / spread[:, None]
            if not np.any(a[k]):
                break
            other = np.delete(a, k, axis=0)
            weight = RISING_CROSS * float(
                np.trace(measurement.G[n][np.ix_(measurement.free, measurement.free)]) / max((a ** 2).sum(), 1e-12))
            G = measurement.G[n] + weight * other.T @ other
            w = constrained(G, np.vstack([a[k]] + list(measurement.C[n])), [1.0] + [0.0] * len(measurement.C[n]))
            w[~measurement.free] = 0.0
            least[n] = w
        else:
            add(k, least, "least change")
        ranked = []
        for cand in others:
            for c, move in cand.get("timbre_saturation_moves", {}).items():
                specific = float(specific_rise(move / spread, k))
                if specific > 0:
                    ranked.append((specific, c, cand))
        for _, c, cand in sorted(ranked, key=lambda r: -r[0])[:2]:
            add(k, {n: c * cand["z"][n] for n in measurement.anchors}, cand["name"])
    return out


def evaluate_rising(measurement, fits, bank, spread, candidates):
    """Render every candidate of `bank` on RISING_GRID; keep the range over which it rises.

    `reach` is the largest grid point up to which the mean rise is strictly increasing, the
    note-wise rise is positive on CONSISTENCY of notes and pitch and loudness hold. The knob
    is rescaled so that 1 is that point. A knob cut at the first grid point is measured once
    more on its shortened range, so that its rise is known inside it.
    """
    _rises(measurement, fits.chain, bank, spread, candidates)
    short = [c for c in candidates if c["reach"] == RISING_GRID[0]]
    _rises(measurement, fits.chain, bank, spread, short)
    moved = [c for c in candidates if c["reach"] > 0]
    ends = {}
    for cand in moved:                        # several kinds may try the same move
        cand["at"] = b"".join((cand["z"][n] * cand["scale"][n]).tobytes() for n in measurement.anchors)
        ends.setdefault(cand["at"], cand.pop("end"))
    fitted = dict(zip(ends, fits.map(list(ends.values()))))
    for cand in moved:
        fit, base, setting, _ = fitted[cand.pop("at")]
        cand.update(effect=base / JND, n_rel=fit / max(base, 1e-12), n_abs=fit / JND, chain=setting)
    return candidates


def _rises(measurement, chain, bank, spread, candidates):
    """Fill reach, curve, rise and the band levels at the knob's end; rescale to the reach."""
    keys, base = chain.keys, [chain.base[key] for key in chain.keys]
    layout, jobs = {}, {}
    for ci, cand in enumerate(candidates):
        for n, v in keys:
            for c in RISING_GRID:
                z = c * cand["z"][n] * cand["scale"][n]
                layout[(ci, n, v, c)] = (z.tobytes(), n, v)
                # The long held note carries everything Bank D needs; Bank C needs the full measurement.
                jobs[layout[(ci, n, v, c)]] = ("z", z, n, v, bank.key if bank is COMPLEXITY else False)
    results = dict(zip(jobs, measurement.pool.map(list(jobs.values()))))
    table = {key: results[job] for key, job in layout.items()}
    for ci, cand in enumerate(candidates):
        k = cand["kind"]
        own = bank is COMPLEXITY and cand["source"] == bank.kinds[k]
        steady = _depths_only(measurement.space, cand["z"].values())
        cand["reach"], last, curve = 0.0, 0.0, [np.zeros(len(bank.kinds))]
        for c in RISING_GRID:
            rows = [table[(ci, n, v, c)] for n, v in keys]
            if any(r is None for r in rows):
                break
            rise = np.array([(r[bank.key] - b[bank.key]) / spread for r, b in zip(rows, base)])
            loud = np.percentile([abs(r["loudness"] - b["loudness"]) for r, b in zip(rows, base)], 90)
            pitch = [abs(r["pitch"] - b["pitch"]) for r, b in zip(rows, base)
                     if r["pitch"] is not None and b["pitch"] is not None]
            # A complexity count may not have moved yet on the least sensitive notes: it must not fall.
            up = rise[:, k] >= 0 if own or bank is COMPLEXITY and c < RISING_GRID[-1] else rise[:, k] > 0
            if own:
                # A source of its own: more depth moves further even where the length of change has filled
                # its part of the note, or first cancels a movement the sound already has there.
                if loud > LOUDNESS_LIMIT:
                    break
                longer = rise[:, k].mean() > 0 and np.mean(up) >= CONSISTENCY
            elif (rise[:, k].mean() <= last or np.mean(up) < CONSISTENCY or loud > LOUDNESS_LIMIT
                    or (not steady and pitch and np.percentile(pitch, 90) > PITCH_LIMIT)):
                break
            last = max(last, float(rise[:, k].mean()))
            curve.append(rise.mean(0))
            if own and not longer:
                continue
            cand["reach"], cand["loudness_db_p90"] = c, float(loud)
            cand["pitch_cents_p90"] = float(np.percentile(pitch, 90)) if pitch else None
        cand["curve"] = np.array(curve[:1 + sum(c <= cand["reach"] for c in RISING_GRID)])
        cand["rise"] = cand["curve"][-1]
        if cand["reach"] > 0:
            cand["scale"] = {n: s * cand["reach"] for n, s in cand["scale"].items()}
            cand["end"] = np.stack([table[(ci, n, v, cand["reach"])]["L"] for n, v in keys])


def _same_move(a, b):
    """Mean cosine of two candidates' z moves over their notes is above 0.9."""
    cosines = [a["z"][n] @ b["z"][n] / max(np.linalg.norm(a["z"][n]) * np.linalg.norm(b["z"][n]), 1e-12)
               for n in a["z"]]
    return float(np.mean(cosines)) > 0.9


def select_rising(bank, candidates):
    """The best verified candidate per kind: specific rise times the share effects cannot imitate.

    Bank D assigns different moves to its kinds instead, see _distinct.
    """
    chosen, verified = [], []
    for k in range(len(bank.kinds)):
        ok = []
        for cand in (c for c in candidates if c["kind"] == k):
            other = np.abs(np.delete(cand["rise"], k))
            cand["score"] = float(specific_rise(cand["rise"], k, bank.cross)) * cand.get("n_rel", 0.0)
            reasons = []
            if len(cand["curve"]) < 3:
                reasons.append("does not keep rising")
            else:
                if cand["rise"][k] < RISING_MIN:
                    reasons.append(f"rises only {cand['rise'][k]:.2f} spreads")
                # Kinds of complexity rise together; _distinct shares the moves out instead.
                if bank is TIMBRE and other.max() > cand["rise"][k]:
                    reasons.append(f"another kind of {bank.label} moves further")
                if cand["effect"] < 1:
                    reasons.append("inaudible")
            cand["rejected"] = reasons
            if not reasons:
                ok.append(cand)
        if bank is COMPLEXITY:
            verified.extend(ok)
        elif ok:
            best = max(ok, key=lambda c: c["score"])
            for cand in ok:
                if cand is not best:
                    cand["rejected"] = ["a better direction for this kind"]
            chosen.append(best)
    return _distinct(verified, len(bank.kinds)) if bank is COMPLEXITY else chosen


def _distinct(candidates, count, keep=6):
    """One different move per kind of complexity, each the one most characteristic of its kind.

    A move's share of kind j is its rise over the largest any candidate for j reaches. A knob for
    kind k needs at least 0.6 of that and scores share_k minus the mean share of the others;
    the assignment with the most knobs, then the highest total, wins.
    """
    if not candidates:
        return []
    top = np.array([max([c["rise"][k] for c in candidates if c["kind"] == k] + [RISING_MIN]) for k in range(count)])
    options = []
    for k in range(count):
        mine = []
        for cand in (c for c in candidates if c["kind"] == k):
            share = np.clip(cand["rise"] / top, 0, 1)
            cand["score"] = float(share[k] - np.delete(share, k).mean())
            if share[k] >= 0.6:
                mine.append(cand)
        options.append(sorted(mine, key=lambda c: -c["score"])[:keep] + [None])
    best, value = [], (0, -math.inf)
    for pick in itertools.product(*options):
        knobs = [c for c in pick if c is not None]
        if any(_same_move(a, b) for a, b in itertools.combinations(knobs, 2)):
            continue
        total = (len(knobs), sum(c["score"] for c in knobs))
        if total > value:
            best, value = knobs, total
    for cand in candidates:
        if not any(cand is c for c in best):
            cand["rejected"] = ["a more characteristic move for this kind, or taken by another kind"]
    return best


def select_b(candidates):
    chosen = []
    for cand in candidates:
        moves = cand.get("descriptor_moves", {})
        own = moves.get(cand["name"])
        reasons = []
        if not cand.get("renders"):
            reasons.append("does not render")
        elif own is None:
            reasons.append("descriptor not measurable")
        else:
            if own["right_way"] < CONSISTENCY:
                reasons.append(f"right way on {own['right_way']:.0%} of notes")
            mine = (abs(own["up"]) + abs(own["down"])) / 2
            other = max(((abs(m["up"]) + abs(m["down"])) / 2 for d, m in moves.items() if d != cand["name"]),
                        default=0.0)
            if other > mine:
                reasons.append("another descriptor moves further")
            if not cand["invariant"]:
                reasons.append("pitch or loudness moves")
            if cand["effect"] < 1:
                reasons.append("inaudible")
        cand["rejected"] = reasons
        if not reasons:
            chosen.append(cand)
    return chosen


def select_a(candidates, limit=8):
    """Greedy: the next knob is the one that adds most inimitable change the chosen ones lack.

    Every candidate carries r = its rendered change minus the best effects chain, both knob
    ends, |r| ~ N_abs. The marginal novelty is |r - projection of r on the chosen r's|; a
    knob must keep MARGINAL_MIN of its own |r|, so combinations of chosen knobs count as
    redundant too, not only pairs.
    """
    eligible = []
    for cand in candidates:
        reasons = []
        if not cand.get("renders"):
            reasons.append("does not render")
        else:
            if cand["n_rel"] < N_REL_MIN:
                reasons.append(f"N_rel {cand['n_rel']:.2f} < {N_REL_MIN}")
            if cand["n_abs"] < N_ABS_MIN:
                reasons.append(f"N_abs {cand['n_abs']:.1f} < {N_ABS_MIN}")
            if not cand["invariant"]:
                reasons.append("pitch or loudness moves")
            # Path curvature is reported, not enforced: every representation tried so far reads a
            # gliding partial or a near-silent change as curved (CONTROL-DESIGN.md §10).
        cand["rejected"] = reasons
        if not reasons:
            eligible.append(cand)
    chosen, basis = [], []
    left = [c["residual"].astype(np.float64) for c in eligible]
    size = [max(float(np.linalg.norm(r)), 1e-12) for r in left]
    while eligible and len(chosen) < limit:
        marginal = [float(np.linalg.norm(r)) for r in left]
        fresh = [i for i in range(len(eligible)) if marginal[i] >= MARGINAL_MIN * size[i]]
        if not fresh:
            break
        i = max(fresh, key=lambda j: marginal[j])
        eligible[i]["marginal"] = marginal[i]
        chosen.append(eligible[i])
        taken = eligible[i]["residual"].astype(np.float64)
        for rows in (eligible, left, size):
            rows.pop(i)
        # The same move with the knob reversed is not a new control: take out both orders of the ends.
        for ends in (taken, np.roll(taken, taken.size // 2)):
            for q in basis:
                ends = ends - (ends @ q) * q
            norm = float(np.linalg.norm(ends))
            if norm > 1e-6 * float(np.linalg.norm(taken)):
                basis.append(ends / norm)
                left = [r - (r @ basis[-1]) * basis[-1] for r in left]
    for cand, r, whole in zip(eligible, left, size):
        cand["marginal"] = float(np.linalg.norm(r))
        cand["rejected"] = ["bank full" if cand["marginal"] >= MARGINAL_MIN * whole
                            else "chosen controls already cover it"]
    return chosen


# ----------------------------------------------------------------------------- linear fallback

def fallback(measurement, calibration):
    """Note-independent Bank B over the parameter tensor only: columns [P_mono, 8] or zeros.

    The plugin applies wave_features linearly in parameter values, so each knob is a single
    move from the sum of the anchor metrics, linearised at the base and verified by rendering
    exactly that linear move on every note.
    """
    space = measurement.space
    P = len(space.doc["tensors"]["parameters"]["values"])
    params = np.array([c["tensor"] == "parameters" for c in space.coords]) & measurement.free
    matrix = np.zeros((P, 8))
    if not params.any():
        return matrix, []
    G = sum(measurement.G[n] for n in measurement.anchors)
    G = G + np.diag(np.where(params, 0.0, 1e9 * max(float(np.trace(G)), 1.0)))
    C = np.vstack([measurement.C[n] for n in measurement.anchors if measurement.C[n].size])
    C = invariant_rows(C / math.sqrt(len(measurement.anchors))) if C.size else C
    room = space.room()
    dp = space.dp_dz()
    candidates = []
    for k, name in enumerate(wf.DESCRIPTORS):
        valid = [n for n in measurement.anchors if measurement.Jd_valid[n][k]]
        if not valid:
            continue
        a = np.mean([measurement.Jd[n][k] for n in valid], axis=0) * params
        if not np.any(a):
            continue
        w = constrained(G, np.vstack([a] + list(C)), [1.0] + [0.0] * len(C))
        w[~params] = 0.0
        s = scale(w, room)
        if s <= 0:
            continue
        linear = np.zeros(P)
        for i in np.flatnonzero(w):
            linear[space.coords[i]["index"]] = s * w[i] * dp[i]
        # the linear move must stay inside the bounds at |knob| = 1
        for i in np.flatnonzero(w):
            c = space.coords[i]
            room_p = min(c["value"] - c["min"], c["max"] - c["value"])
            if abs(linear[c["index"]]) > room_p > 0:
                linear *= room_p / abs(linear[c["index"]])
        candidates.append({"name": name, "source": "measured-linear", "descriptor": k,
                           "z": {n: w for n in measurement.anchors}, "scale": {n: s for n in measurement.anchors},
                           "linear": linear})
    return matrix, candidates


# ----------------------------------------------------------------------------- driver

def _record(space, measurement, cand):
    out = {"name": cand["name"], "source": cand["source"], "anchors": list(measurement.anchors),
           "directions": [[round(v, 6) for v in space.du(cand["z"][n] * cand["scale"][n])]
                          for n in measurement.anchors],
           "trust_radius": TRUST, "range": [-1, 1], "invariants": ["pitch", "loudness"]}
    if "kind" in cand:
        bank = COMPLEXITY if cand["name"] in COMPLEXITY.kinds else TIMBRE
        out.update({"source": bank.key, "trust_radius": RISING_TRUST, "range": [0, 1],
                    "unit": bank.units[cand["kind"]],
                    f"{bank.key}_moves": {name: round(float(v), 4) for name, v in zip(bank.kinds, cand["rise"])}})
    for key in ("effect", "n_rel", "n_abs", "marginal", "curvature", "pitch_cents_p90", "loudness_db_p90"):
        if cand.get(key) is not None:
            out[key if key not in ("n_rel", "n_abs") else {"n_rel": "novelty", "n_abs": "novelty_jnd"}[key]] = \
                round(float(cand[key]), 4)
    if "descriptor_moves" in cand:
        out["descriptor_moves"] = {k: {kk: round(vv, 4) for kk, vv in v.items()}
                                   for k, v in cand["descriptor_moves"].items()}
    return out


def _summary(cand):
    keys = ("name", "source", "effect", "n_rel", "n_abs", "marginal", "score", "reach", "curvature",
            "pitch_cents_p90", "loudness_db_p90",
            "rejected", "chain")
    out = {k: cand[k] for k in keys if k in cand}
    if "curve" in cand:
        out["curve"] = np.round(cand["curve"], 4).tolist()
    if "descriptor_moves" in cand and cand["name"] in cand["descriptor_moves"]:
        out["own_move"] = cand["descriptor_moves"][cand["name"]]
    return out


def with_modulators(doc, family):
    """(construction with slow oscillators at zero depth, their depth parameters); same sound."""
    _, bounds, _, metadata = _lib().make_document(family, np.full(64, 0.5))
    return slow.add_modulators(doc, metadata, bounds)


def measure_controls(doc, family, workers=4, calibration="default", modulators=()):
    """Measure the banks for monophonic construction `doc` of corpus family `family`.

    `doc, modulators` may come from with_modulators; Bank D then turns those depths.
    Returns (controls block, fallback matrix [P_mono, 8], report).
    """
    if calibration == "default":
        calibration = load_calibration()
    space = Space(doc, family, modulators)
    if not space.K:
        raise ValueError(f"{family} has no editable coordinates")
    spread, spread_d = load_spread(TIMBRE), load_spread(COMPLEXITY)
    pool, fits, long_fits = Pool(space, workers), None, None
    try:
        measurement = Measurement(space, pool)
        chain = EffectsChain(measurement)
        fits = FitPool(chain, workers)
        b = evaluate(measurement, fits, calibration, bank_b(measurement, calibration))
        a = evaluate(measurement, fits, calibration,
                     bank_a_candidates(measurement) + novel_modes(measurement, chain))
        c = evaluate_rising(measurement, fits, TIMBRE, spread, bank_c_candidates(measurement, spread, a))
        zero = np.zeros(space.K)
        keys = [(n, v) for n in measurement.anchors for v in VELOCITIES]
        held = pool.map([("z", zero, n, v, COMPLEXITY.key) for n, v in keys])
        if any(r is None for r in held):
            raise ValueError("the construction does not render a long note")
        long_note = SimpleNamespace(base=dict(zip(keys, held)),
                                    floor={key: band_floor(r["audio"]) for key, r in zip(keys, held)})
        long_fits = FitPool(EffectsChain(long_note, LONG_NOTE_OFF), workers)
        if modulators:
            candidates = modulator_candidates(measurement, spread_d)
        else:
            # Whole Bank A moves join the search: what is novel together may also unfold together.
            together = [sign * np.mean([x["z"][n] * x["scale"][n] for n in measurement.anchors], axis=0)
                        for x in a if x["source"] == "novel-mode" and x["renders"] for sign in (1, -1)]
            candidates = searched_candidates(measurement, COMPLEXITY, spread_d, together)
        d = evaluate_rising(measurement, long_fits, COMPLEXITY, spread_d, candidates)
        matrix, linear = fallback(measurement, calibration)
        linear = evaluate(measurement, fits, calibration, linear)
    finally:
        pool.close()
        for each in (fits, long_fits):
            if each is not None:
                each.close()
    chosen_b = select_b(b)
    chosen_a = select_a(a)
    chosen_c = select_rising(TIMBRE, c)
    chosen_d = select_rising(COMPLEXITY, d)
    indicators = np.mean([r[COMPLEXITY.key] for r in held], axis=0)
    for cand in select_b(linear):
        matrix[:, cand["descriptor"]] = cand["linear"]
    block = {"schema": SCHEMA, "family": family,
             "coordinates": [{k: c[k] for k in ("tensor", "index", "min", "max", "log", "name")}
                             for c in space.coords],
             "anchors": list(measurement.anchors), "velocities": list(VELOCITIES),
             "jnd": JND, "banks": {"A": [_record(space, measurement, c) for c in chosen_a],
                                   "B": [_record(space, measurement, c) for c in chosen_b],
                                   "C": [_record(space, measurement, c) for c in chosen_c],
                                   "D": [_record(space, measurement, c) for c in chosen_d]},
             "complexity": {"schema": complexity.SCHEMA, "held_seconds": LONG_NOTE_OFF,
                            **{name: round(float(v), 4) for name, v in zip(complexity.KINDS, indicators)}}}
    report = {"family": family, "anchors": list(measurement.anchors),
              "free_coordinates": int(measurement.free.sum()), "coordinates": space.K,
              "bank_a": [_summary(c) for c in sorted(a, key=lambda c: -c.get("n_abs", 0))],
              "bank_b": [_summary(c) for c in b],
              "bank_c": [_summary(x) for x in c],
              "bank_d": [_summary(x) for x in d], "complexity": block["complexity"],
              "fallback": [_summary(c) for c in linear]}
    return block, matrix, report


def attach(preset, mono, block, matrix, voices, stride_parameters):
    """Write `controls`, the wave_features fallback and parameter metadata into a poly preset."""
    preset["controls"] = dict(block, voices=voices, voice_stride={
        name: len(mono["tensors"][name]["values"]) for name in mono["tensors"]})
    P = len(preset["tensors"]["parameters"]["values"])
    if np.any(matrix):
        full = np.zeros((P, 8))
        for v in range(voices):
            full[v * stride_parameters:(v + 1) * stride_parameters] = matrix
        preset["wave_features"] = {"schema": wf.SCHEMA, "descriptors": list(wf.DESCRIPTORS),
                                   "matrix": {"axes": ["destination", "source"], "shape": [P, 8],
                                              "values": [round(float(x), 7) for x in full.ravel()]}}
        budget = preset.setdefault("budget", {})
        if "stored_tensor_elements" in budget:
            budget["stored_tensor_elements"] += P * 8
    knobs = _x_controls(block, voices, P)
    if knobs:
        preset["control_layers"] = knobs
        if "stored_tensor_elements" in preset.setdefault("budget", {}):
            preset["budget"]["stored_tensor_elements"] += sum(
                len(layer["values"]) + len(layer["matrix"]["values"]) for layer in knobs)
    metadata = []
    names = {c["index"]: c for c in block["coordinates"] if c["tensor"] == "parameters"}
    for v in range(voices):
        for index, c in names.items():
            unit = "Hz" if "Hz" in c["name"] else ("s" if any(t in c["name"] for t in LOG_UNITS[:5]) else "")
            p = v * stride_parameters + index
            metadata.append({"index": p, "name": f"Voice {v + 1} {c['name']}", "unit": unit, "min": c["min"],
                             "max": c["max"], "default": preset["tensors"]["parameters"]["values"][p],
                             "driven": False, "link": c["name"]})
    preset["parameter_metadata"] = metadata
    return preset


def _x_controls(block, voices, P):
    """Bank D knobs that only turn modulator depths, as X control layers the plugin plays.

    First layer: the knobs, 0 (the loaded sound) to 1. Second layer: the depths, whose range
    keeps their sum valid when several knobs turn up the same oscillator. [] without such knobs.
    """
    records, used = [], set()
    for record in block["banks"]["D"]:
        first = record["directions"][0]
        moved = [i for i, delta in enumerate(first) if delta]
        coordinates = [block["coordinates"][i] for i in moved]
        if all(c["name"].endswith(" depth") and c["tensor"] == "parameters" for c in coordinates) \
                and all(d == first for d in record["directions"]):
            records.append((record["name"], first))
            used.update(moved)
    if not records:
        return []
    depths = sorted(used)
    turn = np.array([[direction[i] for _, direction in records] for i in depths])
    spread = np.zeros((P, len(depths)))
    for k, i in enumerate(depths):
        spread[block["coordinates"][i]["index"] + P // voices * np.arange(voices), k] = 1.0

    def layer(matrix):
        return {"values": [0.0] * matrix.shape[1], "ranges": [[0.0, 1.0]] * matrix.shape[1],
                "matrix": {"axes": ["destination", "source"], "shape": list(matrix.shape),
                           "values": [round(float(x), 7) for x in matrix.ravel()]}}
    return [dict(layer(turn), labels=[name.replace("_", " ").capitalize() for name, _ in records]), layer(spread)]


def audition(doc, family, block, folder, note=60, sample_rate=48000, modulators=()):
    """One WAV per knob: note `note` at four knob positions, bipolar -1, 0, .5, 1, one-sided 0, 1/3, 2/3, 1."""
    from scipy.io import wavfile
    from .native import NativeRuntime
    prepare = _lib()
    space = Space(doc, family, modulators)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spans = np.array([space.span(c) for c in space.coords])
    written = []
    for bank, records in block["banks"].items():
        held, seconds = (LONG_NOTE_OFF, LONG_SECONDS) if bank == "D" else (1.0, 1.6)
        midi = np.zeros((int(seconds * sample_rate), 3), np.float32)
        midi[:, 0], midi[:, 1] = 440.0 * 2 ** ((note - 69) / 12), 0.8
        midi[:int(held * sample_rate), 2] = 1.0
        for number, record in enumerate(records, 1):
            z = np.array(record["directions"][int(np.argmin([abs(a - note) for a in record["anchors"]]))]) / spans
            parts = []
            for c in ((0, 1 / 3, 2 / 3, 1) if record["range"][0] == 0 else (-1, 0, 0.5, 1)):
                changed = space.document(z=c * z)
                with NativeRuntime(changed, float(sample_rate), prepare.LIB) as runtime:
                    parts.append(prepare.audible(changed, runtime.render(midi=midi)))
            audio = np.concatenate(parts)
            audio = audio / max(float(np.abs(audio).max()), 1e-9) * 0.7      # one gain for all positions
            path = folder / f"{family}-{bank}{number}-{record['name'].split(' ')[0]}.wav"
            wavfile.write(path, sample_rate, (audio * 32767).astype(np.int16))
            written.append(path)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--out", type=Path, default=CALIBRATION)
    rep = sub.add_parser("report")
    rep.add_argument("family")
    rep.add_argument("--seed", type=int, default=1)
    rep.add_argument("--workers", type=int, default=4)
    rep.add_argument("--out", type=Path)
    rep.add_argument("--audition", type=Path, help="also write one WAV per chosen knob into this folder")
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        calibration, spreads = calibrate()
        data = dict(calibration.to_json(), **{f"{bank.key}_spread": {
            name: round(float(v), 6) for name, v in zip(bank.kinds, spreads[bank.key])}
            for bank in (TIMBRE, COMPLEXITY)})
        args.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
        return 0
    prepare = _lib()
    doc, *_ = prepare.make_document(args.family, np.random.default_rng(args.seed).random(64))
    doc, modulators = with_modulators(doc, args.family)
    block, matrix, report = measure_controls(doc, args.family, args.workers, modulators=modulators)
    text = json.dumps({"report": report, "controls": block, "fallback_columns": [
        wf.DESCRIPTORS[k] for k in range(8) if np.any(matrix[:, k])]}, indent=1, default=float)
    if args.audition:
        audition(doc, args.family, block, args.audition, modulators=modulators)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    for row in report["bank_a"]:
        print("A {name:40s} e={effect:6.1f} Nrel={n_rel:.2f} Nabs={n_abs:5.1f} curv={curvature:.2f} "
              "pitch={pitch_cents_p90} loud={loudness_db_p90:.2f} {rejected}".format(
                  **{k: row.get(k) for k in ("name", "effect", "n_rel", "n_abs", "curvature", "pitch_cents_p90",
                                              "loudness_db_p90", "rejected")})
              if "effect" in row else f"A {row['name']} not rendered")
    print("complexity", report["complexity"])
    for letter, row in [("C", r) for r in report["bank_c"]] + [("D", r) for r in report["bank_d"]]:
        print(f"{letter} {row['name']:14s} {row['source'][:40]:40s} e={row.get('effect', 0):6.1f} "
              f"Nrel={row.get('n_rel', 0):.2f} rise={np.round(row['curve'][-1], 2).tolist()} "
              f"reach={row['reach']} {row.get('rejected')}")
    for row in report["bank_b"] + report["fallback"]:
        print(f"B {row['source']:16s} {row['name']:10s} e={row.get('effect', 0):6.1f} "
              f"Nrel={row.get('n_rel', 0):.2f} own={row.get('own_move')} {row.get('rejected')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
