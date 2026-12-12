"""Export-time controls for a construction (amo.controls/1, CONTROL-DESIGN.md §9 step 1).

Every editable coordinate of a guessed construction (parameters, routing and modulation
weights, inside the family's declared bounds) is measured on the native renderer at five
pitch anchors. From those measurements this module builds two banks of eight knobs:

Bank B "controllable" (measured): for each wave feature descriptor d_k, the move of least
    perceptual change that raises d_k by one unit while pitch and loudness stay put:
    w = G^-1 A^T (A G^-1 A^T)^-1 e_1 with A = [grad d_k; C]. Kept only if render
    verification shows d_k moving the right way on most notes, d_k moving most (in
    calibrated percentiles) and pitch/loudness unchanged.
Bank A "novel": candidate directions (step 1: every editable coordinate, with the same
    pitch/loudness projection; affordances and learned type directions come in steps 2-3),
    ranked by how much of the change an effects chain on the original cannot imitate:

        N_rel = D(x1, best FX(x0)) / D(x1, x0),    N_abs = D(x1, best FX(x0)) / JND

    The FX chain has one setting for every note and velocity, as a sampler with effects has:
    8-band EQ, a gain envelope over time (gain, compression, transient shaping), saturation,
    reverb and time stretch. EQ and gain envelope are fitted in closed form in the log band
    energy domain; saturation, reverb and stretch on a grid. Bank A needs N_rel >= 0.5,
    N_abs >= 3 and the invariants; it is filled greedily by N_abs with pairwise metric
    cosine < 0.7. Path curvature is measured and reported but not yet enforced.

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
import json
import math
from pathlib import Path
import sys

import numpy as np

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
EQ_KNOTS = 8
CALIBRATION = Path(__file__).resolve().parent / "controls_calibration.json"
LOG_UNITS = ("attack", "decay", "release", "T60", "seconds", "Hz", "delay")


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

    def __init__(self, doc, family):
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

def performance(note, velocity):
    frames = int(round(SECONDS * SR))
    midi = np.zeros((frames, 3), np.float32)
    midi[:, 0] = 440.0 * 2 ** ((note - 69) / 12)
    midi[:, 1] = velocity
    midi[:int(round(NOTE_OFF * SR)), 2] = 1.0
    return midi


def render(doc, note, velocity):
    from .native import NativeRuntime
    prepare = _lib()
    with NativeRuntime(doc, SR, prepare.LIB) as runtime:
        audio = prepare.audible(doc, runtime.render(midi=performance(note, velocity)))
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


def loudness_db(audio):
    x = audio[:int((NOTE_OFF + 0.2) * SR)]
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


def measure(audio, note, floor=None, phi=False):
    values, valid = wf.measure(audio.T, SR, [wf.Segment(0.0, NOTE_OFF)])
    out = {"d": values, "d_valid": valid, "pitch": pitch_cents(audio, note), "loudness": loudness_db(audio)}
    if floor is not None:
        out["L"] = log_bands(audio)
    if phi:
        out["phi"] = perceptual.features(audio, SR)
        out["path"] = path_features(audio)
    return out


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


def _init(doc, family):
    _WORKER["space"] = Space(doc, family)


def _task(job):
    """job: (kind, payload, note, velocity, floor, phi) -> measurement or None if it does not render."""
    kind, payload, note, velocity, floor, phi = job
    space = _WORKER["space"]
    doc = space.document(z=payload) if kind == "z" else space.document(parameters=payload)
    try:
        audio = render(doc, note, velocity)
    except ValueError:
        return None
    result = measure(audio, note, floor, phi)
    if kind == "z" and payload is not None and not np.any(payload):
        result["audio"] = audio
    return result


class Pool:
    def __init__(self, space, workers):
        self.space = space
        self.executor = (ProcessPoolExecutor(workers, initializer=_init, initargs=(space.doc, space.family))
                         if workers > 1 else None)
        if self.executor is None:
            _init(space.doc, space.family)

    def map(self, jobs):
        if self.executor is None:
            return [_task(j) for j in jobs]
        return list(self.executor.map(_task, jobs, chunksize=4))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()


# ----------------------------------------------------------------------------- calibration

def calibrate(draws=6, notes=(48, 72), seed=20261206):
    """Descriptor percentiles over random constructions of every instrument family."""
    prepare = _lib()
    rng = np.random.default_rng(seed)
    samples, valid = [], []
    for name in prepare.NAMES:
        if name.startswith("fx_"):
            continue
        for _ in range(draws):
            doc, *_ = prepare.make_document(name, rng.random(64))
            for note in notes:
                try:
                    audio = render(doc, note, JACOBIAN_VELOCITY)
                except ValueError:
                    continue
                v, ok = wf.measure(audio.T, SR, [wf.Segment(0.0, NOTE_OFF)])
                samples.append(v)
                valid.append(ok)
    return wf.Calibration.fit(np.array(samples), np.array(valid))


def load_calibration(path=CALIBRATION):
    path = Path(path)
    if not path.exists():
        return None
    return wf.Calibration.from_json(json.loads(path.read_text(encoding="utf-8")))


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
        base_jobs = [("z", zero, n, v, None, True) for n in ANCHORS for v in VELOCITIES]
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
                result["L"] = log_bands(result["audio"])
                self.base[key] = result
        # central differences at each anchor (one-sided at bounds; fixed coordinates stay 0)
        bounds = space.z_bounds()
        jobs, layout = [], []
        for n in self.anchors:
            jobs.append(("z", zero, n, JACOBIAN_VELOCITY, None, True))
            layout.append((n, None, 0))
            for i in np.flatnonzero(self.free):
                for sign in (1, -1):
                    z = zero.copy()
                    z[i] = float(np.clip(sign * STEP, bounds[i, 0], bounds[i, 1]))
                    jobs.append(("z", z, n, JACOBIAN_VELOCITY, None, True))
                    layout.append((n, i, z[i]))
        results = pool.map(jobs)
        self.J, self.Jd, self.Jd_valid, self.C, self.G = {}, {}, {}, {}, {}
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
            d_valid = ref["d_valid"].copy()
            p_valid = ref["pitch"] is not None
            for i in np.flatnonzero(self.free):
                (z1, a), (z2, b) = plus[n][i]
                span = z1 - z2
                J[:, i] = (a["phi"] - b["phi"]) / span
                Jd[:, i] = (a["d"] - b["d"]) / span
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

def _eq_basis():
    knots = np.linspace(0, perceptual.BANDS - 1, EQ_KNOTS)
    bands = np.arange(perceptual.BANDS)
    return np.stack([np.clip(1 - np.abs(bands - k) / (knots[1] - knots[0]), 0, 1) for k in knots], 1)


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


class EffectsChain:
    """Every grid setting of the effects chain applied to the base renders.

    All arrays are [note x velocity, frame, band] raw log band power. A gain g_b (8-band EQ)
    plus h_t (gain envelope over time) is added to an effects-processed base, then each
    note's audibility floor is applied, so a gain cannot conjure sound out of silence.
    Distances are rms differences of floored log power weighted by audibility (0 at the
    floor, 1 at the loudest band frame), so a uniform 1 dB change is D = 1 dB = JND.
    """

    def __init__(self, measurement):
        self.keys = sorted(measurement.base)
        self.raw0 = np.stack([measurement.base[k]["L"] for k in self.keys])
        self.floor = np.log(np.array([measurement.floor[k] for k in self.keys]))[:, None, None]
        self.top = self.floor + math.log(1e6)
        self.grid = []
        for drive in SATURATION:
            for t60, wet in REVERB:
                processed = []
                for k in self.keys:
                    x = measurement.base[k]["audio"].mean(1)
                    processed.append(log_bands(_reverb(_saturate(x, drive), t60, wet)))
                processed = np.stack(processed)
                for r in STRETCH:
                    self.grid.append(({"saturation": drive, "reverb_t60": t60, "reverb_wet": wet, "stretch": r},
                                      np.stack([_stretch(L, r) for L in processed])))
        self.B = _eq_basis()

    def floored(self, raw):
        return np.logaddexp(raw, self.floor)

    def audibility(self, *raws):
        level = np.maximum.reduce([self.floored(r) for r in raws])
        return np.clip((level - self.floor) / (self.top - self.floor), 0.0, 1.0)

    def distance(self, raw_a, raw_b):
        w = self.audibility(raw_a, raw_b)
        diff = self.floored(raw_a) - self.floored(raw_b)
        return float(np.sqrt((w * diff ** 2).sum() / max(w.sum(), 1e-12)))

    def _gains(self, Y, X):
        """Weighted least squares EQ g (8 knots) and envelope h, both shared by every note."""
        R = Y - X
        w = self.audibility(Y) * self.audibility(X)
        g = np.zeros(R.shape[2])
        h = np.zeros(R.shape[1])
        BtB = None
        for _ in range(4):
            h = (w * (R - g)).sum(axis=(0, 2)) / np.maximum(w.sum(axis=(0, 2)), 1e-12)
            wb = w.sum(axis=(0, 1))
            rb = (w * (R - h[None, :, None])).sum(axis=(0, 1))
            BtB = self.B.T @ (wb[:, None] * self.B) + 1e-6 * np.eye(self.B.shape[1])
            g = self.B @ np.linalg.solve(BtB, self.B.T @ rb)
        return g[None, None, :] + h[None, :, None]

    def fit(self, Y):
        """(D(Y, best chain), D(Y, base), chain setting) over all notes and velocities at once."""
        base = self.distance(Y, self.raw0)
        best, setting = base, None
        for params, X in self.grid:
            d = self.distance(Y, X + self._gains(Y, X))
            if d < best:
                best, setting = d, params
        return best, base, setting


# ----------------------------------------------------------------------------- candidates

def evaluate(measurement, chain, calibration, candidates):
    """Render every candidate at c = -1, -.5, .5, 1 on every note and velocity and score it."""
    space, pool = measurement.space, measurement.pool
    jobs, layout = [], []
    for ci, cand in enumerate(candidates):
        for n in measurement.anchors:
            zdir = cand["z"][n] * cand["scale"][n]
            for v in VELOCITIES:
                for c in (-1.0, -0.5, 0.5, 1.0):
                    if cand.get("linear") is not None:
                        p = np.asarray(space.doc["tensors"]["parameters"]["values"], np.float64) + c * cand["linear"]
                        jobs.append(("p", p, n, v, measurement.floor[(n, v)], True))
                    else:
                        jobs.append(("z", c * zdir, n, v, measurement.floor[(n, v)], True))
                    layout.append((ci, n, v, c))
    results = pool.map(jobs)
    table = {}
    for (ci, n, v, c), r in zip(layout, results):
        table[(ci, n, v, c)] = r
    for ci, cand in enumerate(candidates):
        rendered = all(table[(ci, n, v, c)] is not None for n in measurement.anchors for v in VELOCITIES
                       for c in (-1.0, -0.5, 0.5, 1.0))
        cand["renders"] = rendered
        if not rendered:
            continue
        keys = chain.keys
        sides = {}
        for c in (-1.0, 1.0):
            Y = np.stack([table[(ci, n, v, c)]["L"] for n, v in keys])
            Yh = np.stack([table[(ci, n, v, c / 2)]["L"] for n, v in keys])
            fit, base, setting = chain.fit(Y)
            curvature = _curvature([table[(ci, n, v, c)]["path"] for n, v in keys],
                                   [table[(ci, n, v, c / 2)]["path"] for n, v in keys],
                                   [measurement.base[k]["path"] for k in keys])
            sides[c] = {"effect": base / JND, "n_rel": fit / max(base, 1e-12), "n_abs": fit / JND,
                        "curvature": curvature, "chain": setting}
        cand["effect"] = float(np.mean([s["effect"] for s in sides.values()]))
        cand["n_rel"] = float(np.mean([s["n_rel"] for s in sides.values()]))
        cand["n_abs"] = float(np.mean([s["n_abs"] for s in sides.values()]))
        cand["curvature"] = float(max(s["curvature"] for s in sides.values()))
        cand["chain"] = {str(int(c)): s["chain"] for c, s in sides.items()}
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


def _cosine(measurement, a, b):
    values = []
    for n in measurement.anchors:
        G = measurement.G[n]
        x, y = a["z"][n], b["z"][n]
        nx, ny = math.sqrt(max(x @ G @ x, 1e-30)), math.sqrt(max(y @ G @ y, 1e-30))
        values.append(abs(x @ G @ y) / (nx * ny))
    return float(np.mean(values))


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
    """Step 1 candidates: every free coordinate moved alone, then projected onto the invariants.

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


def select_a(measurement, candidates, limit=8):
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
    chosen = []
    for cand in sorted(eligible, key=lambda c: -c["n_abs"]):
        if len(chosen) == limit:
            break
        if all(_cosine(measurement, cand, other) < COSINE_MAX for other in chosen):
            chosen.append(cand)
        else:
            cand["rejected"] = ["too close to a better control"]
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
           "trust_radius": TRUST, "invariants": ["pitch", "loudness"]}
    for key in ("effect", "n_rel", "n_abs", "curvature", "pitch_cents_p90", "loudness_db_p90"):
        if cand.get(key) is not None:
            out[key if key not in ("n_rel", "n_abs") else {"n_rel": "novelty", "n_abs": "novelty_jnd"}[key]] = \
                round(float(cand[key]), 4)
    if "descriptor_moves" in cand:
        out["descriptor_moves"] = {k: {kk: round(vv, 4) for kk, vv in v.items()}
                                   for k, v in cand["descriptor_moves"].items()}
    return out


def _summary(cand):
    keys = ("name", "source", "effect", "n_rel", "n_abs", "curvature", "pitch_cents_p90", "loudness_db_p90",
            "rejected", "chain")
    out = {k: cand[k] for k in keys if k in cand}
    if "descriptor_moves" in cand and cand["name"] in cand["descriptor_moves"]:
        out["own_move"] = cand["descriptor_moves"][cand["name"]]
    return out


def measure_controls(doc, family, workers=4, calibration="default"):
    """Measure both banks for monophonic construction `doc` of corpus family `family`.

    Returns (controls block, fallback matrix [P_mono, 8], report).
    """
    if calibration == "default":
        calibration = load_calibration()
    space = Space(doc, family)
    if not space.K:
        raise ValueError(f"{family} has no editable coordinates")
    pool = Pool(space, workers)
    try:
        measurement = Measurement(space, pool)
        chain = EffectsChain(measurement)
        b = evaluate(measurement, chain, calibration, bank_b(measurement, calibration))
        a = evaluate(measurement, chain, calibration, bank_a_candidates(measurement))
        matrix, linear = fallback(measurement, calibration)
        linear = evaluate(measurement, chain, calibration, linear)
    finally:
        pool.close()
    chosen_b = select_b(b)
    chosen_a = select_a(measurement, a)
    for cand in select_b(linear):
        matrix[:, cand["descriptor"]] = cand["linear"]
    block = {"schema": SCHEMA, "family": family,
             "coordinates": [{k: c[k] for k in ("tensor", "index", "min", "max", "log", "name")}
                             for c in space.coords],
             "anchors": list(measurement.anchors), "velocities": list(VELOCITIES),
             "jnd": JND, "banks": {"A": [_record(space, measurement, c) for c in chosen_a],
                                   "B": [_record(space, measurement, c) for c in chosen_b]}}
    report = {"family": family, "anchors": list(measurement.anchors),
              "free_coordinates": int(measurement.free.sum()), "coordinates": space.K,
              "bank_a": [_summary(c) for c in sorted(a, key=lambda c: -c.get("n_abs", 0))],
              "bank_b": [_summary(c) for c in b],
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
    args = parser.parse_args(argv)
    if args.command == "calibrate":
        calibration = calibrate()
        args.out.write_text(json.dumps(calibration.to_json(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
        return 0
    prepare = _lib()
    doc, *_ = prepare.make_document(args.family, np.random.default_rng(args.seed).random(64))
    block, matrix, report = measure_controls(doc, args.family, args.workers)
    text = json.dumps({"report": report, "controls": block, "fallback_columns": [
        wf.DESCRIPTORS[k] for k in range(8) if np.any(matrix[:, k])]}, indent=1, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    for row in report["bank_a"]:
        print("A {name:40s} e={effect:6.1f} Nrel={n_rel:.2f} Nabs={n_abs:5.1f} curv={curvature:.2f} "
              "pitch={pitch_cents_p90} loud={loudness_db_p90:.2f} {rejected}".format(
                  **{k: row.get(k) for k in ("name", "effect", "n_rel", "n_abs", "curvature", "pitch_cents_p90",
                                              "loudness_db_p90", "rejected")})
              if "effect" in row else f"A {row['name']} not rendered")
    for row in report["bank_b"] + report["fallback"]:
        print(f"B {row['source']:16s} {row['name']:10s} e={row.get('effect', 0):6.1f} "
              f"Nrel={row.get('n_rel', 0):.2f} own={row.get('own_move')} {row.get('rejected')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
