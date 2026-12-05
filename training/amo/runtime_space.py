"""A tensor program seen as the teacher's coordinate space (RUNTIME-DESIGN.md §2-3).

Free coordinates are the program's non-driven, unlocked parameters with min < max in
`parameter_metadata`; parameters sharing a `link` (per-voice copies) move together as one
coordinate. Seconds, hertz and ratio units use log coordinates. Rendering goes through the
native `alfa_tensor_c` with the control layers folded in at their current values, exactly
as the plugin's `mapControls` computes the parameter tensor.
"""
import copy
import math

import numpy as np

from . import perceptual
from . import wave_features as wf
from .native import NativeRuntime

LOG_UNITS = ("s", "Hz", "ratio", "ms")
SAMPLE_RATE = 48000.0
VOICE_STRIDE = 10


def control_contribution(document):
    """mapControls(): parameters after X layers minus the base parameter tensor."""
    base = np.asarray(document["tensors"]["parameters"]["values"], dtype=np.float64)
    layers = document.get("control_layers") or []
    if not layers:
        return np.zeros_like(base)
    values = [np.asarray(layer["values"], dtype=np.float64).copy() for layer in layers]
    mapped = base.copy()
    for i, layer in enumerate(layers):
        matrix = np.asarray(layer["matrix"]["values"], dtype=np.float64).reshape(layer["matrix"]["shape"])
        destination = values[i + 1] if i + 1 < len(layers) else mapped
        destination += matrix @ values[i]
        if i + 1 < len(layers):
            ranges = np.asarray(layers[i + 1]["ranges"], dtype=np.float64)
            np.clip(destination, ranges[:, 0], ranges[:, 1], out=destination)
    locks = document.get("parameter_locks") or []
    for i, locked in enumerate(locks):
        if locked:
            mapped[i] = base[i]
    return mapped - base


def excitation(seconds=2.4, sample_rate=SAMPLE_RATE, seed=11):
    """Fixed FX input: a noise burst, a plucked tone and a held two-note chord, stereo."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    x = np.zeros((t.size, 2))
    burst = (t < 0.15) * np.exp(-t / 0.03) * rng.standard_normal(t.size)
    pluck = (t >= 0.5) * np.exp(-(t - 0.5) / 0.25) * np.sin(2 * np.pi * 196 * t)
    held = ((t >= 1.1) & (t < 1.7)) * (np.sin(2 * np.pi * 330 * t) + 0.6 * np.sin(2 * np.pi * 415 * t))
    x[:, 0] = 0.4 * burst + 0.3 * pluck + 0.2 * held
    x[:, 1] = 0.4 * np.roll(burst, 24) + 0.3 * pluck + 0.2 * held
    return x.astype(np.float32)


class ProgramSpace:
    def __init__(self, document, *, dll_path=None, sample_rate=SAMPLE_RATE, gate_seconds=1.0,
                 tail_seconds=1.2, calibration=None):
        self.document = copy.deepcopy(document)
        self.dll_path = dll_path
        self.sample_rate = sample_rate
        self.mode = document.get("performance", {}).get("mode", "instrument")
        self.voices = int(document.get("performance", {}).get("voice_capacity", 0))
        self.gate_seconds, self.tail_seconds = gate_seconds, tail_seconds
        self.calibration = calibration
        self.base = np.asarray(document["tensors"]["parameters"]["values"], dtype=np.float64)
        self.contribution = control_contribution(document)
        self.effective0 = self.base + self.contribution
        locks = document.get("parameter_locks") or [False] * self.base.size
        groups, order = {}, []
        for meta in document.get("parameter_metadata", []):
            index = meta["index"]
            if meta.get("driven") or not meta["max"] > meta["min"] or (index < len(locks) and locks[index]):
                continue
            key = meta.get("link") or meta["name"]
            if key not in groups:
                groups[key] = {"indices": [], "min": meta["min"], "max": meta["max"], "unit": meta.get("unit", "")}
                order.append(key)
            groups[key]["indices"].append(index)
        self.names = order
        self.groups = [groups[k] for k in order]
        self.K = len(self.groups)
        self.log = np.array([g["unit"] in LOG_UNITS and g["min"] > 0 for g in self.groups], dtype=bool)
        low = np.array([g["min"] for g in self.groups], dtype=np.float64)
        high = np.array([g["max"] for g in self.groups], dtype=np.float64)
        self._low = np.where(self.log, np.log(np.maximum(low, 1e-12)), low)
        self._high = np.where(self.log, np.log(np.maximum(high, 1e-12)), high)
        reference = np.array([self.effective0[g["indices"][0]] for g in self.groups])
        self.u0 = np.clip(np.where(self.log, np.log(np.maximum(reference, 1e-12)), reference), self._low, self._high)
        # per-member offsets so groups whose members differ keep their differences
        self._offsets = [np.array([self.effective0[i] for i in g["indices"]]) - (reference[n])
                         for n, g in enumerate(self.groups)]
        self.step = np.where(self.log, 0.15, 0.05 * (high - low))
        self._cache = {}

    # ------------------------------------------------------------------ coordinates
    def u_bounds(self):
        return self._low, self._high

    def effective(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64), self._low, self._high)
        p = self.effective0.copy()
        values = np.where(self.log, np.exp(u), u)
        for n, g in enumerate(self.groups):
            lo, hi = g["min"], g["max"]
            p[g["indices"]] = np.clip(values[n] + self._offsets[n], lo, hi)
        return p

    def base_parameters(self, u):
        """What the runtime model must output: effective parameters minus the X contribution."""
        return self.effective(u) - self.contribution

    # ------------------------------------------------------------------ rendering
    def _inputs(self, pitch):
        if self.mode == "fx":
            audio = excitation(self.gate_seconds + self.tail_seconds + 0.2, self.sample_rate)
            return {"audio": audio}, None
        frames = int((self.gate_seconds + self.tail_seconds) * self.sample_rate)
        midi = np.zeros((frames, max(self.voices, 1) * VOICE_STRIDE), np.float32)
        gate = int(self.gate_seconds * self.sample_rate)
        midi[:, 0] = 440.0 * 2 ** ((pitch - 69) / 12)
        midi[:, 1] = 0.8
        midi[:gate, 2] = 1.0
        midi[:, 3] = np.arange(frames) / self.sample_rate
        midi[:, 8] = 1.0
        midi[:, 9] = pitch
        inputs = {"midi": midi}
        if self.mode == "hybrid":
            inputs["audio"] = np.zeros((frames, 2), np.float32)
        return inputs, [wf.Segment(0.0, self.gate_seconds)]

    def render(self, u, pitch):
        document = copy.deepcopy(self.document)
        document["tensors"]["parameters"]["values"] = self.effective(u).tolist()
        for key in ("control_layers", "wave_features", "runtimeModel"):
            document.pop(key, None)
        inputs, segments = self._inputs(pitch)
        with NativeRuntime(document, self.sample_rate, self.dll_path) as runtime:
            raw = runtime.render(**inputs)
        out = np.zeros((raw.shape[0], 2))
        for index, channel, gain in document["outputMix"]:
            out[:, int(channel)] += raw[:, int(index)] * gain
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite native render")
        return out, segments

    def measure(self, u, pitch):
        key = (tuple(np.round(np.asarray(u, float), 10)), float(pitch))
        if key in self._cache:
            return self._cache[key]
        audio, segments = self.render(u, pitch)
        if segments is None:
            dry = excitation(self.gate_seconds + self.tail_seconds + 0.2, self.sample_rate)
            segments = wf.detect_segments(dry.T, self.sample_rate)
        result = wf.measure(audio.T, self.sample_rate, segments)
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = result
        return result

    def features(self, u, pitch):
        audio, _ = self.render(u, pitch)
        return perceptual.features(audio, self.sample_rate)

    def jacobian(self, u, pitch, *, rank=8, lam_fraction=1e-3):
        """(Jd [8,K], U [K,r], S [r], lam [K], free [K]) by central differences in u."""
        u = np.asarray(u, dtype=np.float64)
        J, Jd, free = None, np.zeros((8, self.K)), np.zeros(self.K, dtype=bool)
        valid = np.ones(8, dtype=bool)
        for k in range(self.K):
            # A descriptor quantised in time (attack on ~2.7 ms hops) may not see a small step:
            # retry once with a four times larger step before calling the column silent.
            for widen in (1.0, 4.0):
                plus, minus = u.copy(), u.copy()
                plus[k] = min(self._high[k], u[k] + widen * self.step[k])
                minus[k] = max(self._low[k], u[k] - widen * self.step[k])
                span = plus[k] - minus[k]
                if span <= 0:
                    break
                ap, sp = self.render(plus, pitch)
                am, sm = self.render(minus, pitch)
                segments = sp if sp is not None else wf.detect_segments(
                    excitation(self.gate_seconds + self.tail_seconds + 0.2, self.sample_rate).T, self.sample_rate)
                (vp, okp), (vm, okm) = wf.measure(ap.T, self.sample_rate, segments), wf.measure(am.T, self.sample_rate, segments)
                column = (vp - vm) / span
                if np.any(np.abs(column[okp & okm]) > 1e-9):
                    break
            if span <= 0:
                continue
            fp, fm = perceptual.features(ap, self.sample_rate), perceptual.features(am, self.sample_rate)
            if J is None:
                J = np.zeros((fp.size, self.K))
            J[:, k] = (fp - fm) / span
            Jd[:, k] = column
            valid &= okp & okm
            free[k] = True
        Jd[~valid] = 0.0
        if J is None:
            return Jd, np.zeros((self.K, 0)), np.zeros(0), np.ones(self.K), free
        _, singular, vt = np.linalg.svd(J, full_matrices=False)
        keep = min(rank, singular.size)
        U, S = vt[:keep].T.copy(), singular[:keep].copy()
        lam = np.full(self.K, max(lam_fraction * float((singular ** 2).sum()) / self.K, 1e-9))
        return Jd, U, S, lam, free


def random_u(space, rng):
    low, high = space.u_bounds()
    return rng.uniform(low, high)
