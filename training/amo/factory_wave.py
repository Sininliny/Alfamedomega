"""Linear wave feature fallback (amo.wave-features/1) for the authored factory sounds.

The factory sounds carry no compiler model, so the eight wave feature knobs need the
linear `wave_features` matrix of each program (wave_features.fallback_matrix). This
module measures it on the native renderer, the same way training would:

1. Free coordinates. Non-driven parameters with a real range, grouped by their `link`
   (attack/decay/sustain/release of all eight voices move together). Driven parameters
   are excluded: their editable value is an offset added to a per-note projection
   (partial amplitude offsets would sound with no note held). Each group has an
   unconstrained coordinate u (log for positive s/Hz ranges, linear otherwise),
   normalised to z = (u - u_ref) / (u_max - u_min) so every group spans one unit.
2. A fixed performance (instrument and hybrid: notes on several voices; FX: a stereo
   test signal of separated events) is rendered at z = 0 and at +-step per group. This
   gives phi's Gauss-Newton factor U, S and the descriptor Jacobian Jd [8, groups]
   (perceptual.parameter_metric).
3. teacher_directions: the least-perceptual-change move per descriptor unit, with the
   identity weight lambda = RIDGE * S_max^2 in z (so a group's whole span costs as much
   as RIDGE of the most audible direction). hold_others = 0 (main direction only).
4. Units per knob: knob 1 asks for DEFAULT_GAIN percentile. The descriptor distance is
   the secant of a calibration (empirical CDF over random renders of every factory
   sound inside its authored bounds) between percentile p0 - gain and p0 + gain.
5. The move is converted to parameters (dp/dz), each knob column is scaled down if
   +-1 alone would leave an authored bound, and every knob is verified by rendering
   the sound with the matrix applied exactly as the plugin does (base + M c, clamped
   to the authored bounds). A knob is kept only if its descriptor moves the right way at
   +1 and -1 and no other descriptor moves further (main direction, the training
   dominance criterion). Otherwise the column is shrunk (SCALES), then recomputed with
   hold_others > 0 (HOLD_OTHERS), which damps the other descriptors; a knob that never
   passes gets a zero column.

The factory control layers all start at X = 0, so the default X contribution is zero
and the measured parameters equal the base tensor (TensorC ignores control_layers).

Usage: python -m training.amo.factory_wave [--write] [--report training/amo/factory_wave_report.json]
       [--reuse-calibration] [--workers 4]
Needs the native alfa_tensor_c library (AMO_TENSOR_LIBRARY or a build directory).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import wave_features as wf
from .native import NativeRuntime
from .perceptual import Coordinates, parameter_metric

ROOT = Path(__file__).resolve().parents[2]
FACTORY = ROOT / "programs" / "factory"
SR = 48000.0
STEP = 0.04            # finite difference step in z (4 % of a group's span)
RIDGE = 0.05
BACKGROUND = 24        # random renders per sound for the calibration
DOMINANCE_SLACK = 0.03
HOLD_OTHERS = (0.0, 1.0, 10.0)   # main direction first; damp the others only if that fails
SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1)
MIN_MOVE = 0.02        # percentile a verified knob must move each way (unless saturated)
SEED = 20261205
CALIBRATION = Path(__file__).resolve().parent / "factory_wave_calibration.json"
# notes: (onset s, length s, MIDI key, velocity, voice)
NOTES = ((0.05, 0.9, 48, 0.8, 0), (1.75, 0.35, 55, 0.55, 1), (2.85, 1.2, 60, 0.95, 2),
         (2.85, 1.2, 64, 0.7, 3), (4.9, 0.6, 67, 0.65, 4))
SECONDS = 6.3


def _frames():
    return int(round(SECONDS * SR))


def performance_midi(voices):
    midi = np.zeros((_frames(), voices * 10), np.float32)
    for onset, length, key, velocity, voice in NOTES:
        a, b = int(round(onset * SR)), int(round((onset + length) * SR))
        row = voice * 10
        midi[a:, row] = 440.0 * 2 ** ((key - 69) / 12)
        midi[a:, row + 1] = velocity
        midi[a:b, row + 2] = 1.0
        midi[a:b, row + 7] = (np.arange(b - a) == 0)
        midi[a:, row + 9] = key
    return midi


def fx_input():
    """Four separated stereo events: two plucked tones, a noise burst, a held chord."""
    rng = np.random.default_rng(SEED)
    n = _frames()
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    events = ((0.05, 0.6, "pluck", 110.0, 0.3), (1.55, 0.4, "noise", 0.0, -0.4),
              (2.75, 1.1, "chord", 196.0, 0.1), (4.7, 0.5, "pluck", 330.0, -0.2))
    for onset, length, kind, f0, pan in events:
        a, b = int(onset * SR), int((onset + length) * SR)
        tt = t[a:b] - onset
        fade = np.minimum(1, (length - tt) / 0.01)
        if kind == "pluck":
            x = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 12)) * np.exp(-tt / 0.18)
            x *= np.minimum(1, tt / 0.002)
        elif kind == "noise":
            x = rng.standard_normal(b - a) * np.exp(-tt / 0.25) * 0.5
        else:
            x = sum(np.sin(2 * np.pi * f0 * r * tt + r) for r in (1, 1.25, 1.5)) / 3
            x *= np.minimum(1, tt / 0.04)
        x *= fade * 0.25
        out[a:b, 0] += x * (1 - pan) / 2 + 0.02 * rng.standard_normal(b - a) * np.abs(x).max()
        out[a:b, 1] += x * (1 + pan) / 2
    return out.astype(np.float32)


def hybrid_input():
    t = np.arange(_frames()) / SR
    x = 0.05 * np.sin(2 * np.pi * 110 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.7 * t))
    return np.stack([x, 0.8 * x], 1).astype(np.float32)


class Sound:
    """One factory program, its parameter groups and its fixed performance."""

    def __init__(self, document):
        self.doc = document
        self.id = document["preset"]["id"]
        self.mode = document["performance"]["mode"]
        self.p0 = np.asarray(document["tensors"]["parameters"]["values"], np.float64)
        groups = {}
        for m in document["parameter_metadata"]:
            if m["driven"] or not m["max"] > m["min"]:
                continue
            key = m.get("link") or f"#{m['index']}"
            groups.setdefault(key, []).append(m)
        self.groups = []
        for key, members in groups.items():
            lo, hi = max(m["min"] for m in members), min(m["max"] for m in members)
            value = members[0]["default"]
            log = members[0]["unit"] in ("s", "Hz") and lo > 0
            self.groups.append({"key": key, "name": members[0]["name"].removeprefix("Voice 1 "),
                                "indices": [m["index"] for m in members], "min": lo, "max": hi,
                                "value": value, "log": log})
        voices = document["performance"].get("voice_capacity", 0)
        self.inputs = {}
        if self.mode in ("instrument", "hybrid"):
            self.inputs["midi"] = performance_midi(voices)
            self.segments = [wf.Segment(o, o + n) for o, n, *_ in NOTES]
            self.segments = _merge(self.segments)
        if self.mode == "hybrid":
            self.inputs["audio"] = hybrid_input()
        if self.mode == "fx":
            self.inputs["audio"] = fx_input()
            self.segments = wf.detect_segments(self.inputs["audio"].T, SR)

    # z <-> group value
    def _u(self, g, p):
        return math.log(p) if g["log"] else p

    def span(self, g):
        return self._u(g, g["max"]) - self._u(g, g["min"])

    def z_bounds(self):
        return np.array([[(self._u(g, g["min"]) - self._u(g, g["value"])) / self.span(g),
                          (self._u(g, g["max"]) - self._u(g, g["value"])) / self.span(g)] for g in self.groups])

    def values(self, z):
        out = []
        for g, zz in zip(self.groups, z):
            u = self._u(g, g["value"]) + zz * self.span(g)
            out.append(float(np.clip(math.exp(u) if g["log"] else u, g["min"], g["max"])))
        return out

    def dp_dz(self):
        return np.array([g["value"] * self.span(g) if g["log"] else self.span(g) for g in self.groups])

    def render_parameters(self, p):
        doc = dict(self.doc)
        doc["tensors"] = dict(self.doc["tensors"])
        doc["tensors"]["parameters"] = dict(self.doc["tensors"]["parameters"], values=[float(v) for v in p])
        with NativeRuntime(doc, SR) as runtime:
            raw = runtime.render(frames=_frames(), **self.inputs)
        out = np.zeros((raw.shape[0], 2))
        for index, channel, gain in self.doc["outputMix"]:
            out[:, channel] += raw[:, index] * gain
        if not np.isfinite(out).all():
            raise ValueError(f"{self.id}: nonfinite render")
        return out

    def render_groups(self, group_values):
        p = self.p0.copy()
        for g, v in zip(self.groups, group_values):
            p[g["indices"]] = v
        return self.render_parameters(p)

    def measure(self, audio):
        return wf.measure(audio.T, SR, self.segments)


def _merge(segments):
    segments = sorted(segments, key=lambda s: s.onset)
    out = [segments[0]]
    for s in segments[1:]:
        if s.onset <= out[-1].offset:
            out[-1] = wf.Segment(out[-1].onset, max(out[-1].offset, s.offset))
        else:
            out.append(s)
    return out


def load_calibration(path=CALIBRATION):
    """The percentile space the factory fallbacks were measured in."""
    return wf.Calibration.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def load_sounds():
    return [Sound(json.loads(path.read_text(encoding="utf-8"))) for path in sorted(FACTORY.glob("*.amo.json"))]


def calibrate(sounds, rng):
    samples, valid = [], []
    for sound in sounds:
        draws = [np.zeros(len(sound.groups))]
        if sound.groups:
            bounds = sound.z_bounds()
            draws += [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(BACKGROUND)]
        for z in draws:
            v, ok = sound.measure(sound.render_groups(sound.values(z)))
            samples.append(v)
            valid.append(ok)
    return wf.Calibration.fit(np.array(samples), np.array(valid))


def descriptor_units(calibration, base_value, gain=wf.DEFAULT_GAIN):
    """Descriptor distance that moves the percentile by `gain`: secant over p0 -+ gain."""
    units = np.zeros(8)
    p0 = calibration.percentile(base_value)
    for k in range(8):
        q = np.asarray(calibration.quantiles[k])
        grid = np.linspace(0, 1, q.size)
        lo, hi = np.interp(max(p0[k] - gain, 0), grid, q), np.interp(min(p0[k] + gain, 1), grid, q)
        reach = min(p0[k] + gain, 1) - max(p0[k] - gain, 0)
        units[k] = (hi - lo) / reach * gain if reach > 0 and hi > lo else 0.0
    return units, p0


def metric_at(sound, z, step=STEP):
    """phi metric factor (U, S) and descriptor Jacobian Jd [8, groups] at z, per unit of z."""
    coordinates = Coordinates(["linear"] * len(sound.groups), sound.z_bounds())
    return parameter_metric(lambda zz: sound.render_groups(sound.values(zz)), np.asarray(z, np.float64),
                            np.ones(len(sound.groups), bool), coordinates, step=step,
                            rank=len(sound.groups), sample_rate=SR, descriptors=sound.measure)


def sound_matrix(sound, calibration):
    """Measured fallback for one sound: (wave_features block or None, report dict)."""
    report = {"id": sound.id, "groups": [g["name"] for g in sound.groups], "knobs": {}}
    if not sound.groups:
        report["note"] = "no editable parameters; the knobs stay inactive"
        return None, report
    base_audio = sound.render_groups(sound.values(np.zeros(len(sound.groups))))
    base_value, base_valid = sound.measure(base_audio)
    metric = metric_at(sound, np.zeros(len(sound.groups)))
    lam = np.full(len(sound.groups), RIDGE * max(float(metric["S"][0]) ** 2, 1e-12))
    units, p0 = descriptor_units(calibration, base_value)
    usable = base_valid & metric["Jd_valid"] & (units > 0)
    dp_dz = sound.dp_dz()

    def column(hold, k):
        """Knob k's parameter move at +1, kept within the farther authored bound."""
        directions, active = wf.teacher_directions(metric["Jd"], metric["U"], metric["S"], lam,
                                                   metric["free_mask"], hold_others=hold)
        if not (active[k] and usable[k]):
            return None
        move = directions[:, k] * units[k] * dp_dz
        # the plugin clamps wave-moved parameters to their authored bounds; a knob alone
        # reaches at most the farther bound, so the nearer side saturates there
        scale = 1.0
        for g, m in zip(sound.groups, move):
            room = max(g["max"] - g["value"], g["value"] - g["min"])
            if abs(m) > room:
                scale = min(scale, room / abs(m))
        return move * scale

    def inside(move):
        """Largest scale <= 1 that keeps +-move inside both authored bounds (no saturation)."""
        scale = 1.0
        for g, m in zip(sound.groups, move):
            room = min(g["max"] - g["value"], g["value"] - g["min"])
            if abs(m) > room:
                scale = min(scale, room / abs(m))
        return scale

    def verify(k, move):
        """Render +-1 exactly as the plugin applies it; percentile moves of k and of the rest."""
        moves, others = {}, {}
        for c in (1.0, -1.0):
            values = [float(np.clip(g["value"] + c * m, g["min"], g["max"])) for g, m in zip(sound.groups, move)]
            v, ok = sound.measure(sound.render_groups(values))
            change = calibration.percentile(v) - p0
            moves[c] = float(change[k])
            others[c] = float(np.max(np.abs(np.delete(change * (ok & base_valid), k))))
        up_ok = moves[1.0] >= MIN_MOVE or (p0[k] > 1 - MIN_MOVE and moves[1.0] > -MIN_MOVE / 2)
        down_ok = moves[-1.0] <= -MIN_MOVE or (p0[k] < MIN_MOVE and moves[-1.0] < MIN_MOVE / 2)
        # main direction: wherever the knob's own descriptor moved, no other moved further
        # (the training dominance loss relu(|move_j| - |move_k|), with DOMINANCE_SLACK)
        dominant = all(others[c] <= abs(moves[c]) + DOMINANCE_SLACK for c in (1.0, -1.0)
                       if abs(moves[c]) >= MIN_MOVE)
        return up_ok and down_ok, dominant, moves, others

    group_matrix = np.zeros((len(sound.groups), 8))
    for k in range(8):
        entry = report["knobs"].setdefault(wf.DESCRIPTORS[k], {})
        entry["kept"], entry["percentile"] = False, round(float(p0[k]), 3)
        entry["reason"] = "not measurable on this sound or no parameter moves it"
        tried = []
        for hold in HOLD_OTHERS:
            move = column(hold, k)
            if move is None or not np.any(move):
                continue
            near = inside(move)
            for scale in sorted({*SCALES, near} if near > 0.05 else set(SCALES), reverse=True):
                right_way, dominant, moves, others = verify(k, move * scale)
                tried.append({"hold_others": hold, "scale": scale, "move_plus": round(moves[1.0], 3),
                              "move_minus": round(moves[-1.0], 3),
                              "other": round(max(others.values()), 3)})
                if right_way and dominant:
                    group_matrix[:, k] = move * scale
                    entry.update(tried[-1], kept=True)
                    entry.pop("reason")
                    break
                entry["reason"] = ("another descriptor moved further than this one" if right_way
                                   else "rendered descriptor did not move the right way at +1 and -1")
            if entry["kept"]:
                break
        if not entry["kept"]:
            entry["tried"] = tried
    if not np.any(group_matrix):
        report["note"] = "no knob passed verification"
        return None, report
    matrix = np.zeros((sound.p0.size, 8))
    for g, row in zip(sound.groups, group_matrix):
        matrix[g["indices"]] = row
    matrix[np.abs(matrix) < 1e-12] = 0.0
    block = {"schema": wf.SCHEMA, "descriptors": list(wf.DESCRIPTORS),
             "matrix": {"axes": ["destination", "source"], "shape": list(matrix.shape),
                        "values": [float(f"{v:.6g}") for v in matrix.flatten()]}}
    return block, report


def build(write=False, report_path=None, calibration=None, workers=1):
    sounds = load_sounds()
    fitted = calibration is None
    if fitted:
        calibration = calibrate(sounds, np.random.default_rng(SEED))
    if write and fitted:
        CALIBRATION.write_text(json.dumps(calibration.to_json()) + "\n", encoding="utf-8")
    blocks, reports = {}, []
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(sound_matrix, sounds, [calibration] * len(sounds)))
    for sound, (block, report) in zip(sounds, results):
        reports.append(report)
        if block is not None:
            blocks[sound.id] = block
    if write:
        write_cpp(sounds, blocks)
    if report_path:
        Path(report_path).write_text(json.dumps({"schema": "amo.factory-wave-report/1", "step": STEP,
                                                 "ridge": RIDGE, "gain": wf.DEFAULT_GAIN,
                                                 "background_per_sound": BACKGROUND, "sounds": reports},
                                                indent=2) + "\n", encoding="utf-8")
    return blocks, reports


def write_cpp(sounds, blocks):
    """Sparse (program, parameter, knob, value) table read by FactoryPrograms.cpp."""
    lines = ["// Generated by `python -m training.amo.factory_wave --write`; do not edit by hand.",
             "// Linear wave feature fallback (amo.wave-features/1) of each factory sound, measured on",
             "// the native renderer. Entries: program id, parameter index, knob (descriptor), value.",
             "#pragma once", "", "#include <cstddef>", "", "namespace alfa::tensorhost::factorywave", "{",
             "struct Entry", "{", "    const char* program;", "    std::size_t parameter, knob;",
             "    double value;", "};", "inline constexpr Entry entries[] = {"]
    for sound in sounds:
        block = blocks.get(sound.id)
        if block is None:
            continue
        values = np.asarray(block["matrix"]["values"]).reshape(block["matrix"]["shape"])
        for d, k in zip(*np.nonzero(values)):
            lines.append(f'    {{"{sound.id}", {int(d)}, {int(k)}, {float(values[d, k])!r}}},')
    lines += ["};", "} // namespace alfa::tensorhost::factorywave", ""]
    target = ROOT / "src" / "tensor_plugin" / "src" / "FactoryWaveFeatures.inc"
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write src/tensor_plugin/src/FactoryWaveFeatures.inc")
    parser.add_argument("--report", help="write the verification report JSON here")
    parser.add_argument("--workers", type=int, default=1, help="sounds measured in parallel")
    parser.add_argument("--reuse-calibration", action="store_true",
                        help="use the committed calibration instead of fitting it again")
    args = parser.parse_args(argv)
    _, reports = build(args.write, args.report, load_calibration() if args.reuse_calibration else None,
                       args.workers)
    for report in reports:
        kept = [k for k, e in report["knobs"].items() if e.get("kept")]
        print(f"{report['id']:22s} {len(kept)}/8 knobs: {', '.join(kept) or '-'}  {report.get('note', '')}")


if __name__ == "__main__":
    main()
