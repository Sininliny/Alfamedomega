"""Pitch normalisation for analysis: move a note into the trained register, guess, map back.

Math (see PITCH-NORMALIZATION.md): varispeed by r = 2**(s/12) is the time scaling
y(t) = x(r t). It multiplies every frequency by r and divides every duration by r. If a
construction C plays x at note n, then the construction Phi_r(C) (every Hz-valued
coordinate times r, every duration divided by r, everything dimensionless unchanged)
plays y at note n + s. So we analyse y at note n + s, which lies where the encoder was
trained, get C' ~ Phi_r(C), and return Phi_{1/r}(C'), which plays at the original note.

Units come from the native primitive metadata (src/tensor: Kernels.h ``units``). A
coordinate whose unit is not a pure power of frequency (one-pole and allpass
coefficients, per-sample feedback) is mapped through its equivalent corner frequency or
left alone; ``scale_construction`` reports those as approximate.
"""

import copy
import math

import numpy as np

# Unit of each parameter, by primitive and local index; a tuple repeats per element group.
HZ, SECONDS, UPDATES, LINEAR, POLE, ALLPASS, NEG_ALLPASS, FEEDBACK = (
    "Hz", "seconds", "updates", "linear", "pole", "allpass", "negated allpass", "per-sample feedback")
# Per-update input gains of recursive filters and one-sample impulses: a discrete sum stands
# for an integral over time, so these carry hidden powers of the update period (see the doc).
IMPULSE, ROTATION_GAIN, RESONATOR_GAIN = "impulse area", "rotation input gain", "resonator input gain"
UNITS = {
    "control.adsr": [LINEAR, SECONDS, SECONDS, LINEAR, SECONDS],
    "math.sine": [HZ, LINEAR],
    "osc.polyblep_saw": [HZ, LINEAR],
    "osc.wavetable": [HZ, LINEAR],
    "osc.additive": (HZ, LINEAR),
    "filter.biquad_lowpass": [HZ, LINEAR],
    "filter.biquad_highpass": [HZ, LINEAR],
    "filter.biquad_bandpass": [HZ, LINEAR],
    "excitation.impulse": [LINEAR, IMPULSE],
    "excitation.white_noise": [],
    "physical.resonator": (HZ, SECONDS, RESONATOR_GAIN),
    "physical.modal_bank": (HZ, SECONDS, RESONATOR_GAIN),
    "physical.modal_rotation.v1": (HZ, SECONDS, ROTATION_GAIN),
    "physical.tuned_waveguide.v1": [HZ, LINEAR, POLE, ALLPASS],
    "nonlinear.tanh": [LINEAR],
    "nonlinear.tanh.v1": [LINEAR, LINEAR, LINEAR],
    "nonlinear.cubic_softclip": [LINEAR],
    "nonlinear.feedback_tanh": [LINEAR, FEEDBACK],
    "time.ring_delay.v1": [UPDATES, LINEAR],
    "time.ring_delay_cubic.v1": [UPDATES, LINEAR],
    "time.ring_allpass.v1": [UPDATES, LINEAR],
    "time.phaser_one_stage": [NEG_ALLPASS, LINEAR],
    "spatial.constant_power_pan": [LINEAR],
    "spatial.stereo_width": [LINEAR],
}
# Power of the frequency factor f each unit scales with (Hz ~ f, time ~ 1/f).
POWER = {HZ: 1, SECONDS: -1, UPDATES: -1, LINEAR: 0, IMPULSE: -1, ROTATION_GAIN: 1, RESONATOR_GAIN: 2}
APPROXIMATE = {POLE, ALLPASS, NEG_ALLPASS, FEEDBACK, RESONATOR_GAIN}
# Ring delays read at most capacity - margin updates back.
RING_MARGIN = {"time.ring_delay.v1": 0, "time.ring_delay_cubic.v1": 2, "time.ring_allpass.v1": 1}
RING_HEADER = 2  # two cursor limbs before the history


def trained_notes(centres=(36, 47, 58, 69), spread=2, low=34, high=69):
    """MIDI notes the corpus encoder heard: prepare.performance_for's register clusters."""
    return sorted({min(high, max(low, c + d)) for c in centres for d in range(-spread, spread + 1)})


TRAINED_NOTES = trained_notes()


def parse_mode(text):
    """'nearest' (default), 'off', or 'fixed:N' / an integer N for a fixed analysis note."""
    text = str(text).strip().lower()
    if text in ("nearest", "off"):
        return text, None
    if text.startswith("fixed:"):
        text = text[len("fixed:"):]
    try:
        return "fixed", int(text)
    except ValueError:
        raise ValueError(f"pitch normalisation must be nearest, off or fixed:N, not {text!r}") from None


def choose_shift(note, mode="nearest", notes=TRAINED_NOTES):
    """Whole semitones s such that note + s is the analysis note."""
    kind, target = parse_mode(mode)
    if kind == "off":
        return 0
    if kind == "fixed":
        return int(target - note)
    # Nearest trained note; ties go to the smaller shift, then downwards (less tail cut).
    best = min(notes, key=lambda m: (abs(m - note), m - note > 0))
    return int(best - note)


def _unit(primitive, local):
    units = UNITS.get(primitive)
    if units is None:
        return None
    if isinstance(units, tuple):
        return units[local % len(units)]
    return units[local] if local < len(units) else None


def _scale_value(value, unit, f):
    if unit in POWER:
        return value * f ** POWER[unit]
    if unit == POLE:  # one-pole y = (1-d) x + d y1: corner ~ -ln(d), so d -> d**f
        return float(np.clip(value, 0.0, 0.999999)) ** f
    if unit in (ALLPASS, NEG_ALLPASS):
        # First-order allpass (c + z^-1)/(1 + c z^-1): tan(w/2) = (1 + c)/(1 - c) at its
        # 90-degree frequency w. The phaser stores c = -p.
        c = -value if unit == NEG_ALLPASS else value
        c = float(np.clip(c, -0.999999, 0.999999))
        w = 2 * math.atan((1 + c) / (1 - c))
        t = math.tan(min(max(w * f, 1e-4), math.pi * 0.995) / 2)
        c = (t - 1) / (t + 1)
        return -c if unit == NEG_ALLPASS else c
    return value  # per-sample feedback: no frequency-free equivalent; kept


def _saturated(value, unit, f):
    if unit == POLE:
        return value <= 0 or value >= 0.999999
    c = float(np.clip(-value if unit == NEG_ALLPASS else value, -0.999999, 0.999999))
    w = 2 * math.atan((1 + c) / (1 - c)) * f
    return not 1e-4 < w < math.pi * 0.995


def _parameter_units(doc):
    """Unit and owning instance of every global parameter index (None where unknown)."""
    count = len(doc["tensors"]["parameters"]["values"])
    units, owners, unknown = [None] * count, [None] * count, []
    for node, instance in enumerate(doc["instances"]):
        block = instance["parameters"]
        for local in range(block["count"]):
            unit = _unit(instance["primitive"], local)
            units[block["offset"] + local] = unit
            owners[block["offset"] + local] = node
            if unit is None:
                unknown.append(f"{instance['primitive']}[{local}]")
    return units, owners, unknown


def _source_power(projection):
    # midi element 0 is the note frequency in Hz; every other source is a dimensionless signal.
    return 1 if projection["source"] == "midi" and projection["source_element"] == 0 else 0


def scalable(doc):
    """Primitives without unit metadata (normalisation would be a guess for them)."""
    return sorted(set(_parameter_units(doc)[2]))


def scale_construction(doc, f, max_hz=None):
    """Phi_f: the construction that plays doc's sound with every frequency times f.

    Returns (new_doc, report). ``max_hz`` clamps Hz coordinates (a sample rate's
    Nyquist margin); clamped and approximate coordinates are listed in the report.
    """
    if f <= 0:
        raise ValueError("frequency factor must be positive")
    out = copy.deepcopy(doc)
    units, owners, unknown = _parameter_units(out)
    if unknown:
        raise ValueError("no unit metadata for " + ", ".join(sorted(set(unknown))))
    report = {"factor": f, "approximate": [], "clamped": [], "grown_rings": []}
    params = out["tensors"]["parameters"]["values"]
    names = [f"{out['instances'][owners[i]]['primitive']}[{i - out['instances'][owners[i]]['parameters']['offset']}]"
             for i in range(len(params))]
    for i, unit in enumerate(units):
        old = params[i]
        params[i] = float(_scale_value(old, unit, f))
        if unit in APPROXIMATE and old != params[i] or unit == FEEDBACK and old != 0:
            report["approximate"].append(f"{names[i]} ({unit})")
        if unit in (ALLPASS, NEG_ALLPASS, POLE) and old != params[i] and _saturated(old, unit, f):
            report["clamped"].append(f"{names[i]} corner outside 0..Nyquist")
        if unit == HZ and max_hz is not None and params[i] > max_hz:
            report["clamped"].append(f"{names[i]} {params[i]:.0f} Hz -> {max_hz:.0f} Hz")
            params[i] = float(max_hz)
    # A projection coefficient carries unit(target) / unit(source).
    for projection in out["projections"]:
        unit = units[projection["parameter_element"]]
        weights = out["tensors"][projection["weights"]]["values"]
        k = projection["weight_element"]
        if unit in POWER:
            weights[k] = float(weights[k] * f ** (POWER[unit] - _source_power(projection)))
        elif unit in APPROXIMATE and weights[k] != 0:
            report["approximate"].append(f"modulation of {names[projection['parameter_element']]} ({unit})")
    _fit_rings(out, report)
    return out, report


def _fit_rings(doc, report):
    """Grow ring histories so a lengthened delay (plus its modulation) still fits."""
    params = doc["tensors"]["parameters"]["values"]
    for node, instance in enumerate(doc["instances"]):
        margin = RING_MARGIN.get(instance["primitive"])
        if margin is None:
            continue
        index = instance["parameters"]["offset"]
        reach = abs(params[index])
        for projection in doc["projections"]:
            if projection["parameter_element"] == index:
                reach += abs(doc["tensors"][projection["weights"]]["values"][projection["weight_element"]])
        need = RING_HEADER + int(math.ceil(reach)) + margin + 2
        if need > instance["state_size"]:
            grow = need - instance["state_size"]
            instance["state_size"] = need
            instance["initial_state"] = list(instance["initial_state"]) + [0.0] * grow
            if "budget" in doc:
                doc["budget"]["state_elements"] = doc["budget"].get("state_elements", 0) + grow
            report["grown_rings"].append(f"{instance['instance_id']} +{grow}")


# ------------------------------------------------------------------------ audio


def resample(audio, rate, target):
    """Band-limited FFT resampling of [frames, channels]; anti-aliased both ways."""
    audio = np.asarray(audio, np.float64)
    if rate == target:
        return audio.copy()
    n = len(audio)
    out = int(round(n * target / rate))
    pad = max(64, n // 8)  # zero tail so the circular FFT does not wrap the end onto the start
    total = n + pad
    m = int(round(total * target / rate))
    spectrum = np.fft.rfft(np.pad(audio, ((0, pad), (0, 0))), axis=0)
    keep = min(len(spectrum), m // 2 + 1)
    taper = np.ones(keep)
    edge = max(1, keep // 40)  # raised-cosine roll-off over the top 2.5 % of the kept band
    taper[-edge:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, edge))
    result = np.zeros((m // 2 + 1, audio.shape[1]), complex)
    result[:keep] = spectrum[:keep] * taper[:, None]
    return np.fft.irfft(result, m, axis=0)[:out] * (m / total)


def varispeed(audio, rate, semitones, target):
    """y(t) = x(r t), r = 2**(s/12), sampled at ``target``: pitch up s, durations / r."""
    r = 2.0 ** (semitones / 12.0)
    return resample(audio, rate * r, target)
