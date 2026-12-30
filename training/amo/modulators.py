"""Movement at zero depth: what a construction can be given without changing it.

Almost no corpus construction changes while a note is held, so no knob over its own
coordinates can make it complex (CONTROL-DESIGN.md §14, §15). `add_modulators` appends slow
sources after the construction's own nodes and projects them onto the parameters that shape
its timbre: partial and mode levels, filter cutoff and Q, FM or ring depth, drive. The depth
of every source is a parameter that starts at 0, and a projection of 0 adds exactly 0, so the
sound is the same sample by sample until one is turned up.

    early     lines that start with the note: it begins displaced, passes through other
              timbres and has settled into the loaded sound after complexity.EARLY seconds
    late      lines that leave the loaded sound at that moment and keep moving
    wander    four oscillators at unrelated rates, each with its own share of the targets:
              several movements at once, whose combination does not come back within a note
    flicker   three faster ones, shared out differently: frequent changes of direction

A line is an envelope read through a table whose drive is the depth. It follows the ADSR
level, so it runs on through the release, and a pulse on every note-on restarts it. The
depths are parameters, so the plugin's X controls can turn them.
"""
import copy

from .complexity import EARLY

SINES = (("wander", (0.19, 0.31, 0.47, 0.71)), ("flicker", (1.1, 1.7, 2.3)))
GROUPS = ("early", "late", "wander", "flicker")
# Share of a target's valid range each group may use at depth 1. Early and late never sound
# together, so what can sound at once reaches 1.
DEPTH = {"early": 0.45, "late": 0.45, "wander": 0.35, "flicker": 0.20}
# Early and late on targets that stay valid at any value, by kind: a partial or mode level reaches
# 3.5 times its value, an FM depth 11 times, a cutoff 4.4 times up and a third down.
FREE_DEPTH = {"level": 2.5, "sine": 2.0, "cutoff": 2.0}
CLOCK = 16                   # samples between updates
MAX_TARGETS = 12
LATE_SECONDS = 30.0          # a late line comes to rest after this


def _late(offset, low, high, first, grown):
    """(seconds, value) pairs: rest until EARLY, then uneven strides between low and high, back to 0.

    The strides grow from the share `first` of their size to all of it in `grown` seconds, so
    each one goes further than the last and even a single line keeps reaching new timbres.
    """
    pairs, t, k = [(EARLY, 0.0)], 0.0, 0
    while t < LATE_SECONDS:
        golden = ((k + offset) * 0.6180339887) % 1.0
        stride = 0.35 + 0.4 * ((golden * 7.0) % 1.0)
        far = min(1.0, first + (1 - first) * t / grown) * (0.8 + 0.2 * golden)
        pairs.append((stride, far * (high if k % 2 == 0 else low)))
        t, k = t + stride, k + 1
    return pairs + [(0.5, 0.0)]


# Two independent lines for targets that move both ways, and one mostly upward for a cutoff.
LINES = {
    "early": {"a": [(0.002, 1.0), (0.30, -1.0), (0.26, 0.7), (EARLY - 0.562, 0.0)],
              "b": [(0.002, -0.6), (0.17, 1.0), (0.33, -0.9), (EARLY - 0.502, 0.0)],
              "up": [(0.002, 1.0), (0.32, -0.2), (0.24, 0.6), (EARLY - 0.562, 0.0)]},
    "late": {"a": _late(0, -1.0, 1.0, 0.5, 1.5), "b": _late(3, 1.0, -0.8, 0.5, 1.5),
             "up": _late(1, -0.2, 1.0, 0.35, 2.5)},
}


def _targets(doc, metadata, bounds):
    """[(parameter index, reach, kind)]: reach is the largest total deviation that keeps it valid.

    `kind` is a key of FREE_DEPTH for a target that stays valid beyond it, else None.
    """
    if any(node["primitive"] == "excitation.impulse" for node in doc["instances"]):
        return []                              # a struck sound is over before a slow oscillator has moved
    values = doc["tensors"]["parameters"]["values"]
    limits = bounds["parameters"]
    weights = {name: doc["tensors"][name]["values"] for name in ("routing", "modulation")}
    sources = {}
    for p in doc["projections"]:
        sources.setdefault(p["parameter_element"], []).append((p["source"], weights[p["weights"]][p["weight_element"]]))
    # Sine nodes whose output another node's parameter reads: FM, AM and ring modulators.
    first_output, outputs = {}, 0
    modulating = {p["source_element"] for p in doc["projections"] if p["source"] == "output_history"}
    for i, node in enumerate(doc["instances"]):
        first_output[i] = outputs
        outputs += 2 if node["primitive"].startswith("spatial.") else 1
    names = {m["index"]: m["name"] for m in metadata}
    into_frequency = {p["source_element"] for p in doc["projections"]
                      if p["source"] == "output_history" and names.get(p["parameter_element"]) == "frequency base"}
    out = []
    for m in metadata:
        p, name, op = m["index"], m["name"], m["primitive"]
        v, (lo, hi) = values[p], limits[p]
        driven = sum(abs(w) for source, w in sources.get(p, []) if source == "state")
        reach = 0.0
        if op == "osc.additive" and name.endswith("amplitude base") and not name.startswith("partial-0"):
            reach = driven
        elif op == "physical.modal_rotation.v1" and name.endswith("gain") and not name.startswith("mode-0"):
            reach = v
        elif name == "cutoff Hz":
            reach = 1.7 * v                    # the kernel clamps to 1 Hz .. 0.49 of the sample rate
        elif name in ("Q", "gain", "wet", "damping") or (name == "drive" and lo < hi):
            reach = 0.9 * v
        elif name == "delay updates":
            reach = min(v - lo, hi - v) + 0.5 * (min(v, hi) - lo)
            reach = min(reach, v - 4.0, hi - v) if hi > v else 0.0
        elif name in ("allpass coefficient", "coefficient", "dispersion"):
            reach = max(0.0, 0.85 - abs(v))
        elif op == "math.sine" and name == "amplitude" and first_output[m["instance"]] in modulating:
            reach = 5.0 * v if first_output[m["instance"]] in into_frequency else v     # FM: up to six-fold depth
        kind = ("cutoff" if name == "cutoff Hz" else "sine" if op == "math.sine"
                else "level" if name.startswith(("partial-", "mode-")) else None)
        if reach > 1e-6:
            out.append((p, float(reach), kind))
    if len(out) > MAX_TARGETS:                 # evenly over the spectrum, not only its bottom
        step = (len(out) - 1) / (MAX_TARGETS - 1)
        out = [out[round(i * step)] for i in range(MAX_TARGETS)]
    return out


def add_modulators(doc, metadata, bounds):
    """(document with modulators, their depth parameters [{index, group, name}]).

    `metadata` and `bounds` are make_document's for the construction's family. The document's
    own tensors, states and outputs keep their positions. Without a target it is returned as is.
    Early and late lines need the construction's ADSR; without one there are only oscillators.
    """
    targets = _targets(doc, metadata, bounds)
    if not targets:
        return doc, []
    doc = copy.deepcopy(doc)
    tensors, budget, added = doc["tensors"], doc["budget"], []
    outputs = sum(2 if n["primitive"].startswith("spatial.") else 1 for n in doc["instances"])

    def push(name, value):
        tensor = tensors[name]
        tensor["values"].append(float(value))
        tensor["shape"] = [len(tensor["values"])]
        if "presence" in tensor:
            tensor["presence"].append(True)
        for key in (f"{name.removesuffix('s')}_elements", "stored_tensor_elements"):
            if key in budget:
                budget[key] += 1
        return len(tensor["values"]) - 1

    def node(primitive, name, parameters, states=0, asset=None, reads=None):
        """Append an instance; returns (its first parameter, its output)."""
        nonlocal outputs
        offset = [push("parameters", v) for v in parameters][0]
        doc["parameter_locks"] += [False] * len(parameters)
        bindings = [] if reads is None else [{
            "source": "output_history", "source_element": reads, "destination_element": 0,
            "weights": "routing", "weight_element": push("routing", 1.0), "missing_source": "zero"}]
        assets = [] if asset is None else [{"axes": ["sample"], "shape": [len(asset)],
                                            "values": [float(v) for v in asset]}]
        doc["instances"].append({
            "primitive": primitive, "instance_id": name, "activation": push("activation", 1.0),
            "parameters": {"offset": offset, "count": len(parameters)},
            "clock": {"period_samples": CLOCK, "phase_samples": 0}, "output_between_updates": "hold",
            "state_size": states, "initial_state": [0.0] * states, "assets": assets,
            "input_channels": len(bindings), "audio_bindings": bindings})
        budget["active_primitives"] += 1
        budget["state_elements"] += states
        budget["output_elements"] += 1
        budget["projection_terms"] += len(bindings)
        budget["stored_tensor_elements"] += len(bindings) + len(asset or ())
        outputs += 1
        return offset, outputs - 1

    def project(source, element, parameter, weight, tensor="modulation"):
        doc["projections"].append({
            "source": source, "source_element": element, "parameter_element": parameter,
            "weights": tensor, "weight_element": push(tensor, weight), "missing_source": "zero"})
        budget["projection_terms"] += 1

    if any(n["primitive"] == "control.adsr" for n in doc["instances"]):
        level, state = None, 0
        for n in doc["instances"]:
            if n["primitive"] == "control.adsr":
                level = state
                break
            state += n["state_size"]
        gate, pulse = node("excitation.impulse", "note-on", (0.0, 2.0), states=1)
        project("midi", 2, gate, 1.0, "routing")
        for group in ("early", "late"):
            shares = {}                        # line -> its targets; both ways: +a, +b, -a, -b in turn
            both_ways = 0
            for p, reach, kind in targets:
                line, sign = "up", 1.0
                if kind != "cutoff":
                    line, sign = "ab"[both_ways % 2], 1.0 if both_ways % 4 < 2 else -1.0
                    both_ways += 1
                share = FREE_DEPTH.get(kind, DEPTH[group])
                shares.setdefault(line, []).append((p, sign * reach * share))
            for line, mine in shares.items():
                run, envelope = node("control.multistage_envelope", f"{group}-{line}-line", (0.0,), states=2,
                                     asset=[v for pair in LINES[group][line] for v in pair])
                project("state", level, run, 1.0, "routing")
                project("output_history", pulse, run, -1.0, "routing")
                depth, output = node("nonlinear.waveshape_table", f"{group}-{line}", (0.0,),
                                     asset=(-1.0, 0.0, 1.0), reads=envelope)
                for p, weight in mine:
                    project("output_history", output, p, weight)
                added.append({"index": depth, "group": group, "name": f"{group} {line} depth"})
    for group, rates in SINES:
        for number, hz in enumerate(rates):
            step = (lambda i: i) if group == "wander" else (lambda i: i // 2 + i)
            mine = [t for i, t in enumerate(targets) if step(i) % len(rates) == number]
            if not mine:
                continue
            frequency, output = node("math.sine", f"{group}-{number}", (hz, 0.0), states=1)
            for p, reach, _ in mine:
                project("output_history", output, p, DEPTH[group] * reach)
            added.append({"index": frequency + 1, "group": group, "name": f"{group} {hz:g} Hz depth"})
    return doc, added
