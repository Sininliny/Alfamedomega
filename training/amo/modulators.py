"""Slow modulators at zero depth: movement a construction can be given without changing it.

Almost no corpus construction changes while a note is held, so no knob over its own
coordinates can make it complex (CONTROL-DESIGN.md §14). `add_modulators` appends slow sine
oscillators after the construction's own nodes and projects them onto the parameters that
shape its timbre: partial and mode levels, filter cutoff and Q, FM or ring depth, drive.
Every oscillator's amplitude is a parameter that starts at 0, and a projection of 0 adds
exactly 0, so the sound is the same sample by sample until one is turned up.

    drift     one oscillator that moves every target, neighbours in opposite directions:
              one long movement
    wander    four oscillators at unrelated rates, each with its own share of the targets:
              several movements at once, whose combination does not come back within a note
    flicker   three faster ones, shared out differently: frequent changes of direction

The amplitudes are parameters, so the plugin's X controls can turn them.
"""
import copy

RATES = (("drift", (0.13,)), ("wander", (0.19, 0.31, 0.47, 0.71)), ("flicker", (1.1, 1.7, 2.3)))
# Share of a target's range each group may use at amplitude 1; together they reach it.
DEPTH = {"drift": 0.45, "wander": 0.35, "flicker": 0.20}
CLOCK = 16                   # samples between updates
MAX_TARGETS = 12


def _targets(doc, metadata, bounds):
    """[(parameter index, reach)]: reach is the largest total deviation that keeps it valid."""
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
        if reach > 1e-6:
            out.append((p, float(reach)))
    if len(out) > MAX_TARGETS:                 # evenly over the spectrum, not only its bottom
        step = (len(out) - 1) / (MAX_TARGETS - 1)
        out = [out[round(i * step)] for i in range(MAX_TARGETS)]
    return out


def add_modulators(doc, metadata, bounds):
    """(document with modulators, their amplitude parameters [{index, group, hz}]).

    `metadata` and `bounds` are make_document's for the construction's family. The document's
    own tensors, states and outputs keep their positions. Without a target it is returned as is.
    """
    targets = _targets(doc, metadata, bounds)
    if not targets:
        return doc, []
    doc = copy.deepcopy(doc)
    tensors = doc["tensors"]

    def push(name, value):
        tensor = tensors[name]
        tensor["values"].append(float(value))
        tensor["shape"] = [len(tensor["values"])]
        if "presence" in tensor:
            tensor["presence"].append(True)
        return len(tensor["values"]) - 1

    outputs = sum(2 if n["primitive"].startswith("spatial.") else 1 for n in doc["instances"])
    added, terms, nodes = [], 0, 0
    for group, rates in RATES:
        for number, hz in enumerate(rates):
            if group == "wander":
                mine = [(i, 1.0) for i in range(len(targets)) if i % len(rates) == number]
            elif group == "flicker":
                mine = [(i, 1.0) for i in range(len(targets)) if (i // 2 + i) % len(rates) == number]
            else:
                mine = [(i, -1.0 if i % 2 else 1.0) for i in range(len(targets))]
            if not mine:
                continue
            offset = push("parameters", hz)
            amplitude = push("parameters", 0.0)
            doc["parameter_locks"] += [False, False]
            doc["instances"].append({
                "primitive": "math.sine", "instance_id": f"{group}-{number}", "activation": push("activation", 1.0),
                "parameters": {"offset": offset, "count": 2},
                "clock": {"period_samples": CLOCK, "phase_samples": 0}, "output_between_updates": "hold",
                "state_size": 1, "initial_state": [0.0], "assets": [], "input_channels": 0, "audio_bindings": []})
            for i, sign in mine:
                p, reach = targets[i]
                doc["projections"].append({
                    "source": "output_history", "source_element": outputs, "parameter_element": p,
                    "weights": "modulation", "weight_element": push("modulation", sign * DEPTH[group] * reach),
                    "missing_source": "zero"})
                terms += 1
            added.append({"index": amplitude, "group": group, "hz": hz})
            outputs += 1
            nodes += 1
    budget = doc["budget"]
    for key, extra in (("active_primitives", nodes), ("state_elements", nodes), ("parameter_elements", 2 * nodes),
                       ("modulation_elements", terms), ("output_elements", nodes),
                       ("stored_tensor_elements", 3 * nodes + terms), ("projection_terms", terms)):
        budget[key] += extra
    return doc, added
