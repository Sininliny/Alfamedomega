"""Teacher, dataset and native evaluation for runtime models of authored sounds.

RUNTIME-DESIGN.md §3-§6. Everything except `runtime_train` is NumPy + native DSP, so it runs
on any CPU with `alfa_tensor_c` built.

    python -m training.amo.runtime_factory calibrate OUT/calibration.json PROGRAM...
    python -m training.amo.runtime_factory teach PROGRAM CALIBRATION OUT/teacher.npz
    python -m training.amo.runtime_factory dataset PROGRAM OUT/teacher.npz OUT/dataset
    python -m training.amo.runtime_train OUT/dataset OUT/model.runtime.json
    python -m training.amo.runtime_factory evaluate PROGRAM CALIBRATION OUT/teacher.npz OUT/model.runtime.json OUT/evaluation.json
"""
import argparse
import copy
import json
import math
import os
import pickle
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import runtime_dataset as rd
from . import runtime_teacher as rt
from . import wave_features as wf
from .native import NativeRuntime
from .runtime_space import ProgramSpace, excitation

PITCHES = (36.0, 48.0, 60.0, 72.0, 84.0)
FX_PITCH = (60.0,)
PERIOD_SAMPLES = 128
PERIOD_SECONDS = PERIOD_SAMPLES / 48000.0
ZERO_KNOB_WEIGHT = 8.0


def load_program(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_calibration(path):
    return wf.Calibration.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def lattice_for(space):
    return FX_PITCH if space.mode == "fx" else PITCHES


# ------------------------------------------------------------------ calibration

def _calibration_job(args):
    path, seed, count = args
    space = ProgramSpace(load_program(path))
    rng = np.random.default_rng(seed)
    low, high = space.u_bounds()
    rows, valid = [], []
    for _ in range(count):
        u = rng.uniform(low, high) if rng.random() < 0.8 else space.u0
        pitch = float(rng.choice(lattice_for(space)))
        try:
            v, ok = space.measure(u, pitch)
        except ValueError:
            continue
        rows.append(v)
        valid.append(ok)
    return rows, valid


def calibrate(programs, out, *, per_program=96, workers=None, seed=3):
    jobs = [(str(p), seed + i * 1000 + j, per_program // 4) for i, p in enumerate(programs) for j in range(4)]
    with get_context("spawn").Pool(workers or os.cpu_count()) as pool:
        results = pool.map(_calibration_job, jobs)
    rows = np.array([r for result in results for r in result[0]])
    valid = np.array([v for result in results for v in result[1]])
    calibration = wf.Calibration.fit(rows, valid)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(calibration.to_json()), encoding="utf-8")
    return {"renders": int(rows.shape[0]), "valid_fraction": valid.mean(0).round(3).tolist()}


# ------------------------------------------------------------------ teacher

_WORKER = {}


def _init_worker(program_path, calibration_path):
    space = ProgramSpace(load_program(program_path), calibration=load_calibration(calibration_path))
    _WORKER["space"] = space


def _path_job(args):
    pitch, k, sign = args
    space = _WORKER["space"]
    d0, valid = space.measure(space.u0, pitch)
    if not valid[k]:
        return pitch, k, sign, (np.array([0.0]), np.asarray(space.u0, float)[None].copy(), 0.0), d0, valid
    return pitch, k, sign, rt.knob_path(space, pitch, k, sign, d0=d0), d0, valid


def _tables(pool, space, lattice):
    """Single-knob paths for every (pitch, knob, sign), one parallel job each."""
    jobs = [(pitch, k, sign) for pitch in lattice for k in range(8) for sign in (1, -1)]
    tables = {pitch: {"pitch": pitch, "paths": {}} for pitch in lattice}
    for pitch, k, sign, path, d0, valid in pool.imap_unordered(_path_job, jobs):
        tables[pitch]["paths"][(k, sign)] = path
        tables[pitch]["d0"], tables[pitch]["valid"] = d0, valid
    return [(pitch, tables[pitch], None) for pitch in lattice]


def _pool_job(args):
    pitch, c, table, jacobian0 = args
    space = _WORKER["space"]
    try:
        u, residual, weight = rt.teacher_point(space, table, c, jacobian0)
    except ValueError:
        u, residual, weight = rt.compose(table, space.u0, c), np.full(8, np.nan), 0.0
    return u, residual, weight


def teach(program_path, calibration_path, out, *, pool_size=1024, workers=None, seed=5, log=print):
    began = time.time()
    space = ProgramSpace(load_program(program_path), calibration=load_calibration(calibration_path))
    lattice = lattice_for(space)
    ctx = get_context("spawn")
    with ctx.Pool(workers or os.cpu_count(), initializer=_init_worker,
                  initargs=(str(program_path), str(calibration_path))) as pool:
        cache = Path(str(out) + ".tables.pkl")
        if cache.exists():
            tables = pickle.loads(cache.read_bytes())
        else:
            tables = _tables(pool, space, lattice)
            cache.write_bytes(pickle.dumps(tables))
        log(f"paths done in {time.time() - began:.0f} s")
        agreement, per_knob, spread = rt.direction_agreement([t for _, t, _ in tables], space)
        reads_midi = space.mode != "fx" and (agreement < 0.95 or spread > 0.25)
        if not reads_midi and len(tables) > 1:
            middle = [t for t in tables if t[0] == 60.0] or tables[len(tables) // 2:len(tables) // 2 + 1]
            tables = middle
        rng = np.random.default_rng(seed)
        c = rt.sample_knobs(rng, pool_size)
        jobs = [(pitch, c[n], table, jac) for pitch, table, jac in tables for n in range(pool_size)]
        results = pool.map(_pool_job, jobs, chunksize=8)
    P = len(tables)
    u = np.array([r[0] for r in results]).reshape(P, pool_size, space.K)
    residual = np.array([r[1] for r in results]).reshape(P, pool_size, 8)
    weight = np.array([r[2] for r in results]).reshape(P, pool_size)
    reached = np.array([[[t["paths"][(k, s)][2] for s in (1, -1)] for k in range(8)] for _, t, _ in tables])
    np.savez_compressed(out, c=c, u=u, residual=residual, weight=weight,
                        lattice=np.array([p for p, _, _ in tables]), reached=reached,
                        d0=np.array([t["d0"] for _, t, _ in tables]),
                        valid=np.array([t["valid"] for _, t, _ in tables]),
                        u0=space.u0, reads_midi=np.array(reads_midi),
                        agreement=np.array(agreement), per_knob=per_knob, spread=np.array(spread))
    turned = np.abs(c) > 1e-6
    abs_res = np.abs(residual)[:, turned]
    summary = {"program": str(program_path), "K": space.K, "coordinates": space.names,
               "lattice": [p for p, _, _ in tables], "reads_midi": bool(reads_midi),
               "direction_agreement": agreement, "per_knob_agreement": per_knob.round(3).tolist(),
               "endpoint_spread_u": spread, "reached_fraction": reached.mean(0).round(3).tolist(),
               "median_abs_residual": float(np.nanmedian(abs_res)) if abs_res.size else 0.0,
               "p90_abs_residual": float(np.nanpercentile(abs_res, 90)) if abs_res.size else 0.0,
               "seconds": round(time.time() - began, 1)}
    Path(str(out) + ".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


# ------------------------------------------------------------------ dataset

def flatten_targets(document, base_parameters):
    t = document["tensors"]
    return np.concatenate([np.asarray(t["activation"]["values"], float), base_parameters,
                           np.asarray(t["routing"]["values"], float), np.asarray(t["modulation"]["values"], float)])


def schemas_of(document):
    return {name: {"axes": document["tensors"][name]["axes"], "padded_shape": document["tensors"][name]["shape"]}
            for name in ("activation", "parameters", "routing", "modulation")}


def presence_of(document):
    out = []
    for name in ("activation", "parameters", "routing", "modulation"):
        tensor = document["tensors"][name]
        out.extend(bool(v) for v in tensor.get("presence", [1] * len(tensor["values"])))
    return out


def dataset(program_path, teacher_path, out, *, sequences=2400, validation=240, events=64, hidden=None, seed=9):
    document = load_program(program_path)
    space = ProgramSpace(document)
    teacher = dict(np.load(teacher_path))
    reads_midi = bool(teacher["reads_midi"])
    voices = space.voices if reads_midi else 0
    widths = {name: 0 for name in ("audio", "midi", "gesture", "user_preference", "latent", "context", "wave_feature")}
    widths["wave_feature"] = 8
    widths["midi"] = voices * rd.VOICE_STRIDE
    presence = presence_of(document)
    # Free coordinates may move inside their authored bounds; everything else is pinned
    # to its authored value by [v, v] bounds, which the native model clamps to exactly.
    reference = flatten_targets(document, space.base_parameters(space.u0))
    bounds = [[float(v), float(v)] for v in reference]
    offset = len(document["tensors"]["activation"]["values"])
    varying = np.zeros(reference.size, dtype=bool)
    for g in space.groups:
        for i in g["indices"]:
            lo = g["min"] - space.contribution[i]
            hi = g["max"] - space.contribution[i]
            bounds[offset + i] = [float(lo), float(hi)]
            varying[offset + i] = True
    for i, present in enumerate(presence):
        if not present:
            bounds[i] = [0.0, 0.0]
            varying[i] = False
    # Loss weights: the diagonal of the perceptual metric G = J^T J + lambda at the authored sound,
    # per group, divided among the group's members and converted from u to raw units
    # (du/dp = 1/p for log coordinates), so the loss approximates the audible size of an error.
    _, U, S, lam, _free = space.jacobian(space.u0, 60.0 if space.mode != "fx" else FX_PITCH[0])
    g = ((U * S[None, :]) ** 2).sum(1) + lam if S.size else lam
    loss_weight = np.zeros(reference.size)
    effective0 = space.effective(space.u0)
    for k, group in enumerate(space.groups):
        for i in group["indices"]:
            du_dp = 1.0 / max(abs(effective0[i]), 1e-9) if space.log[k] else 1.0
            loss_weight[offset + i] = g[k] / len(group["indices"]) * du_dp ** 2
    rng = np.random.default_rng(seed)
    c_all = teacher["c"]
    zero = ~np.any(np.abs(c_all) > 1e-6, axis=1)
    cut = int(0.85 * c_all.shape[0])
    parts = []
    for count, chosen in ((sequences, np.arange(cut)), (validation, np.arange(cut, c_all.shape[0]))):
        chosen = np.union1d(chosen, np.flatnonzero(zero))      # c = 0 is shared by definition
        pool = {"c": c_all[chosen], "u": teacher["u"][:, chosen], "weight": teacher["weight"][:, chosen],
                "lattice": teacher["lattice"]}
        parts.append(rd.build_sequences(
            rng, pool, count=count, events=events, voices=max(space.voices, 1),
            period_seconds=PERIOD_SECONDS, reads_midi=reads_midi,
            target_of=lambda u: flatten_targets(document, space.base_parameters(u))))
    wave, midi, targets, weights = (np.concatenate([a[i] for a in parts]) for i in range(4))
    # c = 0 must give back the authored sound (§4): anchor those events harder
    weights = weights * np.where(np.any(np.abs(wave) > 1e-6, axis=-1), 1.0, ZERO_KNOB_WEIGHT).astype(np.float32)
    if not reads_midi:
        midi = midi[..., :0]
    # validation sequences use pool entries never seen in training (except c = 0)
    split = np.zeros(sequences + validation, np.int8)
    split[sequences:] = 1
    input_mask = (list(rd.midi_input_mask(voices)) if voices else []) + [True] * 8
    if hidden is None:
        hidden = 16 if space.mode == "fx" else 48
    meta = {"ontology": document.get("ontology", "amo.math/1"), "program": Path(program_path).name,
            "input_widths": widths, "input_mask": [bool(v) for v in input_mask],
            "schemas": schemas_of(document), "hidden_width": hidden, "presence": presence,
            "varying": varying.tolist(), "flat_bounds": bounds, "loss_weight": loss_weight.tolist(), "mask_threshold": 0.5,
            "clock": {"period_samples": PERIOD_SAMPLES, "phase_samples": 0},
            "available_ram_bytes": 64 << 20,
            "provenance": {"teacher": Path(teacher_path).name, "reads_midi": reads_midi,
                           "pool": int(teacher["c"].shape[0]), "lattice": teacher["lattice"].tolist()}}
    rd.save(out, wave=wave, midi=midi, targets=targets, weights=weights, split=split, meta=meta)
    return {"sequences": int(split.size), "events": events, "outputs": int(reference.size),
            "varying": int(varying.sum()), "reads_midi": reads_midi}


# ------------------------------------------------------------------ evaluation

def _render_with(document, model, inputs, knobs, frames, sample_rate):
    document = copy.deepcopy(document)
    for key in ("control_layers", "wave_features"):
        document.pop(key, None)
    if model is not None:
        document["runtimeModel"] = model
        budget = document.setdefault("budget", {})
        budget["compiler_model_bytes"] = max(budget.get("compiler_model_bytes", 0), 1 << 26)
    wave = np.repeat(np.asarray(knobs, np.float32)[None], frames, axis=0)
    with NativeRuntime(document, sample_rate) as runtime:
        raw = runtime.render(frames=frames, wave_feature=wave, **inputs)
    out = np.zeros((frames, 2))
    for index, channel, gain in document["outputMix"]:
        out[:, int(channel)] += raw[:, int(index)] * gain
    return out


def _fallback_document(document, space, knobs):
    """The program's linear wave_features block applied at fixed knobs, if it has one."""
    block = document.get("wave_features")
    if not block:
        return None
    matrix = np.asarray(block["matrix"]["values"], float).reshape(block["matrix"]["shape"])
    doc = copy.deepcopy(document)
    values = space.effective0 + matrix @ np.asarray(knobs, float)
    moved = np.any(matrix != 0, axis=1)
    for meta in document.get("parameter_metadata", []):      # the host clamps moved rows
        i = meta["index"]
        if moved[i]:
            values[i] = min(max(values[i], meta["min"]), meta["max"])
    doc["tensors"]["parameters"]["values"] = values.tolist()
    return doc


def evaluate(program_path, calibration_path, teacher_path, model_path, out, *, count=160, seed=13, max_turned=4):
    document = load_program(program_path)
    calibration = load_calibration(calibration_path)
    space = ProgramSpace(document, calibration=calibration)
    teacher = dict(np.load(teacher_path))
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    # Evaluate with the X contribution folded into the values head (the native C library has
    # no control layers); in the plugin the same contribution is added by mapControls.
    if np.any(space.contribution):
        model = copy.deepcopy(model)
        bias = np.asarray(model["weights"]["values.bias"])
        offset = len(document["tensors"]["activation"]["values"])
        bias[offset:offset + space.base.size] += space.contribution
        model["weights"]["values.bias"] = bias.tolist()
    cache = Path(str(teacher_path) + ".tables.pkl")
    tables = pickle.loads(cache.read_bytes()) if cache.exists() else None
    if tables is not None and len(tables) != len(teacher["lattice"]):
        tables = [t for t in tables if t[0] in set(teacher["lattice"].tolist())]
    rng = np.random.default_rng(seed)
    knobs = rt.sample_knobs(rng, count, zero_fraction=0.1, max_turned=max_turned)
    lattice = teacher["lattice"]
    rows = []
    for n in range(count):
        pitch = float(rng.choice(lattice)) if space.mode != "fx" else float(lattice[0])
        inputs, segments = space._inputs(pitch)
        frames = next(iter(inputs.values())).shape[0]
        if segments is None:
            segments = wf.detect_segments(excitation(space.gate_seconds + space.tail_seconds + 0.2).T, space.sample_rate)
        p_idx = int(np.argmin(np.abs(lattice - pitch)))
        d0, valid0 = teacher["d0"][p_idx], teacher["valid"][p_idx]
        p0 = calibration.percentile(d0)
        target = np.clip(p0 + rt.GAIN * knobs[n], 0, 1)
        turned = (np.abs(knobs[n]) > 1e-6) & valid0.astype(bool)
        # what the teacher could reach along each single-knob path at this pitch
        reach = np.array([teacher["reached"][p_idx, k, 0 if knobs[n][k] >= 0 else 1] for k in range(8)])
        reachable = np.clip(p0 + rt.GAIN * knobs[n] * reach, 0, 1)
        row = {"knobs": knobs[n].round(4).tolist(), "pitch": pitch}
        author = _render_with(document, None, inputs, np.zeros(8), frames, space.sample_rate)
        learned = _render_with(document, model, inputs, knobs[n], frames, space.sample_rate)
        candidates = {"model": learned}
        if tables is not None:
            table = tables[min(p_idx, len(tables) - 1)][1]
            u_teacher = np.clip(rt.compose(table, space.u0, knobs[n]), *space.u_bounds())
            candidates["teacher"] = space.render(u_teacher, pitch)[0]
        fallback = _fallback_document(document, space, knobs[n])
        if fallback is not None:
            candidates["fallback"] = _render_with(fallback, None, inputs, np.zeros(8), frames, space.sample_rate)
        for name, audio in candidates.items():
            values, valid = wf.measure(audio.T, space.sample_rate, segments)
            p = calibration.percentile(values)
            move = p - p0
            ok = turned & valid
            others = (~turned) & valid & valid0.astype(bool)
            main = np.abs(move[ok]).max(initial=0.0)
            row[name] = {
                "target_error": float(np.abs(p - target)[ok].mean()) if ok.any() else 0.0,
                "reachable_target_error": float(np.abs(p - reachable)[ok].mean()) if ok.any() else 0.0,
                "no_move_reachable_error": float(np.abs(p0 - reachable)[ok].mean()) if ok.any() else 0.0,
                "dominance": float(np.maximum(np.abs(move[others]) - main, 0).mean()) if others.any() and ok.any() else 0.0,
                "backwards": float(np.maximum(-np.sign(knobs[n][ok]) * move[ok], 0).mean()) if ok.any() else 0.0}
        if not turned.any():
            from . import perceptual
            row["zero_knob_distance"] = float(perceptual.spectral_distance(learned, author, space.sample_rate))
        row["max_abs_knob"] = float(np.abs(knobs[n]).max())
        rows.append(row)
    summary = {}
    for name in ("model", "teacher", "fallback"):
        picked = [r[name] for r in rows if name in r and r["max_abs_knob"] > 0]
        large = [r[name] for r in rows if name in r and r["max_abs_knob"] > 0.5]
        if picked:
            summary[name] = {k: float(np.mean([p[k] for p in picked])) for k in picked[0]}
            summary[name + "_large"] = {k: float(np.mean([p[k] for p in large])) for k in large[0]} if large else {}
    zero = [r["zero_knob_distance"] for r in rows if "zero_knob_distance" in r]
    summary["zero_knob_distance_max"] = float(max(zero)) if zero else None
    # what a do-nothing model scores: every turned knob stays at its base percentile
    summary["no_move_target_error"] = float(np.mean([
        np.abs(np.clip(calibration.percentile(teacher["d0"][0]) + rt.GAIN * np.asarray(r["knobs"]), 0, 1)
               - calibration.percentile(teacher["d0"][0]))[(np.abs(r["knobs"]) > 1e-6) & teacher["valid"][0].astype(bool)].mean()
        for r in rows if r["max_abs_knob"] > 0 and np.any((np.abs(r["knobs"]) > 1e-6) & teacher["valid"][0].astype(bool))]))
    report = {"program": str(program_path), "count": count, "summary": summary, "rows": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return summary


def _float32(value):
    """Shortest decimal that parses back to the same float32 (what the Standard tier runs)."""
    if isinstance(value, list):
        return [_float32(v) for v in value]
    if isinstance(value, dict):
        return {k: _float32(v) for k, v in value.items()}
    if isinstance(value, float):
        return float(repr(np.float32(value)).removeprefix("np.float32(").removesuffix(")"))
    return value


def install(program_path, model_path, evaluation_paths, destination_dir):
    """Write models/runtime/<sound id>.runtime.json: float32-compact weights, short provenance."""
    document = load_program(program_path)
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    training = model.get("training", {})
    summary = {"teacher": training.get("teacher"), "best_validation": training.get("best_validation"),
               "epochs_run": training.get("epochs_run"), "train_error": training.get("train_error"),
               "validation_error": training.get("validation_error"),
               "method": "training/amo/RUNTIME-DESIGN.md", "evaluation": {}}
    for path in evaluation_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        summary["evaluation"][Path(path).stem] = report.get("summary", report)
    model = {k: v for k, v in model.items() if k != "training"}
    for key in ("weights", "golden", "initial_state"):
        model[key] = _float32(model[key])
    model["training"] = summary
    out = Path(destination_dir) / f"{document['preset']['id']}.runtime.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, separators=(",", ":")) + "\n", encoding="utf-8")
    return {"written": str(out), "bytes": out.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calibrate"); p.add_argument("out", type=Path); p.add_argument("programs", type=Path, nargs="+")
    p.add_argument("--per-program", type=int, default=96)
    p = sub.add_parser("teach"); p.add_argument("program", type=Path); p.add_argument("calibration", type=Path)
    p.add_argument("out", type=Path); p.add_argument("--pool", type=int, default=1024)
    p = sub.add_parser("dataset"); p.add_argument("program", type=Path); p.add_argument("teacher", type=Path)
    p.add_argument("out", type=Path); p.add_argument("--sequences", type=int, default=2400)
    p = sub.add_parser("evaluate"); p.add_argument("program", type=Path); p.add_argument("calibration", type=Path)
    p.add_argument("teacher", type=Path); p.add_argument("model", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--max-turned", type=int, default=4)
    p = sub.add_parser("install"); p.add_argument("program", type=Path); p.add_argument("model", type=Path)
    p.add_argument("destination", type=Path); p.add_argument("--evaluation", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.command == "install":
        print(json.dumps(install(args.program, args.model, args.evaluation, args.destination), indent=1))
        return
    if args.command == "calibrate":
        result = calibrate(args.programs, args.out, per_program=args.per_program)
    elif args.command == "teach":
        result = teach(args.program, args.calibration, args.out, pool_size=args.pool)
    elif args.command == "dataset":
        result = dataset(args.program, args.teacher, args.out, sequences=args.sequences)
    else:
        result = evaluate(args.program, args.calibration, args.teacher, args.model, args.out, count=args.count,
                          max_turned=args.max_turned)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
