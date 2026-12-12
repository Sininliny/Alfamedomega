#!/usr/bin/env python3
"""Write self-contained Kaggle kernels for corpus generation and encoder training.

Each kernel embeds a compressed copy of the code it needs (the native tensor
library sources and training/amo), so no GitHub access or code dataset is
required on Kaggle. Run from the repository root:

    python training/amo/corpus/kaggle/make_kernels.py --user KAGGLE_USERNAME --out build/kaggle

This writes three folders, each a valid `kaggle kernels push -p DIR` target:

- ``generate``: CPU kernel, internet on. Builds libalfa_tensor_c, generates the
  corpus with ``--no-wav``, validates it and outputs ``corpus.tar``.
- ``train-a`` / ``train-b``: GPU kernels that train the corpus encoder and
  output ``run/`` (last.pt, best.pt, model.pt, metrics.jsonl, train.log). They
  alternate: each mounts the other's latest output and resumes from the newest
  ``last.pt``, so an interrupted or time-limited run continues where it stopped.
  ``kaggle_push.py`` sets the sources for each push.
- ``sensitivity``: CPU kernel, internet on (builds libalfa_tensor_c). Mounts the
  generate output and measures how audible each (family, coordinate) is
  (``sensitivity.py``); outputs ``sensitivity.npz``. With ``--perceptual`` the
  train kernels mount it and pass ``--perceptual-weights`` to the trainer.
- ``evaluate``: GPU kernel, internet on (builds libalfa_tensor_c). Scores the newest
  mounted ``run/model.pt`` on the test and validation splits and renders the
  predicted constructions of ``--resynth`` test examples per family.
"""

import argparse
import base64
import io
import json
import os
import shlex
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[4]
BUNDLE = ["CMakeLists.txt", "CMakePresets.json", "cmake", "src/dsp", "src/inference",
          "src/tensor", "training/amo"]
EXCLUDE = {"__pycache__", "reports"}
GENERATE_SLUG = "amo-corpus-generate"
TRAIN_SLUGS = ("amo-corpus-train-a", "amo-corpus-train-b")
EVALUATE_SLUG = "amo-corpus-evaluate"
SENSITIVITY_SLUG = "amo-corpus-sensitivity"
MIX_GENERATE_SLUG = "amo-mix-generate"
MIX_TRAIN_SLUGS = ("amo-mix-train-a", "amo-mix-train-b")
MIX_SMOKE_SLUG = "amo-mix-smoke"
MIX_EVALUATE_SLUG = "amo-mix-evaluate"
MIX_RESCORE_SLUG = "amo-mix-rescore"
MIX_STAGE2_SLUG = "amo-mix-stage2"
MIX_EXPORT_SLUG = "amo-mix-export"
PARTS_GENERATE_SLUGS = ("amo-parts-generate-a", "amo-parts-generate-b")
PARTS_TRAIN_SLUGS = ("amo-parts-train-a", "amo-parts-train-b")
PARTS_EVALUATE_SLUG = "amo-parts-evaluate"
PARTS_STAGE2_SLUG = "amo-parts-stage2"
SEP_GENERATE_SLUGS = ("amo-sep-generate-a", "amo-sep-generate-b", "amo-sep-generate-c", "amo-sep-generate-d")
SEP_TRAIN_SLUGS = ("amo-sep-train-a", "amo-sep-train-b")
SEP_EVALUATE_SLUG = "amo-sep-evaluate"
SEP_TRANSCRIBE_SLUG = "amo-sep-transcribe"
NOTES_MIX_SLUG = "amo-notes-mix"  # polyphonic mix transcriber (MIX-DESIGN.md §17)
SEP_TRANSCRIBE_ARGS = ["--transcriber", "--remix", "0", "--epochs", "30", "--loss-weights",
                       '{"kind": "orpit", "separation": 0, "residual": 0, "presence": 0}']


def bundle():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=9) as archive:
        for entry in BUNDLE:
            def keep(info):
                return None if set(Path(info.name).parts) & EXCLUDE else info
            archive.add(ROOT / entry, arcname=entry, filter=keep)
    return base64.b64encode(buffer.getvalue()).decode()


def commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", *BUNDLE], cwd=ROOT, text=True)
        return sha + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


BOOTSTRAP = r'''
import base64, io, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

SOURCE_COMMIT = {commit!r}
CODE = Path("/tmp/amo-src")


def run(command, **kwargs):
    print("$", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def unpack():
    if CODE.exists():
        shutil.rmtree(CODE)
    CODE.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as archive:
        archive.extractall(CODE)
    os.environ["AMO_SOURCE_COMMIT"] = SOURCE_COMMIT
    os.environ["PYTHONPATH"] = str(CODE) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONUNBUFFERED"] = "1"
    print(f"code {{SOURCE_COMMIT}} unpacked to {{CODE}}", flush=True)
'''

GENERATE = r'''
CANONICAL_PER_TYPE = {canonical_per_type}


def build_library():
    try:
        version = subprocess.check_output(["cmake", "--version"], text=True).split()[2]
        ok = tuple(map(int, version.split(".")[:2])) >= (3, 25)
    except (OSError, subprocess.CalledProcessError):
        ok = False
    if not ok or shutil.which("ninja") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "cmake>=3.25", "ninja"])
    build = Path("/tmp/amo-build")
    run(["cmake", "-S", CODE, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DALFA_BUILD_PLUGIN=OFF", "-DALFA_BUILD_TESTS=OFF", "-DCPM_SOURCE_CACHE=/tmp/cpm"])
    run(["cmake", "--build", build, "--target", "alfa_tensor_c", "--parallel", str(os.cpu_count())])
    library = build / "src/tensor/libalfa_tensor_c.so"
    os.environ["AMO_TENSOR_LIBRARY"] = str(library)
    return library


def main():
    began = time.time()
    unpack()
    build_library()
    corpus = Path("/tmp/corpus/corpus-v3")
    workers = os.cpu_count() or 4
    run([sys.executable, "-m", "training.amo.corpus.prepare", "build", corpus,
         "--canonical-per-type", CANONICAL_PER_TYPE, "--workers", workers, "--no-wav"], cwd=CODE)
    run([sys.executable, "-m", "training.amo.corpus.prepare", "validate", corpus], cwd=CODE)
    output = Path("/kaggle/working")
    with tarfile.open(output / "corpus.tar", "w") as archive:
        archive.add(corpus, arcname="corpus-v3")
    for name in ("report.json", "verification.json"):
        shutil.copy(corpus / name, output / name)
    size = (output / "corpus.tar").stat().st_size / 2**30
    print(f"corpus.tar {{size:.2f}} GiB written in {{(time.time() - began) / 60:.1f}} min", flush=True)


main()
'''

TRAIN = r'''
TRAIN_ARGS = {train_args!r}
PERCEPTUAL = {perceptual!r}


def find_corpus():
    for archive in sorted(Path("/kaggle/input").rglob("corpus.tar")):
        target = Path("/tmp/corpus")
        if not (target / "corpus-v3" / "shards.json").exists():
            target.mkdir(parents=True, exist_ok=True)
            print(f"extracting {{archive}}", flush=True)
            with tarfile.open(archive) as stream:
                stream.extractall(target)
        return target / "corpus-v3"
    raise SystemExit("corpus.tar not found under /kaggle/input: add the amo-corpus-generate output")


def main():
    unpack()
    corpus = find_corpus()
    run(["nvidia-smi"])
    output = Path("/kaggle/working/run")
    extra = []
    if PERCEPTUAL:
        found = sorted(Path("/kaggle/input").rglob("sensitivity.npz"))
        if not found:
            raise SystemExit("sensitivity.npz not found under /kaggle/input: add the amo-corpus-sensitivity output")
        extra = ["--perceptual-weights", found[0]]
    command = [sys.executable, "-m", "training.amo.corpus.train", corpus, output,
               "--resume", "auto", "--resume-search", "/kaggle/input", *extra, *TRAIN_ARGS]
    print("$", " ".join(map(str, command)), flush=True)
    code = subprocess.run(list(map(str, command)), cwd=CODE).returncode
    # Exit code 2 = stopped by the time budget with last.pt saved: a normal partial run.
    print({{0: "training finished; run/model.pt exported",
           2: "stopped early with run/last.pt saved; push the other train kernel to continue"}}
          .get(code, f"training failed with exit code {{code}}"), flush=True)
    if code not in (0, 2):
        raise SystemExit(code)


main()
'''

SENSITIVITY = r'''
def main():
    unpack()
    corpus = find_corpus()
    build_library()
    run([sys.executable, "-m", "training.amo.corpus.sensitivity", corpus, "/kaggle/working/sensitivity.npz",
         "--per-type", SENSITIVITY_PER_TYPE, "--workers", os.cpu_count() or 4], cwd=CODE)


main()
'''

EVALUATE = r'''
def main():
    unpack()
    corpus = find_corpus()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit("run/model.pt not found under /kaggle/input: add a finished train kernel output")
    build_library()
    output = Path("/kaggle/working")
    run([sys.executable, "-m", "training.amo.corpus.evaluate", corpus, models[-1], "--split", "test",
         "--resynth", RESYNTH, "--listen", LISTEN, "--listen-dir", output / "listen",
         "--out", output / "evaluation-test.json"], cwd=CODE)
    run([sys.executable, "-m", "training.amo.corpus.evaluate", corpus, models[-1], "--split", "validation",
         "--out", output / "evaluation-validation.json"], cwd=CODE)


main()
'''


MIX_FIND = r'''
def find_mix_corpus():
    target = Path("/tmp/mix")
    if (target / "mix-corpus" / "report.json").exists():
        return target / "mix-corpus"
    archives = sorted(Path("/kaggle/input").rglob("mix-corpus.tar"))
    for archive in archives:  # parts built with --first merge: disjoint shards/ folders
        target.mkdir(parents=True, exist_ok=True)
        print(f"extracting {{archive}}", flush=True)
        with tarfile.open(archive) as stream:
            stream.extractall(target)
    if archives:
        return target / "mix-corpus"
    raise SystemExit("mix-corpus.tar not found under /kaggle/input: add the amo-mix-generate output")
'''

MIX_GENERATE = r'''
def main():
    began = time.time()
    unpack()
    build_library()
    corpus = Path("/tmp/mix/mix-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_SCENES,
         "--per-shard", 250, "--workers", os.cpu_count() or 4, *MIX_GENERATE_ARGS], cwd=CODE)
    output = Path("/kaggle/working")
    with tarfile.open(output / "mix-corpus.tar", "w") as archive:
        archive.add(corpus, arcname="mix-corpus")
    shutil.copy(corpus / "report.json", output / "report.json")
    print(f"mix-corpus.tar {{(output / 'mix-corpus.tar').stat().st_size / 2**30:.2f}} GiB "
          f"in {{(time.time() - began) / 60:.1f}} min", flush=True)


main()
'''

MIX_TRAIN = r'''
def main():
    unpack()
    corpus = find_mix_corpus()
    run(["nvidia-smi"])
    command = [sys.executable, "-m", "training.amo.corpus.mixtrain", "train", corpus, "/kaggle/working/run",
               "--resume", "auto", "--resume-search", "/kaggle/input", "--workers", os.cpu_count() or 2,
               *MIX_TRAIN_ARGS]
    print("$", " ".join(map(str, command)), flush=True)
    code = subprocess.run(list(map(str, command)), cwd=CODE).returncode
    print({{0: "training finished; run/model.pt exported",
           2: "stopped early with run/last.pt saved; push the other mix train kernel to continue"}}
          .get(code, f"training failed with exit code {{code}}"), flush=True)
    if code not in (0, 2):
        raise SystemExit(code)


main()
'''

MIX_SMOKE = r'''
def main():
    # End-to-end check on a tiny corpus: generate -> train -> resume -> evaluate (resynthesis).
    unpack()
    build_library()
    corpus = Path("/tmp/mix/mix-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_SCENES,
         "--per-shard", 64, "--workers", os.cpu_count() or 4], cwd=CODE)
    run(["nvidia-smi"])
    output = Path("/kaggle/working/run")
    common = [sys.executable, "-m", "training.amo.corpus.mixtrain", "train", corpus, output,
              "--workers", 2, "--log-every", 10, "--batch-size", 16, "--warmup", 50]
    run(common + ["--epochs", 2])
    run(common + ["--epochs", 3])  # resumes from last.pt
    run([sys.executable, "-m", "training.amo.corpus.mixtrain", "evaluate", corpus, output / "model.pt",
         "--split", "validation", "--resynth", 16, "--listen", 2, "--listen-dir", "/kaggle/working/listen",
         "--out", "/kaggle/working/mix-evaluation.json"], cwd=CODE)


main()
'''


MIX_RESCORE = r'''
def main():
    # CPU: candidate rescoring + lambda grid search on the rebuilt eval corpus (MIX-DESIGN.md §11).
    unpack()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime) \
        or sorted(Path("/kaggle/input").rglob("run/best.pt"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit("run/model.pt or best.pt not found under /kaggle/input: add an amo-mix-train output")
    build_library()
    corpus = Path("/tmp/mix/eval-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_EVAL_SCENES,
         "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    output = Path("/kaggle/working")
    run([sys.executable, "-m", "training.amo.corpus.mixinfer", "tune", corpus, models[-1], "--tune-scenes",
         MIX_RESCORE_SCENES, "--test-scenes", MIX_RESCORE_SCENES, "--workers", os.cpu_count() or 4,
         "--out", output / "mix-rescore.json"], cwd=CODE)


main()
'''

MIX_EXPORT = r'''
def main():
    # CPU: end-to-end export check (MIX-DESIGN.md §15) on held-out scenes, one of them 16 s long.
    unpack()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime)
    models = [p for p in models if "mix" in str(p)] or models
    if not models:
        raise SystemExit("run/model.pt not found under /kaggle/input: add an amo-mix-train output")
    print("model", models[-1], flush=True)
    build_library()
    sys.path.insert(0, str(CODE))
    import copy, json
    from training.amo.corpus import mixscene, prepare
    inputs = Path("/tmp/export-inputs")
    inputs.mkdir(parents=True, exist_ok=True)
    picked, index = [], 0
    while len(picked) < MIX_EXPORT_SCENES:
        index += 1
        if mixscene.split_of(index) != "test":
            continue
        scene = mixscene.build_scene(mixscene.SEED, index)
        scene = scene[0] if isinstance(scene, tuple) else scene
        if scene is None:
            continue
        echo = any(i["note_echo"] for i in scene["instruments"])
        if len(picked) == 1 and not echo:  # the second scene has a pitched note echo
            continue
        picked.append((index, scene))
    long = copy.deepcopy(picked[0][1])  # 2 x the first scene: same instruments over 16 s (window linking)
    shift = long["seconds"]
    long["seconds"] = 2 * shift
    for inst in long["instruments"]:
        inst["notes"] = inst["notes"] + [[n[0] + shift, *n[1:]] for n in inst["notes"]]
    picked.append((f"{{picked[0][0]}}x2", long))
    rescore = Path("/tmp/export-inputs/rescore.json")
    rescore.write_text(json.dumps({{"lambda": MIX_EXPORT_LAMBDA}}))
    summary = []
    for index, scene in picked:
        name = f"scene-{{index}}"
        _, mix, _ = mixscene.render_scene(scene)
        wav = inputs / f"{{name}}.wav"
        prepare.write_wav(wav, mix, mixscene.SAMPLE_RATE)
        truth = {{"instruments": len(scene["instruments"]), "seconds": scene["seconds"],
                 "echo": [i["note_echo"] is not None for i in scene["instruments"]],
                 "families": [[l["family"] for l in i["layers"]] for i in scene["instruments"]],
                 "notes": [len(i["notes"]) for i in scene["instruments"]], "bus": [f["type"] for f in scene["bus_fx"]]}}
        out = Path("/kaggle/working/export") / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "truth.json").write_text(json.dumps(truth, indent=1))
        for label, extra in (("auto", []), ("auto-rescored", ["--rescore", rescore]),
                             ("fixed", ["--count", truth["instruments"]])):
            target = out / label
            try:
                run([sys.executable, "-m", "training.amo.corpus.mixexport", models[-1], wav, "--out", target,
                     "--preview", *extra], cwd=CODE)
            except subprocess.CalledProcessError as error:
                print("export failed:", error, flush=True)
            report = json.loads((target / "report.json").read_text()) if (target / "report.json").exists() else {{}}
            summary.append({{"scene": name, "mode": label, "true_K": truth["instruments"],
                            "K": len(report.get("instruments", [])),
                            "distance": report.get("preview", {{}}).get("distance"),
                            "echo": [bool(e["note_echo"]) for e in report.get("instruments", [])],
                            "errors": [e.get("error") for e in report.get("instruments", []) if e.get("error")]}})
            print("SUMMARY", json.dumps(summary[-1]), flush=True)
    Path("/kaggle/working/export-summary.json").write_text(json.dumps(summary, indent=1))


main()
'''

MIX_STAGE2 = r'''
def main():
    # CPU: two-stage decomposition (MIX-DESIGN.md §12): mix model + corpus encoder (run 3).
    unpack()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime)
    mix = [p for p in models if "mix" in str(p)]
    encoder = [p for p in models if "corpus" in str(p)]
    if not mix or not encoder:
        raise SystemExit(f"need an amo-mix-train and an amo-corpus-train output, found {{models}}")
    build_library()
    corpus = Path("/tmp/mix/eval-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_EVAL_SCENES,
         "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    run([sys.executable, "-m", "training.amo.corpus.mixstage2", "evaluate", corpus, mix[-1], encoder[-1],
         "--split", "test", "--scenes", MIX_STAGE2_SCENES, "--workers", os.cpu_count() or 4,
         "--out", Path("/kaggle/working") / "mix-stage2.json"], cwd=CODE)


main()
'''

MIX_EVALUATE = r'''
def main():
    # CPU: rebuilds the first scenes of the corpus (deterministic), scores the newest mounted model.
    unpack()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime) \
        or sorted(Path("/kaggle/input").rglob("run/best.pt"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise SystemExit("run/model.pt or best.pt not found under /kaggle/input: add an amo-mix-train output")
    build_library()
    corpus = Path("/tmp/mix/eval-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_EVAL_SCENES,
         "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    output = Path("/kaggle/working")
    run([sys.executable, "-m", "training.amo.corpus.mixtrain", "evaluate", corpus, models[-1], "--split",
         "validation", "--resynth", MIX_EVAL_RESYNTH, "--listen", 6, "--listen-dir", output / "listen",
         "--out", output / "mix-evaluation.json"], cwd=CODE)


main()
'''

PARTS_GENERATE = r'''
def main():
    # CPU: part-encoder samples (MIX-DESIGN.md §13) of scenes PARTS_FIRST..PARTS_FIRST+PARTS_SCENES-1,
    # written straight to the output (no tar) so the train kernel reads them from its read-only input.
    began = time.time()
    unpack()
    build_library()
    output = Path("/kaggle/working/parts")
    run([sys.executable, "-m", "training.amo.corpus.mixparts", "build", output, "--first", PARTS_FIRST,
         "--scenes", PARTS_SCENES, "--per-shard", 200, "--workers", os.cpu_count() or 4], cwd=CODE)
    # Smoke-test the model code on a few parts (torch is in the Kaggle image); never fails the job.
    smoke = subprocess.run(list(map(str, [sys.executable, "-m", "training.amo.corpus.mixparts", "train", "/tmp/parts-smoke",
                            "--corpus", output, "--epochs", 1, "--batch-size", 8, "--max-parts", 64,
                            "--workers", 0, "--log-every", 2, "--resume", "none"])), cwd=CODE).returncode
    print(f"model smoke test exit code {{smoke}}", flush=True)
    size = sum(f.stat().st_size for f in output.rglob("*") if f.is_file()) / 2**30
    print(f"parts {{size:.2f}} GiB in {{(time.time() - began) / 60:.1f}} min", flush=True)


main()
'''

PARTS_TRAIN = r'''
def main():
    unpack()
    roots = sorted({{p.parents[2] for p in Path("/kaggle/input").rglob("parts/shards/*/complete.json")}})
    if not roots:
        raise SystemExit("no parts/shards under /kaggle/input: add the amo-parts-generate outputs")
    run(["nvidia-smi"])
    command = [sys.executable, "-m", "training.amo.corpus.mixparts", "train", "/kaggle/working/run",
               "--corpus", *roots, "--resume", "auto", "--resume-search", "/kaggle/input",
               "--workers", os.cpu_count() or 2, *PARTS_TRAIN_ARGS]
    print("$", " ".join(map(str, command)), flush=True)
    code = subprocess.run(list(map(str, command)), cwd=CODE).returncode
    print({{0: "training finished; run/model.pt exported",
           2: "stopped early with run/last.pt saved; push the other parts train kernel to continue"}}
          .get(code, f"training failed with exit code {{code}}"), flush=True)
    if code not in (0, 2):
        raise SystemExit(code)


main()
'''

PARTS_EVALUATE = r'''
def main():
    # CPU: family accuracy and part resynthesis distance on the test split (clean vs masked input).
    unpack()
    models = sorted(Path("/kaggle/input").rglob("run/model.pt"), key=lambda p: p.stat().st_mtime) \
        or sorted(Path("/kaggle/input").rglob("run/best.pt"), key=lambda p: p.stat().st_mtime)
    roots = sorted({{p.parents[2] for p in Path("/kaggle/input").rglob("parts/shards/*/complete.json")}})
    if not models or not roots:
        raise SystemExit(f"need an amo-parts-train output and the parts corpus, found {{models}} {{roots}}")
    build_library()
    run([sys.executable, "-m", "training.amo.corpus.mixparts", "evaluate", models[-1], "--corpus", *roots,
         "--parts", PARTS_EVAL_PARTS, "--out", Path("/kaggle/working") / "parts-evaluation.json"], cwd=CODE)


main()
'''

PARTS_STAGE2 = r'''
def main():
    # CPU: two-stage decomposition with the part encoder (MIX-DESIGN.md §13) in place of run 3.
    unpack()
    found = lambda name: sorted((p for p in Path("/kaggle/input").rglob("run/*.pt") if name in str(p)
                                 and p.name in ("model.pt", "best.pt")), key=lambda p: (p.name != "model.pt",
                                                                                         -p.stat().st_mtime))
    mix, parts = found("mix-train"), found("parts-train")
    if not mix or not parts:
        raise SystemExit(f"need an amo-mix-train and an amo-parts-train output, found {{mix}} {{parts}}")
    build_library()
    corpus = Path("/tmp/mix/eval-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_EVAL_SCENES,
         "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    run([sys.executable, "-m", "training.amo.corpus.mixstage2", "evaluate", corpus, mix[0], "none",
         "--parts-encoder", parts[0], "--split", "test", "--scenes", MIX_STAGE2_SCENES,
         "--workers", os.cpu_count() or 4, "--out", Path("/kaggle/working") / "parts-stage2.json"], cwd=CODE)


main()
'''

SEP_GENERATE = r'''
def main():
    # CPU: separation-network windows (MIX-DESIGN.md §14) of scenes SEP_FIRST..SEP_FIRST+SEP_SCENES-1.
    began = time.time()
    unpack()
    build_library()
    output = Path("/kaggle/working/sep")
    run([sys.executable, "-m", "training.amo.corpus.mixsep", "build", output, "--first", SEP_FIRST,
         "--scenes", SEP_SCENES, "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    # Smoke-test the model code on a few windows (torch is in the Kaggle image); never fails the job.
    smoke = subprocess.run(list(map(str, [sys.executable, "-m", "training.amo.corpus.mixsep", "train", "/tmp/sep-smoke",
                                          "--corpus", output, "--epochs", 1, "--batch-size", 2, "--max-scenes", 8,
                                          "--workers", 0, "--log-every", 1, "--resume", "none"])), cwd=CODE).returncode
    print(f"model smoke test exit code {{smoke}}", flush=True)
    size = sum(f.stat().st_size for f in output.rglob("*") if f.is_file()) / 2**30
    print(f"sep {{size:.2f}} GiB in {{(time.time() - began) / 60:.1f}} min", flush=True)


main()
'''

SEP_TRAIN = r'''
def main():
    unpack()
    roots = sorted({{p.parents[2] for p in Path("/kaggle/input").rglob("sep/shards/*/complete.json")}})
    if not roots:
        raise SystemExit("no sep/shards under /kaggle/input: add the amo-sep-generate outputs")
    run(["nvidia-smi"])
    start = ["--resume-search", "/kaggle/input"]
    if SEP_INIT:  # a new run from the other slot's model (mounted): no resume search across slots
        init = sorted(p for p in Path("/kaggle/input").rglob("run/model.pt") if "sep-train" in str(p))
        if not init:
            raise SystemExit("SEP_INIT is set but no sep-train run/model.pt is mounted")
        start = ["--init", init[0]]
    command = [sys.executable, "-m", "training.amo.corpus.mixsep", "train", "/kaggle/working/run",
               "--corpus", *roots, "--resume", "auto", *start,
               "--workers", os.cpu_count() or 2, *SEP_TRAIN_ARGS]
    print("$", " ".join(map(str, command)), flush=True)
    code = subprocess.run(list(map(str, command)), cwd=CODE).returncode
    print({{0: "training finished; run/model.pt exported",
           2: "stopped early with run/last.pt saved; push the other sep train kernel to continue"}}
          .get(code, f"training failed with exit code {{code}}"), flush=True)
    if code not in (0, 2):
        raise SystemExit(code)


main()
'''

NOTES_TRAIN = r'''
def main():
    # GPU: note transcriber for separated tracks (MIX-DESIGN.md §16), then its test-window evaluation.
    unpack()
    roots = sorted({{p.parents[2] for p in Path("/kaggle/input").rglob("sep/shards/*/complete.json")}})
    if not roots:
        raise SystemExit("no sep/shards under /kaggle/input: add the amo-sep-generate outputs")
    run(["nvidia-smi"])
    command = [sys.executable, "-m", "training.amo.corpus.mixnotes", "train", "/kaggle/working/run",
               "--corpus", *roots, "--resume", "auto", "--resume-search", "/kaggle/input",
               "--workers", os.cpu_count() or 2, *NOTES_TRAIN_ARGS]
    print("$", " ".join(map(str, command)), flush=True)
    code = subprocess.run(list(map(str, command)), cwd=CODE).returncode
    if code not in (0, 2):
        raise SystemExit(f"training failed with exit code {{code}}")
    run([sys.executable, "-m", "training.amo.corpus.mixnotes", "evaluate", "/kaggle/working/run/model.pt",
         "--corpus", *roots, "--out", "/kaggle/working/transcriber-evaluation.json"], cwd=CODE)


main()
'''

SEP_EVALUATE = r'''
def main():
    # CPU: separation network on the test windows, then the two-stage pipeline with it (MIX-DESIGN.md §14).
    unpack()
    found = lambda name: sorted((p for p in Path("/kaggle/input").rglob("run/*.pt") if name in str(p)
                                 and p.name in ("model.pt", "best.pt")), key=lambda p: (p.name != "model.pt",
                                                                                         -p.stat().st_mtime))
    sep, mix, parts = found("sep-train"), found("mix-train"), found("parts-train")
    trans = found("sep-transcribe")
    with_notes = ["--transcriber", trans[0]] if trans else []
    poly = found("notes-mix")
    with_notes += ["--mix-transcriber", poly[0]] if poly else []
    roots = sorted({{p.parents[2] for p in Path("/kaggle/input").rglob("sep/shards/*/complete.json")}})
    if not sep or not roots:
        raise SystemExit(f"need an amo-sep-train output and the sep corpus, found {{sep}} {{roots}}")
    output = Path("/kaggle/working")
    stop = ["--stop", SEP_EVAL_STOP] if SEP_EVAL_STOP else []
    if SEP_EVAL_SWEEP:  # stop-rule sweep only
        run([sys.executable, "-m", "training.amo.corpus.mixsep", "evaluate", sep[0], "--corpus", *roots,
             "--scenes", SEP_EVAL_SCENES, "--out", output / "stop-sweep.json", "--sweep", *SEP_EVAL_SWEEP], cwd=CODE)
        return
    run([sys.executable, "-m", "training.amo.corpus.mixsep", "evaluate", sep[0], "--corpus", *roots,
         "--scenes", SEP_EVAL_SCENES, "--out", output / "separator-evaluation.json", *with_notes, *stop], cwd=CODE)
    if not SEP_EVAL_STAGE2 or not mix or not parts:
        print("two-stage evaluation off or no mix model / part encoder mounted: skipping it", flush=True)
        return
    build_library()
    corpus = Path("/tmp/mix/eval-corpus")
    run([sys.executable, "-m", "training.amo.corpus.mixscene", "build", corpus, "--scenes", MIX_EVAL_SCENES,
         "--per-shard", 100, "--workers", os.cpu_count() or 4], cwd=CODE)
    run([sys.executable, "-m", "training.amo.corpus.mixstage2", "evaluate", corpus, mix[0], "none",
         "--parts-encoder", parts[0], "--separator", sep[0], "--split", "test", "--scenes", MIX_STAGE2_SCENES,
         "--workers", os.cpu_count() or 4, "--out", output / "sep-stage2.json", *with_notes,
         *(["--sep-stop", SEP_EVAL_STOP] if SEP_EVAL_STOP else [])], cwd=CODE)


main()
'''


def write_kernel(directory, slug, title, user, source, *, gpu, internet, kernel_sources=()):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "kernel.py").write_text(source, encoding="utf-8")
    metadata = {
        "id": f"{user}/{slug}", "title": title, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": internet, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": list(kernel_sources), "model_sources": [],
    }
    if gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    (directory / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="Kaggle username (owner of the kernels)")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kaggle")
    parser.add_argument("--canonical-per-type", type=int, default=512)
    parser.add_argument("--time-budget-hours", type=float, default=11.0,
                        help="stop and save before Kaggle's 12 h session limit")
    parser.add_argument("--resynth", type=int, default=256,
                        help="evaluate kernel: render predictions for N test examples per family")
    parser.add_argument("--listen", type=int, default=2,
                        help="evaluate kernel: listening WAVs (target/predicted/centre) per family")
    parser.add_argument("--perceptual", action="store_true",
                        help="train kernels mount amo-corpus-sensitivity and weight the value loss by audibility")
    parser.add_argument("--sensitivity-per-type", type=int, default=64,
                        help="sensitivity kernel: training instances probed per family")
    parser.add_argument("--mix", action="store_true",
                        help="also write the mix-decomposition kernels (mix-generate, mix-train-a/b, mix-smoke); "
                             "extra arguments after -- then go to mixtrain.py train")
    parser.add_argument("--mix-scenes", type=int, default=100000)
    parser.add_argument("--mix-smoke-scenes", type=int, default=384)
    parser.add_argument("--mix-eval-scenes", type=int, default=2000,
                        help="mix-evaluate: rebuild scenes 0..N-1 and score their validation split")
    parser.add_argument("--mix-eval-resynth", type=int, default=128)
    parser.add_argument("--mix-stage2-scenes", type=int, default=96)
    parser.add_argument("--mix-export-scenes", type=int, default=4,
                        help="mix-export: held-out scenes exported end to end (plus one 16 s scene)")
    parser.add_argument("--mix-export-lambda", default='{"instrument": 0.01, "note": 0.0005, "fx": 0.0}',
                        help="mix-export: rescoring λ (mixinfer tune output of run 2)")
    parser.add_argument("--mix-rescore-scenes", type=int, default=200,
                        help="mix-rescore: validation scenes to tune the lambdas on, and as many test scenes")
    parser.add_argument("--mix-generate-args", default="",
                        help="extra mixscene build arguments as one string, e.g. '--count-weights 1' (stage S1)")
    parser.add_argument("--parts", action="store_true",
                        help="also write the part-encoder kernels (MIX-DESIGN.md §13)")
    parser.add_argument("--parts-first", type=int, default=200000)
    parser.add_argument("--parts-scenes", type=int, default=20000, help="scenes per generate kernel")
    parser.add_argument("--parts-eval-parts", type=int, default=600)
    parser.add_argument("--sep", action="store_true",
                        help="also write the separation-network kernels (MIX-DESIGN.md §14)")
    parser.add_argument("--sep-first", type=int, default=300000)
    parser.add_argument("--sep-scenes", type=int, default=10000, help="scenes per generate kernel")
    parser.add_argument("--sep-eval-scenes", type=int, default=300)
    parser.add_argument("--sep-skip-stage2", action="store_true", help="separator metrics only")
    parser.add_argument("--sep-eval-slot", type=int, default=0, help="sep train slot the evaluation mounts (0=a, 1=b)")
    parser.add_argument("--sep-generate-parts", type=int, default=2, choices=(2, 3, 4),
                        help="separation corpus parts (amo-sep-generate-a..d, --sep-scenes scenes each)")
    parser.add_argument("--sep-stop", default="", help="sep-evaluate stop rule THRESHOLD:QUIET_DB")
    parser.add_argument("--sep-sweep", default="",
                        help="sep-evaluate only sweeps these stop rules, e.g. '0.5:-24 0.8:-24 0.9:-18'")
    parser.add_argument("--sep-init-from", type=int, choices=(0, 1),
                        help="the other sep train slot starts a new run from this slot's model.pt (0=a, 1=b)")
    parser.add_argument("--notes-args", default="--epochs 40",
                        help="mixnotes train arguments for amo-sep-transcribe, as one string")
    parser.add_argument("--mix-notes-args", default="--epochs 40 --patience 10",
                        help="mixnotes train arguments for amo-notes-mix (--mix is added), as one string")
    parser.add_argument("--sep-mix-transcriber", action="store_true",
                        help="the evaluation also mounts amo-notes-mix (query separators, §17)")
    parser.add_argument("--sep-transcriber", action="store_true", help="the evaluation also mounts amo-sep-transcribe")
    parser.add_argument("train_args", nargs=argparse.REMAINDER,
                        help="extra arguments for training.amo.corpus.train after --, e.g. -- --epochs 150")
    args = parser.parse_args()
    if "@" in args.user:
        parser.error("--user is the Kaggle handle shown in kaggle.com/<handle>, not the account e-mail")
    extra = [a for a in args.train_args if a != "--"]
    header = "BUNDLE = " + repr(bundle()) + "\n"
    common = BOOTSTRAP.format(commit=commit())
    write_kernel(args.out / "generate", GENERATE_SLUG, "AMO corpus generate", args.user,
                 header + common + GENERATE.format(canonical_per_type=args.canonical_per_type),
                 gpu=False, internet=True)
    train_args = ["--time-budget-hours", str(args.time_budget_hours), *extra]
    train_sources = [f"{args.user}/{GENERATE_SLUG}"]
    if args.perceptual:
        train_sources.append(f"{args.user}/{SENSITIVITY_SLUG}")
    for slug in TRAIN_SLUGS:
        write_kernel(args.out / f"train-{slug[-1]}", slug,
                     "AMO corpus train " + slug[-1].upper(), args.user,
                     header + common + TRAIN.format(train_args=train_args, perceptual=args.perceptual),
                     gpu=True, internet=False, kernel_sources=train_sources)
    # Evaluates the newest run/model.pt among the mounted train outputs; kaggle_push.py
    # `evaluate` mounts the train kernel that ran last.
    find_corpus = TRAIN[TRAIN.index("def find_corpus"):TRAIN.index("def main")]
    build_library = GENERATE[GENERATE.index("def build_library"):GENERATE.index("def main")]
    write_kernel(args.out / "sensitivity", SENSITIVITY_SLUG, "AMO corpus sensitivity", args.user,
                 header + common + f"SENSITIVITY_PER_TYPE = {args.sensitivity_per_type}\n"
                 + (find_corpus + build_library + SENSITIVITY).format(), gpu=False, internet=True,
                 kernel_sources=[f"{args.user}/{GENERATE_SLUG}"])
    write_kernel(args.out / "evaluate", EVALUATE_SLUG, "AMO corpus evaluate", args.user,
                 header + common + f"RESYNTH = {args.resynth}\nLISTEN = {args.listen}\n"
                 + (find_corpus + build_library + EVALUATE).format(), gpu=True, internet=True,
                 kernel_sources=[f"{args.user}/{GENERATE_SLUG}"])
    if args.mix:
        mix_common = header + common + f"MIX_SCENES = {args.mix_scenes}\n"
        write_kernel(args.out / "mix-generate", MIX_GENERATE_SLUG, "AMO mix generate", args.user,
                     mix_common + f"MIX_GENERATE_ARGS = {shlex.split(args.mix_generate_args)!r}\n"
                     + (build_library + MIX_GENERATE).format(), gpu=False, internet=True)
        mix_train_args = ["--time-budget-hours", str(args.time_budget_hours), *extra]
        for slug in MIX_TRAIN_SLUGS:
            write_kernel(args.out / f"mix-train-{slug[-1]}", slug, "AMO mix train " + slug[-1].upper(), args.user,
                         mix_common + f"MIX_TRAIN_ARGS = {mix_train_args!r}\n" + (MIX_FIND + MIX_TRAIN).format(),
                         gpu=True, internet=False, kernel_sources=[f"{args.user}/{MIX_GENERATE_SLUG}"])
        write_kernel(args.out / "mix-evaluate", MIX_EVALUATE_SLUG, "AMO mix evaluate", args.user,
                     header + common + f"MIX_EVAL_SCENES = {args.mix_eval_scenes}\nMIX_EVAL_RESYNTH = "
                     f"{args.mix_eval_resynth}\n" + (build_library + MIX_EVALUATE).format(), gpu=False,
                     internet=True, kernel_sources=[f"{args.user}/{MIX_TRAIN_SLUGS[0]}"])
        write_kernel(args.out / "mix-rescore", MIX_RESCORE_SLUG, "AMO mix rescore", args.user,
                     header + common + f"MIX_EVAL_SCENES = {args.mix_eval_scenes}\nMIX_RESCORE_SCENES = "
                     f"{args.mix_rescore_scenes}\n" + (build_library + MIX_RESCORE).format(), gpu=False,
                     internet=True, kernel_sources=[f"{args.user}/{MIX_TRAIN_SLUGS[0]}"])
        write_kernel(args.out / "mix-stage2", MIX_STAGE2_SLUG, "AMO mix stage2", args.user,
                     header + common + f"MIX_EVAL_SCENES = {args.mix_eval_scenes}\nMIX_STAGE2_SCENES = "
                     f"{args.mix_stage2_scenes}\n" + (build_library + MIX_STAGE2).format(), gpu=False,
                     internet=True, kernel_sources=[f"{args.user}/{MIX_TRAIN_SLUGS[0]}", f"{args.user}/{TRAIN_SLUGS[0]}"])
        write_kernel(args.out / "mix-export", MIX_EXPORT_SLUG, "AMO mix export", args.user,
                     header + common + f"MIX_EXPORT_SCENES = {args.mix_export_scenes}\nMIX_EXPORT_LAMBDA = "
                     f"{json.loads(args.mix_export_lambda)!r}\n" + (build_library + MIX_EXPORT).format(),
                     gpu=False, internet=True, kernel_sources=[f"{args.user}/{MIX_TRAIN_SLUGS[0]}"])
        write_kernel(args.out / "mix-smoke", MIX_SMOKE_SLUG, "AMO mix smoke", args.user,
                     header + common + f"MIX_SCENES = {args.mix_smoke_scenes}\n"
                     + (build_library + MIX_SMOKE).format(), gpu=True, internet=True)
    if args.parts:
        for i, slug in enumerate(PARTS_GENERATE_SLUGS):
            write_kernel(args.out / f"parts-generate-{slug[-1]}", slug, "AMO parts generate " + slug[-1].upper(),
                         args.user, header + common + f"PARTS_FIRST = {args.parts_first + i * args.parts_scenes}\n"
                         f"PARTS_SCENES = {args.parts_scenes}\n" + (build_library + PARTS_GENERATE).format(),
                         gpu=False, internet=True)
        generated = [f"{args.user}/{slug}" for slug in PARTS_GENERATE_SLUGS]
        parts_train_args = ["--time-budget-hours", str(args.time_budget_hours), *extra]
        for slug in PARTS_TRAIN_SLUGS:
            write_kernel(args.out / f"parts-train-{slug[-1]}", slug, "AMO parts train " + slug[-1].upper(),
                         args.user, header + common + f"PARTS_TRAIN_ARGS = {parts_train_args!r}\n"
                         + PARTS_TRAIN.format(), gpu=True, internet=False, kernel_sources=generated)
        write_kernel(args.out / "parts-evaluate", PARTS_EVALUATE_SLUG, "AMO parts evaluate", args.user,
                     header + common + f"PARTS_EVAL_PARTS = {args.parts_eval_parts}\n"
                     + (build_library + PARTS_EVALUATE).format(), gpu=False, internet=True,
                     kernel_sources=[*generated, f"{args.user}/{PARTS_TRAIN_SLUGS[0]}"])
        write_kernel(args.out / "parts-stage2", PARTS_STAGE2_SLUG, "AMO parts stage2", args.user,
                     header + common + f"MIX_EVAL_SCENES = {args.mix_eval_scenes}\nMIX_STAGE2_SCENES = "
                     f"{args.mix_stage2_scenes}\n" + (build_library + PARTS_STAGE2).format(), gpu=False,
                     internet=True, kernel_sources=[f"{args.user}/{MIX_TRAIN_SLUGS[0]}", f"{args.user}/{PARTS_TRAIN_SLUGS[0]}"])
    if args.sep:
        for i, slug in enumerate(SEP_GENERATE_SLUGS[:args.sep_generate_parts]):
            write_kernel(args.out / f"sep-generate-{slug[-1]}", slug, "AMO sep generate " + slug[-1].upper(),
                         args.user, header + common + f"SEP_FIRST = {args.sep_first + i * args.sep_scenes}\n"
                         f"SEP_SCENES = {args.sep_scenes}\n" + (build_library + SEP_GENERATE).format(),
                         gpu=False, internet=True)
        sep_generated = [f"{args.user}/{slug}" for slug in SEP_GENERATE_SLUGS[:args.sep_generate_parts]]
        sep_train_args = ["--time-budget-hours", str(args.time_budget_hours), *extra]
        for i, slug in enumerate(SEP_TRAIN_SLUGS):
            init = args.sep_init_from is not None and args.sep_init_from != i
            write_kernel(args.out / f"sep-train-{slug[-1]}", slug, "AMO sep train " + slug[-1].upper(),
                         args.user, header + common + f"SEP_TRAIN_ARGS = {sep_train_args!r}\n"
                         f"SEP_INIT = {init}\n" + SEP_TRAIN.format(), gpu=True, internet=False,
                         kernel_sources=[*sep_generated, *([f"{args.user}/{SEP_TRAIN_SLUGS[args.sep_init_from]}"]
                                                           if init else [])])
        transcribe_args = ["--time-budget-hours", str(args.time_budget_hours), *shlex.split(args.notes_args)]
        write_kernel(args.out / "sep-transcribe", SEP_TRANSCRIBE_SLUG, "AMO sep transcribe", args.user,
                     header + common + f"NOTES_TRAIN_ARGS = {transcribe_args!r}\n" + NOTES_TRAIN.format(),
                     gpu=True, internet=False, kernel_sources=sep_generated)
        mix_notes_args = ["--time-budget-hours", str(args.time_budget_hours), "--mix",
                          *shlex.split(args.mix_notes_args)]
        write_kernel(args.out / "notes-mix", NOTES_MIX_SLUG, "AMO notes mix", args.user,
                     header + common + f"NOTES_TRAIN_ARGS = {mix_notes_args!r}\n" + NOTES_TRAIN.format(),
                     gpu=True, internet=False, kernel_sources=sep_generated)
        write_kernel(args.out / "sep-evaluate", SEP_EVALUATE_SLUG, "AMO sep evaluate", args.user,
                     header + common + f"SEP_EVAL_SCENES = {args.sep_eval_scenes}\n"
                     f"SEP_EVAL_STAGE2 = {not args.sep_skip_stage2}\n"
                     f"SEP_EVAL_SWEEP = {shlex.split(args.sep_sweep)!r}\nSEP_EVAL_STOP = {args.sep_stop!r}\n"
                     "MIX_EVAL_SCENES = "
                     f"{args.mix_eval_scenes}\nMIX_STAGE2_SCENES = {args.mix_stage2_scenes}\n"
                     + (build_library + SEP_EVALUATE).format(), gpu=False, internet=True,
                     kernel_sources=[*sep_generated, f"{args.user}/{SEP_TRAIN_SLUGS[args.sep_eval_slot]}",
                                     f"{args.user}/{MIX_TRAIN_SLUGS[0]}", f"{args.user}/{PARTS_TRAIN_SLUGS[0]}",
                                     *([f"{args.user}/{SEP_TRANSCRIBE_SLUG}"] if args.sep_transcriber else []),
                                     *([f"{args.user}/{NOTES_MIX_SLUG}"] if args.sep_mix_transcriber else [])])
    size = len(header) / 1024
    print(f"wrote {args.out} (embedded code {size:.0f} KiB, commit {commit()})")


if __name__ == "__main__":
    main()
