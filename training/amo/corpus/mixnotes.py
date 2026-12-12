#!/usr/bin/env python3
"""Note transcriber for separated tracks (MIX-DESIGN.md §16): audio of one instrument -> notes.

A harmonic-stacked log-frequency spectrogram (3 bins per semitone, harmonics 0.5..6 as channels)
feeds a small 2-D CNN, a per-pitch recurrent layer and four heads (onset, frame, velocity,
sub-frame onset offset) on the separation corpus' roll grid (hop 512, MIDI 16-100). It trains on
single atoms of the mixsep windows with leakage from the other atoms mixed in, so it reads
imperfect separations. Notes are decoded monophonically (every mixscene atom is monophonic).

    python -m training.amo.corpus.mixnotes train runs/notes --corpus SEP_A SEP_B --epochs 40
    python -m training.amo.corpus.mixnotes evaluate runs/notes/model.pt --corpus SEP_A SEP_B
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.amo.corpus import mixsep, mixtargets as T, prepare  # noqa: E402

MODEL_SCHEMA = "amo.transcriber/1"
CHECKPOINT_SCHEMA = "amo.transcriber-checkpoint/1"
SR, HOP = mixsep.SR, mixsep.HOP
N_FFT = 4096  # 5.9 Hz bins; hop 512 keeps the roll's frame grid (center=True)
PER_SEMITONE = 3
LOW_MIDI, HIGH_MIDI = T.PITCH_LOW - 1, 127  # log bins span one semitone under the lowest pitch .. Nyquist
LOG_BINS = (HIGH_MIDI - LOW_MIDI) * PER_SEMITONE + 1
GRID = T.PITCHES * PER_SEMITONE  # output grid before pooling to pitches
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6)
ROLL_USED = 4  # onset, frame (= mixtargets "sustain"), velocity, offset
DEFAULT_WEIGHTS = {"onset": 1.0, "frame": 1.0, "velocity": 0.5, "offset": 0.5, "onset_pos": 20.0,
                   "frame_pos": 2.0}


def midi_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, np.float64) - 69.0) / 12.0)


def log_filterbank(n_fft=N_FFT, sr=SR):
    """[n_fft/2+1, LOG_BINS]: triangles 1/3 semitone wide on a log axis; where no STFT bin falls
    inside a triangle (low notes) the centre frequency is linearly interpolated between bins."""
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    centres = midi_hz(LOW_MIDI + np.arange(LOG_BINS) / PER_SEMITONE)
    with np.errstate(divide="ignore"):
        semis = 12 * np.log2(np.maximum(freqs, 1e-9)[:, None] / centres[None])
    weights = np.maximum(0.0, 1.0 - np.abs(semis) * PER_SEMITONE)
    weights[0] = 0.0
    step = sr / n_fft
    for i, f in enumerate(centres):
        if f >= sr / 2:
            weights[:, i] = 0.0
            continue
        if weights[:, i].sum() < 1.0:  # under-resolved: interpolate the two neighbouring bins
            weights[:, i] = 0.0
            k = int(f // step)
            frac = f / step - k
            weights[k, i], weights[min(k + 1, len(freqs) - 1), i] = 1 - frac, frac
    return (weights / np.maximum(weights.sum(0, keepdims=True), 1e-9)).astype(np.float32)


def harmonic_index():
    """[len(HARMONICS), GRID] log-bin index of harmonic h for each output grid bin; LOG_BINS = padding."""
    base = (T.PITCH_LOW - LOW_MIDI) * PER_SEMITONE + np.arange(GRID)
    out = np.empty((len(HARMONICS), GRID), np.int64)
    for c, h in enumerate(HARMONICS):
        i = base + int(round(12 * PER_SEMITONE * math.log2(h)))
        out[c] = np.where((i >= 0) & (i < LOG_BINS), i, LOG_BINS)
    return out


# ------------------------------------------------------------------- dataset


class Dataset:
    """One atom of a stored window (any atom within ``spread_db`` of the loudest), with probability
    ``leak`` plus the window's other atoms at ``leak_db`` (uniform) relative to it: separation leakage."""

    def __init__(self, corpus, indices, seed, epoch=0, leak=0.7, leak_db=(-30.0, -6.0), spread_db=30.0, mix=False):
        self.corpus, self.indices, self.seed, self.epoch = corpus, indices, seed, epoch
        self.leak, self.leak_db, self.spread_db = leak, leak_db, spread_db
        self.mix = mix  # polyphonic mode (MIX-DESIGN.md §17): the whole window, union of every atom's notes

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        rng = np.random.default_rng([self.seed, self.epoch, position])
        row = self.corpus["rows"][self.indices[position]]
        _, stems = mixsep.scene_audio(self.corpus, row)
        if self.mix:
            return self.mixture(rng, row, stems)
        level = np.sqrt(np.mean(stems.astype(np.float64) ** 2, 1)) + 1e-12
        pick = int(rng.choice(np.flatnonzero(level >= level.max() * 10 ** (-self.spread_db / 20))))
        audio = stems[pick].astype(np.float32).copy()
        others = [i for i in range(len(stems)) if i != pick]
        if others and rng.random() < self.leak:
            for i in others:
                gain = level[pick] / level[i] * 10 ** (rng.uniform(*self.leak_db) / 20)
                audio += stems[i] * np.float32(gain)
        audio *= np.float32(10 ** (rng.uniform(-12, 6) / 20) * 0.3 / max(float(np.abs(audio).max()), 1e-6))
        return {"audio": audio, "roll": mixsep.roll(row["atoms"][pick]["notes"])[..., :ROLL_USED]}


    def mixture(self, rng, row, stems):
        """Atoms re-summed with random gains (+-6 dB; labels unchanged); target = union of their rolls,
        dropping atoms more than ``spread_db`` under the loudest (inaudible in the mix)."""
        gains = 10 ** (rng.uniform(-6, 6, len(stems)) / 20) if rng.random() < 0.5 else np.ones(len(stems))
        stems = stems * gains[:, None].astype(np.float32)
        audio = stems.sum(0)
        level = np.sqrt(np.mean(stems.astype(np.float64) ** 2, 1)) + 1e-12
        audible = level >= level.max() * 10 ** (-self.spread_db / 20)
        target = np.zeros((mixsep.FRAMES, T.PITCHES, ROLL_USED), np.float32)
        for atom, keep in zip(row["atoms"], audible):
            if keep:
                target = np.maximum(target, mixsep.roll(atom["notes"])[..., :ROLL_USED])
        audio = audio * np.float32(10 ** (rng.uniform(-12, 6) / 20) * 0.3 / max(float(np.abs(audio).max()), 1e-6))
        return {"audio": audio.astype(np.float32), "roll": target.astype(np.float16)}

    def notes_at(self, position):
        """Reference notes for ``position``: the picked atom's, or every audible atom's in mix mode."""
        if not self.mix:
            return row_notes(self, position)
        rng = np.random.default_rng([self.seed, self.epoch, position])
        row = self.corpus["rows"][self.indices[position]]
        _, stems = mixsep.scene_audio(self.corpus, row)
        gains = 10 ** (rng.uniform(-6, 6, len(stems)) / 20) if rng.random() < 0.5 else np.ones(len(stems))
        level = np.sqrt(np.mean((stems * gains[:, None]).astype(np.float64) ** 2, 1)) + 1e-12
        audible = level >= level.max() * 10 ** (-self.spread_db / 20)
        return [n for atom, keep in zip(row["atoms"], audible) if keep for n in atom["notes"]]


def collate(items):
    return {key: np.stack([item[key] for item in items]) for key in items[0]}


# --------------------------------------------------------------------- model


def build_model(config):
    import torch
    from torch import nn

    width, hidden = config["width"], config["hidden"]

    def conv(a, b, k):
        return nn.Sequential(nn.Conv2d(a, b, k, padding=(k[0] // 2, k[1] // 2)), nn.BatchNorm2d(b), nn.ReLU())

    class Transcriber(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
            self.register_buffer("bank", torch.from_numpy(log_filterbank()), persistent=False)
            self.register_buffer("index", torch.from_numpy(harmonic_index()), persistent=False)
            self.input_norm = nn.BatchNorm2d(len(HARMONICS))
            self.trunk = nn.Sequential(conv(len(HARMONICS), width, (5, 5)), conv(width, width, (5, 5)),
                                       conv(width, width, (3, 2 * 12 * PER_SEMITONE + 3)))  # ~2 octaves wide
            self.pool = nn.Sequential(nn.Conv2d(width, hidden, (1, PER_SEMITONE), stride=(1, PER_SEMITONE)),
                                      nn.ReLU())
            self.pitch = nn.Parameter(torch.zeros(1, hidden, 1, T.PITCHES))  # register-dependent bias
            self.rnn = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Linear(2 * hidden, ROLL_USED)

        def features(self, audio):  # B, N -> B, H, T, GRID
            # fp32 throughout: under fp16 autocast 100 * |X| overflows (a loud partial reaches ~600)
            with torch.autocast(audio.device.type, enabled=False):
                x = torch.stft(audio.float(), N_FFT, HOP, window=self.window, center=True,
                               return_complex=True).abs()
                x = torch.einsum("bft,fl->btl", x, self.bank)  # B, T, LOG_BINS
                x = torch.log1p(x / x.mean((1, 2), keepdim=True).clamp(min=1e-8) * 100.0)
            x = torch.nn.functional.pad(x, (0, 1))  # padding bin for harmonics past the top
            return x[..., self.index].permute(0, 2, 1, 3)  # B, H, T, GRID

        def forward(self, audio):
            h = self.pool(self.trunk(self.input_norm(self.features(audio)))) + self.pitch  # B, C, T, P
            b, c, t, p = h.shape
            h = self.rnn(h.permute(0, 3, 2, 1).reshape(b * p, t, c))[0]
            return self.head(h).view(b, p, t, ROLL_USED).transpose(1, 2)  # B, T, P, 4 logits

    return Transcriber()


def losses_of(logits, target, weights):
    import torch
    import torch.nn.functional as F
    logits, target = logits.float(), target.float()
    pos = lambda w: torch.tensor(w, device=logits.device)  # noqa: E731
    on, held = target[..., 0], target[..., 1]
    parts = {
        "onset": F.binary_cross_entropy_with_logits(logits[..., 0], on, pos_weight=pos(weights["onset_pos"])),
        "frame": F.binary_cross_entropy_with_logits(logits[..., 1], held, pos_weight=pos(weights["frame_pos"])),
        "velocity": ((torch.sigmoid(logits[..., 2]) - target[..., 2]).abs() * held).sum() / held.sum().clamp(min=1),
        "offset": ((torch.sigmoid(logits[..., 3]) - target[..., 3]).abs() * on).sum() / on.sum().clamp(min=1)}
    total = sum(weights[k] * v for k, v in parts.items())
    with torch.no_grad():
        predicted, truth = logits[..., 1] > 0, held > 0.5
        tp = (predicted & truth).sum().float()
        frame_f1 = 2 * tp / (predicted.sum() + truth.sum()).clamp(min=1)
    return total, {k: float(v.detach()) for k, v in parts.items()}, {"frame_f1": float(frame_f1)}


# -------------------------------------------------------------------- decode


def decode(probabilities, onset_threshold=0.5, frame_threshold=0.4, min_frames=3):
    """Monophonic notes [[onset s, length s, MIDI, velocity]] from [T, PITCHES, 4] probabilities.

    Each frame's pitch is the argmax of the frame head; a note starts at an onset peak, at a pitch
    change, or where the frame head rises without an onset (a note held from before), and ends when
    the frame head drops below ``frame_threshold``. Notes shorter than ``min_frames`` without an onset
    peak are dropped."""
    onset, frame, velocity, offset = (probabilities[..., i] for i in range(4))
    rate = SR / HOP
    pitch = frame.argmax(1)
    active = frame[np.arange(len(frame)), pitch] >= frame_threshold
    notes, current = [], None

    def close(end):
        if current is not None and (current["onset"] or end - current["start"] >= min_frames):
            start = (current["start"] + current["shift"] - 0.5) / rate
            notes.append([max(start, 0.0), max((end - current["start"]) / rate, 1.0 / rate),
                          int(current["pitch"]) + T.PITCH_LOW, float(np.clip(current["velocity"], 0.05, 1.0))])

    for t in range(len(frame)):
        p = int(pitch[t])
        peak = (onset[t, p] >= onset_threshold and onset[t, p] >= onset[max(t - 1, 0), p]
                and onset[t, p] >= onset[min(t + 1, len(frame) - 1), p])
        if not active[t] and not peak:
            close(t)
            current = None
            continue
        if current is None or peak and t > current["start"] or p != current["pitch"]:
            close(t)
            current = {"start": t, "pitch": p, "onset": bool(peak), "velocity": float(velocity[t, p]),
                       "shift": float(np.clip(offset[t, p], 0, 1)) if peak else 0.5}
    close(len(frame))
    return notes


def decode_poly(probabilities, onset_threshold=0.5, frame_threshold=0.4, min_frames=3):
    """Polyphonic notes: per pitch, a note starts at an onset peak (or where the frame head rises without
    one, held from before) and ends when the frame head drops under ``frame_threshold`` or at the next
    onset peak of that pitch."""
    onset, frame, velocity, offset = (probabilities[..., i] for i in range(4))
    rate = SR / HOP
    frames = len(frame)
    notes = []
    for p in range(frame.shape[1]):
        o, f = onset[:, p], frame[:, p]
        peak = (o >= onset_threshold) & (o >= np.r_[o[:1], o[:-1]]) & (o >= np.r_[o[1:], o[-1:]])
        start, has_onset = None, False

        def close(end):
            if start is not None and (has_onset or end - start >= min_frames):
                shift = float(np.clip(offset[start, p], 0, 1)) if has_onset else 0.5
                notes.append([max((start + shift - 0.5) / rate, 0.0), max((end - start) / rate, 1.0 / rate),
                              p + T.PITCH_LOW, float(np.clip(velocity[start, p], 0.05, 1.0))])

        for t in range(frames):
            if peak[t] and (start is None or t > start):
                close(t)
                start, has_onset = t, True
            elif f[t] >= frame_threshold:
                if start is None:
                    start, has_onset = t, False
            elif start is not None:
                close(t)
                start = None
        close(frames)
    return sorted(notes)


class Transcriber:
    """Notes of one separated track (stereo or mono, any length)."""

    def __init__(self, path, device="cpu"):
        import torch
        self.torch = torch
        package = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=False)
        if package.get("schema") not in (MODEL_SCHEMA, CHECKPOINT_SCHEMA):
            raise SystemExit(f"{path} is not an {MODEL_SCHEMA} model")
        self.model = build_model(package["config"]).to(device)
        self.model.load_state_dict(package["model"])
        self.model.eval()
        self.device = device
        self.thresholds = package.get("thresholds", {})
        self.poly = bool(package["config"].get("poly", False))

    def probabilities(self, track):
        torch = self.torch
        with torch.no_grad():
            audio = torch.from_numpy(np.asarray(track, np.float32)).to(self.device)
            mono = audio.mean(1) if audio.ndim == 2 else audio
            return torch.sigmoid(self.model(mono[None])[0].float()).cpu().numpy()

    def notes(self, track):
        return (decode_poly if self.poly else decode)(self.probabilities(track), **self.thresholds)


# --------------------------------------------------------------------- train


def row_notes(data, position):
    """The notes of the atom Dataset picks at ``position`` (same RNG draw)."""
    rng = np.random.default_rng([data.seed, data.epoch, position])
    row = data.corpus["rows"][data.indices[position]]
    _, stems = mixsep.scene_audio(data.corpus, row)
    level = np.sqrt(np.mean(stems.astype(np.float64) ** 2, 1)) + 1e-12
    pick = int(rng.choice(np.flatnonzero(level >= level.max() * 10 ** (-data.spread_db / 20))))
    return row["atoms"][pick]["notes"]


def train(args):
    import torch
    from training.amo.corpus.train import (capture_rng, find_resume, format_seconds, learning_rate, log,
                                           restore_rng, save_checkpoint)
    from training.amo.session import atomic_write

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "train.log"
    began = time.monotonic()
    corpus = mixsep.load_corpus(args.corpus)
    limit = args.max_scenes or None
    train_set = Dataset(corpus, mixsep.split_indices(corpus, "train")[:limit], args.seed, leak=args.leak, mix=args.mix)
    val_set = Dataset(corpus, mixsep.split_indices(corpus, "validation")[:limit], args.seed + 1, leak=args.leak,
                      mix=args.mix)
    log(f"windows: {len(train_set)} train / {len(val_set)} validation", log_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" and not args.no_amp else None
    config = {"width": args.width, "hidden": args.hidden, **({"poly": True} if args.mix else {})}
    weights = {**DEFAULT_WEIGHTS, **json.loads(args.loss_weights or "{}")}
    model = build_model(config).to(device)
    log(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M parameters on {device}", log_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=amp_dtype is not None)
    steps_per_epoch = max(1, len(train_set) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    epoch, step, best, history, stale = 0, 0, -math.inf, [], 0
    resume = find_resume(output, args.resume, args.resume_search or [])
    if resume:
        package = torch.load(resume, map_location="cpu", weights_only=False)
        if package.get("schema") != CHECKPOINT_SCHEMA or package["config"] != config:
            raise SystemExit(f"{resume} has another schema or model size; start a new run directory")
        model.load_state_dict(package["model"])
        optimizer.load_state_dict(package["optimizer"])
        scaler.load_state_dict(package["scaler"])
        epoch, step, best, history, stale = (package["epoch"], package["step"], package["best"],
                                            package["history"], package.get("stale", 0))
        restore_rng(package["rng"])
        log(f"resumed {resume} at epoch {epoch} step {step}", log_path)

    def checkpoint(name, epoch_value):
        save_checkpoint(output / name, {"schema": CHECKPOINT_SCHEMA, "config": config, "model": model.state_dict(),
                                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                        "epoch": epoch_value, "step": step, "best": best, "history": history,
                                        "stale": stale, "rng": capture_rng(), "weights": weights})
        if name == "last.pt":
            atomic_write(output / "progress.json", lambda s: s.write(
                json.dumps({"global_step": step, "epoch": epoch_value}).encode()))

    def export():
        best_package = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
        save_checkpoint(output / "model.pt", {"schema": MODEL_SCHEMA, "config": config, "model": best_package["model"],
                                              "epoch": best_package["epoch"], "best_note_f1": best,
                                              "weights": weights})
        log(f"exported model.pt (best validation note F1 {best:.3f})", log_path)

    budget = args.time_budget_hours * 3600 if args.time_budget_hours else math.inf
    last_save = time.monotonic()
    while epoch < args.epochs:
        train_set.epoch = epoch
        skip = step - epoch * steps_per_epoch
        sums, seen = {}, 0
        epoch_began = time.monotonic()
        for i, batch in enumerate(mixsep.loader(train_set, args.batch_size, True, args.workers, args.seed + epoch)):
            if i >= steps_per_epoch:
                break
            if i < skip:
                continue
            batch = mixsep.to_device(batch, device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, args.lr, args.warmup)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(batch["audio"])
            total, parts, metrics = losses_of(logits, batch["roll"], weights)
            if not torch.isfinite(total):
                log(f"non-finite loss at step {step}: batch skipped", log_path)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            seen += 1
            for k, v in {"loss": float(total.detach()), **parts, **metrics}.items():
                sums[k] = sums.get(k, 0.0) + v
            if step % args.log_every == 0:
                rate = seen / max(time.monotonic() - epoch_began, 1e-6)
                log(f"epoch {epoch} step {step}/{total_steps} loss {sums['loss'] / seen:.4f} onset "
                    f"{sums['onset'] / seen:.4f} frame {sums['frame'] / seen:.4f} frame F1 "
                    f"{sums['frame_f1'] / seen:.3f} {rate:.2f} it/s eta "
                    f"{format_seconds((total_steps - step) / max(rate, 1e-6))}", log_path)
            if time.monotonic() - last_save > args.checkpoint_minutes * 60:
                checkpoint("last.pt", epoch)
                last_save = time.monotonic()
            if time.monotonic() - began > budget:
                checkpoint("last.pt", epoch)
                log("time budget reached; last.pt saved", log_path)
                if (output / "best.pt").exists():
                    export()
                return 2
        model.eval()
        vsums, vcount = {}, 0
        with torch.no_grad():
            for i, batch in enumerate(mixsep.loader(val_set, args.batch_size, False, args.workers, 0)):
                if args.val_batches and i >= args.val_batches:
                    break
                batch = mixsep.to_device(batch, device)
                total, parts, metrics = losses_of(model(batch["audio"]), batch["roll"], weights)
                for k, v in {"loss": float(total), **parts, **metrics}.items():
                    vsums[k] = vsums.get(k, 0.0) + v
                vcount += 1
        validation = {k: v / max(vcount, 1) for k, v in vsums.items()}
        validation["note_f1"] = note_f1_of(model, val_set, device, args.batch_size, args.workers, args.f1_windows)
        record = {"epoch": epoch, "step": step, "train": {k: v / max(seen, 1) for k, v in sums.items()},
                  "validation": validation, "lr": optimizer.param_groups[0]["lr"],
                  "minutes": (time.monotonic() - began) / 60}
        history.append(record)
        with open(output / "metrics.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        log(f"epoch {epoch} validation loss {validation['loss']:.4f} onset {validation['onset']:.4f} frame "
            f"{validation['frame']:.4f} frame F1 {validation['frame_f1']:.3f} note F1 {validation['note_f1']:.3f}",
            log_path)
        model.train()
        epoch += 1
        if validation["note_f1"] > best:
            best, stale = validation["note_f1"], 0
            checkpoint("best.pt", epoch)
        else:
            stale += 1
        checkpoint("last.pt", epoch)
        last_save = time.monotonic()
        if args.patience and stale >= args.patience:
            log(f"early stop: no note F1 improvement for {stale} epochs", log_path)
            break
    export()
    return 0


def note_f1_of(model, data, device, batch_size, workers, windows, thresholds=None):
    """Mean onset F1 (50 ms, same pitch) of decoded notes on the first ``windows`` windows."""
    import torch
    model.eval()
    scores = []
    with torch.no_grad():
        for i, batch in enumerate(mixsep.loader(data, batch_size, False, workers, 0)):
            if windows and i * batch_size >= windows:
                break
            probs = torch.sigmoid(model(torch.from_numpy(batch["audio"]).to(device)).float()).cpu().numpy()
            for j in range(len(probs)):
                # a note held from before the window has no onset to match: leave those out
                decoder = decode_poly if data.mix else decode
                notes = [n for n in decoder(probs[j], **(thresholds or {})) if n[0] >= 1.5 * HOP / SR]
                truth = [n for n in data.notes_at(i * batch_size + j) if n[0] >= 1.5 * HOP / SR]
                scores.append(mixsep.note_f1(notes, truth))
    return float(np.mean(scores)) if scores else 0.0


# ------------------------------------------------------------------ evaluate


def evaluate(args):
    """Note F1 on test windows: clean atoms and leaky atoms, over a small threshold grid."""
    import torch
    package = torch.load(args.model, map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transcriber = Transcriber(package, device)
    corpus = mixsep.load_corpus(args.corpus)
    test = mixsep.split_indices(corpus, "test")[:args.windows]
    results = {}
    modes = (("mix", 0.0, True),) if transcriber.poly else (("clean", 0.0, False), ("leaky", 1.0, False))
    for name, leak, mix in modes:
        data = Dataset(corpus, test, 7, leak=leak, mix=mix)
        for onset_threshold in (0.3, 0.5, 0.7):
            for frame_threshold in (0.3, 0.5):
                key = f"{name} onset {onset_threshold} frame {frame_threshold}"
                results[key] = note_f1_of(transcriber.model, data, device, 8, 0, len(test),
                                          {"onset_threshold": onset_threshold, "frame_threshold": frame_threshold})
                print(f"{key}: note F1 {results[key]:.3f}", flush=True)
    prepare.dump(Path(args.out), {"schema": "amo.transcriber-evaluation/1", "windows": len(test), "f1": results})
    return 0


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("output")
    t.add_argument("--corpus", nargs="+", required=True)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--clip", type=float, default=5.0)
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--hidden", type=int, default=48)
    t.add_argument("--leak", type=float, default=0.7, help="probability of mixing the other atoms in quietly")
    t.add_argument("--mix", action="store_true", help="polyphonic mix transcriber (whole window, all atoms' notes)")
    t.add_argument("--loss-weights")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=20261204)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--val-batches", type=int, default=0)
    t.add_argument("--f1-windows", type=int, default=512, help="validation windows decoded for note F1 per epoch")
    t.add_argument("--checkpoint-minutes", type=float, default=20.0)
    t.add_argument("--time-budget-hours", type=float)
    t.add_argument("--patience", type=int, default=6)
    t.add_argument("--resume", default="auto")
    t.add_argument("--resume-search", nargs="*")
    t.add_argument("--no-amp", action="store_true")
    t.add_argument("--max-scenes", type=int, default=0, help="use only the first N windows per split (smoke test)")
    e = sub.add_parser("evaluate")
    e.add_argument("model")
    e.add_argument("--corpus", nargs="+", required=True)
    e.add_argument("--windows", type=int, default=400)
    e.add_argument("--out", default="transcriber-evaluation.json")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    return train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
