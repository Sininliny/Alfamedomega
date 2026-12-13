"""Non-destructive one-shot audition. Only wav-save measures controls and publishes a preset."""
import argparse
import json
from pathlib import Path
import shutil
import wave

import numpy as np

from ..native import NativeRuntime
from ..session import atomic_json
from . import prepare, resynth_wav, wav_to_preset as presets

RATE = 48000
# Seconds, duration, semitones from the root, velocity. Keep one independent row per note.
PHRASE = ((0, .34, 0, .7), (.5, .18, 3, .5), (.75, .18, 7, .85), (1, .63, 12, .7),
          (2, .82, 0, .7), (2, .82, 3, .6), (2, .82, 7, .7))


def render(preset, root, events, seconds):
    """Render the exported voice layout, including simultaneous notes and release tails."""
    voices = preset["performance"]["voice_capacity"]
    midi = np.zeros((round(RATE * seconds), voices * presets.VOICE_STRIDE), np.float32)
    for row, (start, length, interval, velocity) in enumerate(events):
        first, end = round(start * RATE), round((start + length) * RATE)
        stop = min(len(midi), end + round(preset["performance"]["release_seconds"] * RATE))
        col = row * presets.VOICE_STRIDE
        midi[first:stop, col] = 440 * 2 ** ((root + interval - 69) / 12)
        midi[first:stop, col + 1] = velocity
        midi[first:end, col + 2] = 1
    with NativeRuntime(preset, RATE, prepare.LIB) as runtime:
        sound = prepare.audible(preset, runtime.render(midi=midi))
    if not np.isfinite(sound).all() or np.max(np.abs(sound)) < 1e-7:
        raise ValueError("Silent or invalid preview")
    return sound


def write_clip(path, sound, rate):
    """Preview-only RMS matching with peak headroom. Leave the actual preset gain alone."""
    sound = sound.copy()
    fade = min(round(rate * .01), len(sound))
    sound[-fade:] *= np.linspace(1, 0, fade)[:, None]
    peak = float(np.max(np.abs(sound)))
    if not np.isfinite(peak) or peak < 1e-7:
        raise ValueError("Silent or invalid preview")
    sound *= min(.08 / np.sqrt(np.mean(sound ** 2)), .8 / peak)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.rint(sound * 32767).astype("<i2").tobytes())


def compare(encoder, path, folder, note="auto"):
    # Never reuse a previous audition or write audition documents into the preset library.
    folder.mkdir(parents=True, exist_ok=False)
    options, skipped = [], []
    for guess, preset in presets.candidates(encoder, path, note):
        info = guess["info"]
        perf = info["assumed_performance"]
        root = perf["midi_note"]
        try:
            single = render(preset, root, [(0, perf["note_off_seconds"], 0, perf["velocity"])],
                            perf["frames"] / perf["sample_rate"])
            phrase = render(preset, root, PHRASE, 4)
        except ValueError as error:
            skipped.append(f"Skipped {info['guessed_family']}: {error}")
            continue
        if not options:
            write_clip(folder / "reference.wav", guess["original"], perf["sample_rate"])
        number = len(options) + 1
        write_clip(folder / f"{number}.wav", single, RATE)
        write_clip(folder / f"{number}-phrase.wav", phrase, RATE)
        heard = resynth_wav.estimate_pitch(single, RATE)
        warning = ""
        if heard is None:
            warning = "No clear pitch in this render. Check by ear."
        elif abs(heard - root) > .5:
            warning = f"Check pitch by ear. Estimated MIDI {heard:.1f}, played {root}."
        options.append({"family": info["guessed_family"], "warning": warning})
        atomic_json(folder / f"{number}.json", {"info": info, "construction": guess["construction"]})
        print(f"progress {number}/3  {info['guessed_family']} {warning}", flush=True)
        if number == 3:
            break
    if not options:
        raise ValueError("No playable previews. " + " / ".join(skipped))
    report = {"source": path.name, "note": root, "options": options, "warnings": info["warnings"] + skipped}
    atomic_json(folder / "choices.json", report)
    return report


def save_choice(choice, out, *, workers=4, preview=False):
    """Save exactly the auditioned construction, even if the source or encoder has changed."""
    data = json.loads(choice.read_text(encoding="utf-8"))
    mono, info = data["construction"], data["info"]
    path = Path(info["input"])
    preset = presets.make_preset(mono, path.stem, source=path.name, guess=info["guessed_family"])
    if not presets.playable(preset, check_sound=True):
        raise ValueError("This candidate failed the playback check")
    target = presets.publish(out, mono, preset, info, workers=workers)
    if preview:
        try:
            shutil.copyfile(choice.with_suffix(".wav"), target.with_suffix("").with_suffix(".preview.wav"))
        except OSError as error:
            info["warnings"].append(f"Preset saved but the preview could not be copied: {error}")
    for warning in info["warnings"]:
        print(f"Warning: {warning}")
    print(f"saved {target.resolve()}", flush=True)
    return target


def main(action, argv):
    parser = argparse.ArgumentParser(prog=f"python -m training.amo {action}")
    parser.add_argument("--out", type=Path, required=True)
    if action == "wav-compare":
        parser.add_argument("model", type=Path)
        parser.add_argument("sample", type=Path)
        parser.add_argument("--note", default="auto")
        args = parser.parse_args(argv)
        import torch
        torch.set_num_threads(2)
        compare(resynth_wav.Encoder(args.model), args.sample, args.out, args.note)
    else:
        parser.add_argument("choice", type=Path)
        parser.add_argument("--preview", action="store_true")
        parser.add_argument("--no-controls", action="store_true")
        args = parser.parse_args(argv)
        save_choice(args.choice, args.out, workers=None if args.no_controls else 4, preview=args.preview)
