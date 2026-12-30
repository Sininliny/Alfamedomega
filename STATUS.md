# Status

The one place that says what works today, what is being built and what was cut. Update it
in the same pull request as the change. Requirements live in
[docs/audio-tensor-space/mission.md](docs/audio-tensor-space/mission.md); this file is about reality.

## Focus (Sinin, 2026-12-05)

Resynthesis of a single sound is good enough. The two hard problems are:

1. **Type-aware creative transformation.** After resynthesis, offer changes that depend on what
   kind of sound it is (its implicit timbre class) and that only exist in construction space,
   so the answer to "why not a sampler plus effects?" is obvious.
2. **Operable multi-instrument resynthesis.** Turn a complex sample with several instruments
   into one editable, playable preset per instrument, with MIDI and the bus effects.

Work that does not serve one of these two, or the plumbing they need, waits.

## Works

| Area | Where | Notes |
|---|---|---|
| Tensor runtime | `src/tensor` | Recurrent deterministic execution, clocks, capacity validation, locks, assets. |
| Plugin | `src/tensor_plugin`, `src/plugin` | VST3 + Standalone, instrument / FX / hybrid, 8 factory sounds. Play shows mapped Shape knobs and macros. [Debug](src/tensor_plugin/README.md#editor) contains analysis, control layers, instances, tensor editing and engine diagnostics. |
| Factory wave feature mappings | [Factory programs](programs/factory/README.md) | PR #63 added 19 measured knob mappings across seven of eight sounds. FIR Sculpt has no Shape row on Play. |
| WAV to Preset | `training/amo/corpus/wav_to_preset.py`, AMO Centre | Corpus encoder run 3 (`models/corpus-encoder/run3`), 32 structure families. Single-page import with optional pitch and export settings. Debug holds training, models and logs. |
| Compare before saving | [AMO Centre](apps/control-center/README.md#compare-a-single-wav), `training/amo/corpus/audition.py` | Optional single-file audition of up to three playable structures, reference excerpt, matched-level note and fixed phrase previews, estimated pitch warnings. Controls measured only on save. WAV input supports 16/24/32-bit PCM and float32. |
| Mix to Presets (export) | `training/amo/corpus/mixexport.py` | Per-instrument `.amo.json` + `.mid` + bus FX preset + report. CLI only. |
| Plugin assimilation | AMO Centre, `apps/control-center/render-host` | Renders installed VST3/AU presets into a local timbre knowledge base. |

## In progress

| Item | State |
|---|---|
| Mix separation (stage 1 of Mix to Presets) | Run 4 reached two-stage resynthesis D 1.51 after refinement. Note-query extraction and its evaluation are tracked separately in [Mix design §§16–17](training/amo/corpus/MIX-DESIGN.md). |
| Unified controls | Step 1 done: `training/amo/controls.py` measures four banks per WAV to Preset export (Bank A "novel": single coordinates and closed-form novel directions, ranked by the change a sampler with effects cannot imitate and the knobs already chosen do not give; Bank B "controllable": measured wave knobs with pitch/loudness held; Bank C "timbre saturation": up to four one-sided knobs, density, inharmonicity, evolution and texture, kept only over the range where rendering shows them rise; Bank D "complexity": the same for how long and how variously the timbre keeps changing, `training/amo/complexity.py`). Writes `controls` (amo.controls/1, per-pitch-anchor directions over parameters, routing and modulation) and a `wave_features` fallback. An export also gains slow sources at depth 0 (`training/amo/modulators.py`: note-locked lines for early change, the first 0.8 s, and late change, the rest, plus oscillators for the other kinds), and the Bank D knobs that turn only those depths are written as X control layers, which the plugin plays. The plugin turns Banks A and C itself (`MeasuredControls.h`: host parameters `nv0`-`nv7` and `ts0`-`ts3`, tabs in the Shape row, each voice along the directions measured for its note, positions saved with the sound); Bank B still plays the linear `wave_features` fallback. Next: the affordance library (steps 2-4 of the design). |

## Frozen (kept, not developed)

- Adaptive preference learning (`preference/alfapref`).

## Cut on 2026-12-05 (in git history before that date)

- The pre-tensor plugin entry (`ALFA_BUILD_LEGACY_PLUGIN`), its processor, editor and views.
- `src/dsp` as a library; the DSP helpers the tensor runtime uses moved to `src/tensor/include/alfa/dsp/detail`.
- `src/inference` (anira + ONNX Runtime). The default build no longer downloads ONNX Runtime.
- The method trainer `training/alfamedomega_train.py`, its Colab notebook and `LEGACY_METHOD.md`.
- AMO Centre's Models folder, method training and ONNX export (pages, CLI commands, settings).
- The Python tier-conversion optimizer (`training/amo/tiers.py`). There is no tier selector;
  capacity validation and the precision policy remain.
- The plugin's eight preference faders (`pref0`-`pref7`). The `user_preference` model input stays at zero.
- The local preference and context-importance models (`training/amo/local_learning.py`, `ranking.py`)
  and AMO Centre's Train preference / Train importance roles and Rank controls page.
- Superseded design documents moved to `docs/archive`.
