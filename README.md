# Alfamedomega

A universal audio tensor compiler: a trainable representation of how digital sounds can be
constructed, transformed and controlled. The intended learned compiler predicts primitive activation,
routing, parameter and modulation relationships, lowered into state allocation and schedules
for a deterministic recurrent DSP runtime.

The core abstraction is **Audio Tensor Space**. Instrument, FX and hybrid operation are native
requirements. This is not a traditional synthesizer, a preset generator or a modular DSP graph.

**Status:** see [STATUS.md](STATUS.md) for what works, what is in progress and what was cut.
`src/tensor` supplies versioned tensor programs, recurrent deterministic execution, independent
clocks, padding masks, capacity validation, immutable assets and parameter locks. The
`Alfamedomega` Standalone/VST3 entry supports native audio, MIDI/MPE, instrument/FX/hybrid
execution, indexed X controls, eight wave feature knobs, editable control matrices, raw
instance parameters, preset management and expert tensor editing. A recurrent runtime model
can predict tensor controls; DSP generates audio.

`training/amo` supplies the data contracts, native rendering, the corpus encoder behind
WAV to Preset, mix decomposition experiments and runtime model export. AMO Centre
(`apps/control-center`) is the front end for them.

The [project direction](docs/audio-tensor-space/mission.md),
[runtime contract](docs/audio-tensor-space/runtime-contract.md) and
[training requirements](training/METHOD.md) describe the direction and actual limits.
Superseded documents are in [docs/archive](docs/archive).

## Build

```bash
export CPM_SOURCE_CACHE=$HOME/.cache/CPM
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
```

Use `--preset core` to build the tensor runtime and its tests without JUCE. See
[CONTRIBUTING.md](CONTRIBUTING.md) for requirements, layout, conventions and the git workflow.

## Layout

```
src/tensor/        recurrent tensor contract, DSP kernels and deterministic runtime (no JUCE)
src/tensor_plugin/ processor, editor, presets, theme and look-and-feel
src/plugin/        the Alfamedomega plugin target (VST3, Standalone, AU, AAX)
training/amo/      AMO data contracts, corpus and mix generation, learners, runtime export
apps/control-center/ AMO Centre
preference/        adaptive preference learning (frozen)
programs/          factory and reference tensor programs
docs/              design docs; docs/archive holds superseded ones
cmake/             build helpers and pinned dependencies
```

## Design documents

- [Packaging plan](docs/packaging/packaging-plan.md)
- [UI design](docs/ui/ui-design.md)
- [Runtime precision](docs/runtime/precision.md)

## Licensing

Alfamedomega's own code is under the Apache License 2.0 ([LICENSE](LICENSE)).

**JUCE licence not yet decided.** The plugin is currently built against JUCE under its
**AGPLv3** terms. Any plugin binary built today is therefore a combined work that can only be
distributed under AGPLv3, with its full source. Before any public release, either buy a JUCE
commercial licence (Starter, Indie or Pro) or accept AGPLv3 for the released plugin. The
`tensor` library does not use JUCE and is unaffected.

The VST3 SDK comes with JUCE. The AAX SDK is licensed separately by Avid and is never
committed to this repository.
