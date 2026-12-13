# Alfamedomega

Alfamedomega turns a recorded note into a playable instrument. The model picks a
synthesis structure and its settings. The DSP engine generates the sound when you play.

## Try a sound

1. Open **AMO Centre → WAV to Preset**. For a first try, record one clean note
   lasting about one or two seconds.
2. Check **Compare before saving** and drop the WAV. Listen to **Reference**, then
   try **Note** and **Phrase** on each of up to three sounds. The phrase ends on a chord.
3. Choose **Save preset** on the sound you want. **Discard previews** clears the
   temporary choices. If you prefer to convert a batch directly, leave Compare off.
4. In the plugin or standalone app, click the current sound name to open the library.
   Choose **WAV import**, select your preset and press **Load sound**. If the library was
   already open, close and reopen it to see the new preset.

See the [AMO Centre guide](apps/control-center/README.md#compare-a-single-wav) for
file formats, pitch overrides and CLI commands. The [editor guide](src/tensor_plugin/README.md#editor)
covers Play, Settings and Debug. [STATUS.md](STATUS.md) tracks work in progress.

## How it works

The **Audio Tensor Space** representation describes primitive activation, routing,
parameters and modulation. `src/tensor` compiles these relationships into deterministic
recurrent DSP with independent clocks, capacity checks, immutable assets and parameter locks.
The standalone and VST3 hosts support audio, MIDI/MPE, instrument, FX and hybrid modes.
A runtime model can predict tensor controls. Host automation keeps the same parameter IDs
when the interface hides unused controls.

`training/amo` supplies the corpus encoder, native rendering, training contracts, mix
decomposition experiments and runtime model export. The Centre's **Debug** menu exposes
the training, evaluation and inspection tools.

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
