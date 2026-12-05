# Factory runtime compiler models

Trained `amo.runtime.gru/1` models, one per factory sound, named `<sound id>.runtime.json`.
The plugin build embeds every file here (`src/tensor_plugin/CMakeLists.txt`) and
`FactoryPrograms.cpp` attaches it to the factory sound with the same id as `runtimeModel`.

Each model reads the eight wave feature knobs and, for the instruments, the voice_indexed
MIDI rows (only velocity, gate and key have nonzero input weights). It predicts the sound's base
tensors every 128 samples; X matrices and parameter locks still apply on top, and every
coordinate the teacher does not move is pinned to its authored value by `[v, v]` output bounds.

How they were made, and how to regenerate them: `training/amo/RUNTIME-DESIGN.md`.

```text
python -m training.amo.runtime_factory teach    programs/factory/S.amo.json CAL OUT/S.teacher.npz
python -m training.amo.runtime_factory dataset  programs/factory/S.amo.json OUT/S.teacher.npz OUT/S-ds
python -m training.amo.runtime_train            OUT/S-ds OUT/S.runtime.json
python -m training.amo.runtime_factory evaluate programs/factory/S.amo.json CAL OUT/S.teacher.npz OUT/S.runtime.json OUT/S.eval.json
python -m training.amo.runtime_factory install  programs/factory/S.amo.json OUT/S.runtime.json models/runtime --evaluation OUT/S.eval.json
```

`CAL` is `training/amo/factory_wave_calibration.json`, the percentile space the linear fallback
blocks use. Each file's `training.evaluation` holds its native closed-loop results.
fir-sculpt (no free parameters) and stereo-field (one parameter) have no model; their linear
fallback covers them.
