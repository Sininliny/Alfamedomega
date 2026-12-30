# Alfamedomega host assembly

This directory supplies the tensor host and editor library used by the canonical
`Alfamedomega` plugin in `src/plugin/CMakeLists.txt`. It does not build a second
product. The pre-tensor Afmo plugin was removed on 2026-12-05 (git history has it);
the product keeps the tensor entry's Aftn identity.

DSP helpers carried over from the pre-tensor engine (TPT SVF, RBJ biquads, delay
lines and interpolation, FDN, oversampling) live in `src/tensor/include/alfa/dsp/detail`.
The theme, look-and-feel and visualisation helpers live in `include/alfa/ui` here.

## Indexed controls

Controls are X[layer,index]. Expand arbitrary control layers, edit their many-to-many
matrices, or inspect all scalar DSP instance parameters and locks. Only bottom
instance parameters carry semantic names/units. Default matrices are authored;
there are no hand-authored semantic macros or fabricated learned ordering.
Eight stable X automation ports address the first eight highest coordinates.
Eight wave feature knobs (`wf0`-`wf7`: tilt, attack, sustain, tail, noisiness,
roughness, motion, width) move the sound along measured descriptors through a
compiler model's `wave_feature` input or the program's linear `wave_features`
fallback. The `user_preference` input stays at zero (the preference faders were
removed on 2026-12-05). See `training/METHOD.md`, "Wave feature knobs".
Novelty knobs (`nv0`-`nv7`, -1 to 1) and timbre saturation knobs (`ts0`-`ts3`:
density, inharmonicity, evolution, texture, 0 to 1) turn the sound along the
directions its `controls` block measured, over parameters, routing and
modulation. Each voice interpolates between the measured notes around its own
note; at 0 nothing is written. Positions are saved as `controls.positions`.
A knob the sound has no direction for does nothing and is hidden on Play.
Pagination and host port count do not limit internal tensor dimensions.

## Editor

**Play** shows the preset browser, keyboard, spectrum and the controls connected
to the sound. Unnamed X controls appear as Macro 1, Macro 2 and so on. Double-click
a name to change it. Shape shows the wave inputs used by the runtime model or the
nonzero columns of the fallback matrix. All host automation IDs stay fixed.

**Settings** contains appearance, playing preferences and the library folder.
**Debug** opens the following views.

- **Sound analysis** shows the detailed spectrum, element editors, movement,
  all eight wave controls and control coordinates.
- **Controls** shows the full layers, influence, ranking and XY axes.
- **Instances** opens primitive parameters, activations and relationships.
- **Tensor** opens the control matrix. **Expert tools** contains JSON, model
  import, composition and the compiled report.
- **Audio engine** shows live measurements, capacity and the precision defined
  by the loaded sound.

Click **Play** to return. UI preferences persist separately from the sound.

## Audio and performance

Instrument, FX and hybrid modes use the same executable representation. They
choose available native input categories without replacing its DSP structure.
Input audio is mono/stereo. Each MIDI row has ten fields: Hz, velocity, gate,
elapsed seconds, pressure, normalized bend, CC74, onset seconds, channel and key.
A producer may request stable voice-indexed rows and an explicit voice capacity,
release retention and bend range; old compact-row reference documents still load.
A runtime compiler model that reads MIDI requires voice-indexed rows: compact rows
change slot when a note is released and vanish while nothing is held, so such a
model is rejected at load time, as is a MIDI width above voice capacity × 10.
Pedal holds gates; note-off preserves the row for its declared release interval.
Global panic clears DSP/performance state. Shared state has no inferred voice
ownership: channel all-sound-off releases that channel without resetting others.

Gesture axes describe bend, pressure and CC74 per MIDI channel. Context retains
time, sample rate and onset/release history. Indexed controls are not implicitly
copied into user preferences. Immutable `latentSound` is optional. A separately
imported runtime model predicts tensors; no factory program requires trained weights.
Training is paused while product work continues.

Each instance may sum `audio_bindings` from inputs, shared state or previous output
through routing/modulation weights. All updates read the same old state snapshot;
there is no DAG execution or fixed global control clock. `outputMix` explicitly
maps output elements to host channels.

## Host lifecycle

Off-thread compilation validates tensor shapes/masks, assets, allocation, clocks,
locks and explicit budgets. A prepared program publishes at the block boundary;
retired programs are destroyed off the callback. Compatible configuration edits
preserve state and notes and support undo/redo. Invalid edits retain the last valid
sound. Model context without a migration API is reset explicitly.

Input/output gain, mix, bypass and mode support host automation. Project state
contains complete sound JSON, automation values and a separate UI tree. Presets
contain complete editable sound documents, have stable identities/categories and
use atomic file publication and explicit overwrite handling. The MIDI staging
buffer is preallocated; events past it are counted as rejected rather than
allocating, and the block still renders.

## Host compatibility

- Layouts: mono, stereo, mono-in/stereo-out (the mono input feeds both channels)
  and disabled input. A mono output averages the sound's two channels.
- Blocks: output is identical however the host cuts blocks, including empty and
  one-sample blocks. Only channels the host actually passes are read.
- MIDI: events stamped outside the block are clamped into it, so a note-off at
  `numSamples` is not lost. SysEx and other long messages are skipped.
- Sample rates: factory sounds are tested from 22.05 to 384 kHz. A rate change
  recompiles the sound without sending parameter gestures to the host; a sound
  that cannot run at the new rate keeps the previous one and shows a warning.
- Sessions: parameters this build does not know are ignored, values outside
  today's range are clamped, and numbers are read independent of the process
  locale. A session that cannot be restored at all (newer format, unknown
  primitive) is kept byte for byte and saved back with the project until the
  user loads or edits a sound, and the editor shows why.

## Local checks

`--standalone-interaction-test` validates the sustained native window/device loop,
preset selection, X automation, keyboard audio, pages, Panic and the Debug menu.
Set `ALFA_INTERACTION_RESULT` to save its result. This requires a working output
device. Programmatic choice refreshes suppress selection notifications; they must
never repeatedly reload presets while idle.

Build `Alfamedomega_Standalone`, `Alfamedomega_VST3`, `alfa_tensor_host_tests` and
`alfa_tensor_tests`. `--tensor-smoke-test` initializes the actual editor/processor,
renders MIDI and native audio and verifies project restore without an audio device.
`ALFA_UI_SNAPSHOT`, `ALFA_UI_VIEW` and `ALFA_UI_SMALL` export real editor views.
The hidden `[.vst3-binary]` test loads the built VST3 in an independent JUCE host,
renders notes and creates its editor; set `ALFA_VST3_BINARY` to its bundle path.
