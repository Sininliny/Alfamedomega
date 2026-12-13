# Alfamedomega interface and AMO Centre design

- **Status:** Implemented in the tensor product editor (`src/tensor_plugin`) and AMO Centre (`apps/control-center`)
- **Updated 2026-12-13** for WAV audition, the simplified Play view and Debug navigation.
- **Supersedes:** the 2026-09-29 method-first draft (Perform / Signal flow / Sound design / Customize,
  Musician / Student / Developer levels, 32 method knobs). It is in git history.
- **Requirements:** [mission](../audio-tensor-space/mission.md), "User interaction and migration".
  Sinin's UI feedback of 2026-09-30: no Musician / Student / Developer switch, no "explain each step"
  panel, simple, useful and powerful. Sinin's 2026-10-14 brief: as beautiful as possible, simple by
  default with deep operation on request, Pigments 7 as the reference for *why* to visualise: draw
  individual sound elements so they are easier to shape, and project the control vector space to a
  low-dimensional view. Do not try to draw the whole wiring ("this tangle can never be read
  clearly"). Knobs and faders should look like instruments, not VB6 controls; colours soft and
  readable. Sinin's 2026-10-15 style notes: flat like Massive X and Pigments 7 but not purely flat,
  with subtle raised and recessed edges; restrained but beautiful, tight spacing; visualisations may
  be rich, so the user feels the overall direction the whole sound is changing in, not one filter.
  Mockup v4 was approved ("没毛病").

## Principles

1. **Keep the first action obvious.** Open Centre to convert a WAV. Open Play to hear and
   shape a sound. Both applications keep technical tools in **Debug**.
2. **Show relationships where they can be edited.** Matrix editing and the influence display
   use the authored control mappings.
3. **Keep identities stable.** Play uses an authored label or a numbered Macro.
   Debug exposes the same control as `X[layer,index]`. Display names and order have no
   effect on automation IDs or stored values.
4. **Viewing never changes sound.** Selecting instances, layers, cells or tensors is inspection.
   Edits happen only through a value entry, a knob, a lock or an explicit Apply.
5. **What changes the sound's running context lives in the header.** Input mode (Instrument / FX /
   Hybrid) was hidden in Settings; it is now always visible. There is no tier selector: precision
   and capacity come from the loaded sound (Sinin, 2026-10-01).

## Plugin layout (1280 × 800, minimum 1040 × 700)

| Area | Contents |
|---|---|
| Header | Brand, Play, Debug menu, Instrument · FX · Hybrid, Bypass, Panic and Settings |
| Sound bar | Previous / next sound and the current name (opens the library) in one recessed field; Save as, Open, A / B (Shift-click captures), Capture, Undo, Redo |
| Workspace | The selected view |
| Footer | IN, MIX and OUT faders, status and meters. Debug also shows runtime counters as space allows. |
| Keyboard | Optional, toggled in Settings; the full MIDI range fills the width |

### Visual language

- **Surfaces.** Panels are raised: a flat fill, a one-pixel top highlight and a soft shadow, 12 px
  radius. Screens (every plot, the sound field, segment groups, fields) are recessed: a darker fill
  with an inner top shadow and a bottom edge light, 8 px radius. Buttons are small raised plates;
  choices inside a group are segments. 10 px gaps everywhere. No metal, no bevels.
- **Tokens.** Graphite: background `#111317`, panel `#1B1E24`, line `#2A2E36`, text `#EBE9E4`,
  secondary `#8B9099`, accent amber `#F2A35E`, blue `#6AA2F5`, warning `#E27B62`. Paper: `#E9E7E2`,
  `#F4F3EF`, `#DDDAD3`, `#23252A`, `#6B6E75`, `#D9822F`, `#3B78D8`, `#C0502F`.
- **Now and heading.** In Debug → Sound analysis, a neutral solid line is the sound now; a dashed
  line is where the current movement takes it; the band between them is amber where the heading is
  higher and blue where it is lower. Module hues appear only as the small dot in a panel's title.

### Identity colours

Every primitive family and every source kind has one hue, used wherever it appears: the dot on an
element card, the stripe on an instance, the dot on a relationship, the live mark on a parameter.
Families: oscillators pink, excitation magenta, physical green, filters teal, nonlinear red-orange,
spectral blue, pitch/time violet, time cyan, spatial green-teal, granular rose; control primitives
(envelopes) stay neutral. Sources: MIDI cyan, audio green, gesture magenta, context amber,
preference and latent violet. Hues are fixed; saturation and value adapt to the theme. Amber stays
"positive", blue "negative" on every signed bar.

### Play

Play shows the live spectrum and a draggable **Sound space** when a projection is available.
Use **Macros** to edit the current layer. Double-click a name to rename a control.
Empty layers and single-page navigation arrows stay hidden.

**Shape** shows the wave inputs declared by a runtime model. When no model reads wave
features, Play shows the nonzero columns of the fallback matrix. If neither applies,
the row disappears. Switching views preserves the eight host parameters `wf0`–`wf7`.
**Reset** resets all eight, including any hidden ones.

### Debug → Sound analysis

This view adds the element editors, measured changes, heading and control details.

- **Sound elements.** Each primitive that has a natural picture is drawn the way it sounds, and
  instances of the same primitive share one card (eight voices draw eight curves):

  | Primitive | Drawing | Handles |
  |---|---|---|
  | `control.adsr` | the envelope curve (A, D, S hold, R) | attack, decay + sustain, release |
  | `filter.biquad_lowpass` | RBJ magnitude response on a log frequency axis | cutoff (x), Q (y, dB) |
  | `osc.additive` | live partials (Hz, amplitude) of sounding voices | none (driven by notes) |
  | `time.modulated_delay` | echo train with feedback decay | none |
  | `spatial.stereo_width` | stereo wedge | none |
  | `time.fdn_reverb` | g^n decay to −60 dB | none |

  Curves use the parameters the runtime actually used in the last block (so modulation and
  velocity show), and the authored value where nothing reaches. Dragging a handle edits the
  authored value of every instance in the card at once, as one undoable change. Double-click opens
  the instance in the Instances view. Other primitives have no card; they are reached from Instances.
- **Sound** (top left). The whole output: its spectrum now (120 log bands, 30 Hz to 16 kHz) and,
  dashed, where its measured change is heading: the difference between a fast and a half-second
  average carried on for as long again. Beside it, the measured change of level, centroid, lows
  (< 250 Hz), mids and highs (> 4 kHz) over that half second. Everything here is measured output,
  never predicted.
- **Heading.** The heading is a step of 0.35 half-ranges along the direction the projected layer's
  controls moved in the last 1.5 s (by hand, automation or the sound space), or, with no recent
  movement, along the strongest direction `v1`. The step is clamped to the control ranges, mapped
  linearly through `J Dx` and clamped to the parameter ranges, starting from the live parameters.
  Element cards draw it as their dashed curve; the **Heading** panel lists, per primitive group, the
  parameter that moves most as a signed fraction of its range; the sound space draws it as a dashed
  amber arrow from the current point.
- **Sound space** (right). The selected X layer projected onto the two directions that change the
  sound most. With `J = M_K ⋯ M_l` the composed authored matrices (parameters × controls; clamps
  between layers are not modelled), `Dp` the parameter range widths and `Dx` the control half ranges,
  the normalised Jacobian is `J̃ = Dp⁻¹ J Dx` (rows without a range or locked are dropped). The two
  axes are the eigenvectors `v1, v2` of `J̃ᵀ J̃` with the largest eigenvalues (cyclic Jacobi), i.e.
  the right singular vectors of `J̃`. A control state `x` is drawn at `(v1·u, v2·u)` with
  `u = Dx⁻¹ (x − mid)`. Each axis says what share of the sound's change it carries (`λᵢ / Σλ`) and
  which parameters it moves most, in their own names. Arrows show where each control alone would
  move the sound. Dragging the dot moves `u` by `V Δp`, the smallest control change with that
  projection, clamped to the ranges; host-automatable controls are written with host gestures,
  deeper ones as one undoable change on release. A short trail and the A / B snapshots are drawn.
  The amber shading is how much one small step changes the sound at each point of the plane, from
  the current point with control and parameter clamps applied (finite differences of `Dp⁻¹ Δp`), so
  it fades where controls or parameters run out of range.
- **Shape** (above Controls): the eight wave feature knobs, host parameters `wf0`-`wf7` (tilt,
  attack, sustain, tail, noisiness, roughness, motion, width; `amo.wave-features/1`). Each is
  bipolar and relative: 0 is the loaded sound, and a turn asks for a move of that measured
  descriptor. The sound moves through the tensor space and other features may follow; the two words
  under each knob (blue end, amber end: darker/brighter, softer/sharper, decays/holds,
  shorter/longer, purer/noisier, smoother/rougher, steadier/moving, narrower/wider) name the
  measured direction, not a timbre promise. The title row shows the live tilt, and the Sound
  spectrum draws it as a dashed line: a least-squares fit of band level against log2 frequency over
  50 Hz - 10 kHz, weighted by (power / max)^0.25 as in `training/amo/wave_features.py` (the editor
  fits the 120 display bands, so it is close to, not identical with, the training measure). A sound
  without a compiler model reading `wave_feature` and without a `wave_features` matrix dims the
  knobs and says they do nothing; their values are still stored and automatable. Reset returns all
  eight to 0. Below 560 px of workspace height the direction words are dropped (the tooltips keep
  them).
- **Preferences:** the eight preference faders (`pref0`-`pref7`) were removed on 2026-12-05
  (Sinin: preference learning is frozen). The Shape row uses the full width.
- **Controls** (bottom): the first page of the selected layer's knobs, with user names and the
  learned order. Under each knob, one small square per primitive group (up to 12) shows what a
  positive turn of that control alone does to the group's most affected parameter, amber up, blue
  down, brighter for more (`Dp⁻¹ J Dx`, normalised over the page).

### Debug → Controls

The deep control surface: the layer's knobs on top (with the same per-group squares as Sound analysis), then
**Influence**, **Layer state** (every layer's live values as slim bars, the page marked; click a bar
to focus that control) and **XY** (two explicit axes).

**Influence** shows what the focused control reaches as controls a person can hold (Sinin,
2026-10-15: the old list of 58 "Voice n partial k frequency offset" rows was too engineering).
Parameter names are split into a pattern, a voice and an index ("Voice 3 partial 5 frequency
offset" is voice 3, index 5 of "Partial frequency offset"). Parameters that differ only by voice
share one row; rows that differ only by an index share one profile drawn as bars over that index.
A row is a bipolar fader, a profile is drawn by dragging across it, and a double-click removes what
the control does to that row. Every voice moves by the same amount, so voices keep their offsets.
An edit to the composed weight `w_d` changes the last matrix by the smallest amount that gives the
new weight: row `d` moves by `Δw · v / |v|²`, where `v` is the vector that reaches the last matrix
from the focused control (for a control in the last layer, exactly its own coefficient).

Panels use their whole height (Sinin, 2026-10-15: "尽可能充分利用UI，不要留下大片空白"). Influence rows
share the spare height (faders up to 54 px, profiles up to 150 px), and Layer state rows split the
panel between layers with wells spread across the width.

### Knobs, faders and values

Rotary controls are a recessed well with a raised cap and a 2 px pointer, a thin track and a value
arc that starts from zero on bipolar ranges (amber up, blue down). Linear sliders are a recessed
4 px groove with a neutral run (amber or blue from zero when bipolar) and a small raised cap. Values are quiet monospaced text under the control rather than boxed fields; double-click
to type. Parameter rows draw the authored value and, when the runtime is using a different value,
a band from authored to live in the colour of the strongest source reaching it.

### Live telemetry

The processor publishes, once per audio block and without locks, each instance's output peak, the
effective parameters the runtime used (`Runtime::effectiveParameters()`) and every layer's values.
The editor uses them only while blocks keep arriving; otherwise it shows authored values.

### Debug → Instances

- **Instances:** one card per primitive with its voices together ("Partials ×8"): family stripe,
  title, primitive, activation and one live level per voice. "All parameters" keeps the raw list.
  Cards share the list's height; a tall card adds a profile of the group's authored values as
  fractions of their ranges (averaged over voices), and "All parameters" shows every parameter in
  tensor order coloured by group.
- **Parameters:** one row per parameter of the selected primitive, named without the voice. A row
  moves every voice by the same amount (clamped to the range), so voices keep their offsets; rows
  whose voices differ say so. Time and frequency sliders are logarithmic, so short attacks and low
  frequencies are reachable (the minimum stays the authored minimum).
- **Relationships:** routing and modulation entries that target the selected primitive. Entries
  that differ only by voice share one row ("Pitch Hz > Partial 3 frequency offset ×8"), each with its
  source colour, a diverging weight bar and an editable coefficient that moves all of them together. "Add relationship" opens the form only when
  asked, so it no longer overlaps the list.

### Debug → Tensor

- **Control matrix:** a heat map of the selected layer's matrix, sources as columns and destinations as
  rows (named parameters on the last layer). Click a cell to select it and type its coefficient.
  Cells grow to fill the panel (rows up to 64 px, columns up to 160 px).
- **Capacity** takes the height its tiles need; **Reach** fills the rest of the column: per control,
  the summed size of its column (amber for what it raises, blue for what it lowers) and how many
  targets it has, with the matrix's coefficient count, largest value and density when there is room.
  Click a control to select its column.
- **Expert tools** opens the tensor value inspector, Apply / Export JSON, runtime model import, composition and
  the compiled inspection report. JSON is the last resort, not the main surface.

### Settings

**Appearance** covers theme, import, export, accent and palette. **Playing** covers
knob drag and the keyboard. **Sound library** shows the folder, sound count and refresh action.

### Debug → Audio engine

**This sound** shows DSP precision and capacity. **Audio engine** shows live sample rate,
block time, latency, active notes, state values and channel counts. **Play** returns to the
instrument. View IDs 0–4 retain their original meanings for saved sessions. Engine uses 5
and Sound analysis uses 6.

## AMO Centre

The home page is **WAV to Preset**. Direct import accepts multiple files. For **Compare
before saving**, drop one WAV. **Options** contains pitch, destination and preview export.
Progress, Cancel, pitch warnings and save confirmation stay on the page. Detailed logs live
under **Debug → Jobs**.

Numbered candidates follow the encoder's order. Each has a single note and the same
four-second phrase. **Debug → Show sound details** reveals structure names and estimates.
Only **Save preset** measures the selected construction's controls and writes it to the
library in comparison mode. **Discard previews** clears temporary files. Switching to
another page and back preserves the audition.

| Shortcut | Destination | Purpose |
|---|---|---|
| Ctrl+1 | WAV to Preset | Return home |
| Ctrl+2 | Debug → Import sound | Use a trained WAV model with a template and parameter bounds |
| Ctrl+3 | Debug → Datasets | Build a dataset and check a manifest |
| Ctrl+4 | Debug → Train | Train WAV recognition or the runtime compiler |
| Ctrl+5 | Debug → Evaluate | Measure reconstruction and write a report |
| Ctrl+6 | Debug → Jobs | View progress, logs and errors or cancel a job |
| Ctrl+7 | Debug → Settings | Set model paths, repository, Python and render host |
| Ctrl+8 | Debug → Preferences | Inspect the frozen preference tools |
| Ctrl+9 | Debug → Plugin assimilation | Inspect installed plugins and analyse their presets |

See the [Centre guide](../../apps/control-center/README.md#compare-a-single-wav) for the
CLI workflow and [training guide](../control-center/amo-training-system.md) for model roles.

## Decisions

1. Users can name X controls (Sinin, 2026-10-01: part of "full customisation").
2. Play respects a ranking already embedded in a sound. **Debug → Controls** exposes the
   order switch and ranking details. The local ranking trainer has been retired.
3. Visualise sound elements and the control space, not the whole graph (Sinin, 2026-10-14). The
   signal-graph centrepiece first proposed that day was dropped.
