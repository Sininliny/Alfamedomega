# Pitch normalisation before analysis

Sinin (2026-12-04): normalise the pitch of a note before the encoder analyses it, low
notes up and high notes down, then map the result back. Code: `pitchnorm.py`, used by
`resynth_wav.guess_wav` (so `wav-to-preset` and AMO Centre's WAV to Preset page).
Default `--pitch-normalize nearest`; `fixed:N` and `off` are there for comparisons.

## Why

The corpus encoder only heard notes 34..69, and only in four clusters
(`performance_for`: 36, 47, 58, 69, each ±2, clipped), so it heard
34-38, 45-49, 56-60 and 67-69 and never 39-44, 50-55, 61-66 or anything outside.
A C1 bass or a C6 lead used to be analysed at a note the model never saw.

## The math

Varispeed by `r = 2^(s/12)` is the time scaling `y(t) = x(r t)`: every frequency is
multiplied by `r`, every duration divided by `r`. For a construction `C` that plays `x`
at note `n`, define `Phi_r(C)` by scaling each coordinate with its unit:

| unit (native metadata) | under `Phi_f` | examples |
|---|---|---|
| Hz | `v * f` | cutoff, LFO rate, oscillator base, mode frequency |
| seconds, updates | `v / f` | ADSR times, T60, delay length |
| linear, ratio | `v` | gains, Q, drive, sustain, pan, feedback per loop |
| impulse area (one-sample impulse) | `v / f` | `excitation.impulse` amplitude |
| rotation input gain (modal) | `v * f` | `physical.modal_rotation.v1` gain |
| resonator input gain | `v * f^2` (small-angle) | `physical.resonator` gain |
| one-pole `d` | `d^f` | waveguide damping (corner ~ -ln d) |
| first-order allpass `c` | corner `w = 2 atan((1+c)/(1-c))` -> `f w` | phaser, dispersion |
| per-sample feedback | kept | `nonlinear.feedback_tanh` |

A routing/modulation coefficient carries `unit(target) / unit(source)`; the only
source with a unit is `midi[0]` (note frequency, Hz), so note-ratio projections stay and
an envelope-to-cutoff or FM depth scales like Hz.

Then `Phi_r(C)` at note `n + s` plays `y`, exactly for the power units in continuous
time, and approximately for the last four rows. The last three gain rows come from the
discrete sums standing for time integrals: a recursive filter fed every update adds
`1/dt` per integral, so the input gain picks up powers of the update period when time is
rescaled.

Analysis: pick `s`, varispeed the recording to `n + s`, let the encoder guess
`C' ~ Phi_r(C)`, return `Phi_{1/r}(C')`. The preview and the spectral distance are
rendered at the original note against the original recording.

`s` (nearest mode): the nearest trained note, ties to the smaller shift; the shift is
fractional so the analysis note is exactly that note with zero detune. With no clear
pitch there is no shift.

## Information limits

- Up-shift (low notes): partials above `Nyquist / r` of the 24 kHz analysis are lost.
- Down-shift (high notes): the 2.4 s analysis window covers `2.4 r` s of the recording,
  and the top of the band is empty when the recording's own band ends below
  `12 kHz / r`. A 44.1/48 kHz file is full up to about −10 semitones.
- Mapped-back Hz coordinates are clamped to 0.45 x 44.1 kHz for the preset; a preview
  that cannot run at 24 kHz is rendered with a 24 kHz clamp. Ring delays that grow
  past their history get a larger ring.
- The model's family bounds still clip its guess at the analysis note.

## Measurements (native runtime, 24 kHz, `test_amo_pitchnorm.py` + a full family sweep)

Multi-resolution log-spectral distance between `varispeed(render(C, n))` and
`render(Phi_r(C), n+s)`; "unmapped" renders `C` itself at `n+s`. The encoder's own
test-set median is 0.18. Down-shifts are compared below `r x Nyquist`.

| move | typical mapped | typical unmapped |
|---|---|---|
| 28 -> 36 | 0.02-0.08 (noise 0.17-0.24) | 0.12-1.1 |
| 40 -> 47 | 0.01-0.18 | 0.13-0.76 |
| 74 -> 58 | 0.06-0.2; saw family 0.2-0.43; noise 0.38-0.54 | 0.35-1.4 |
| 84 -> 69 | 0.02-0.22; saw family 0.29-0.54; noise 0.46-0.51 | 0.12-1.8 |

The saw residual is polyBLEP aliasing at high notes, which does not scale with pitch;
noise residuals are a different noise draw.

The pitch estimator now runs at the file's own rate with parabolic lag refinement and a
2.1 kHz ceiling (was 1 kHz at 24 kHz). On 195 family renders at notes 24-96 it misses
42 (inharmonic ring/FM/modal sounds, where "pitch" is ambiguous) against 97 before.

## Training

Nothing in the corpus changes for this. Because every analysis now lands on a trained
note, a later corpus could spend its notes on the analysis targets only (or fill the
gaps between clusters), which is a choice for the next generation run. The mix pipeline
(`mixstage2`) does not use it yet.
