"""mixnotes: log filterbank, harmonic stacking indices and the monophonic decoder (no torch needed)."""

import numpy as np

from training.amo.corpus import mixnotes as M
from training.amo.corpus import mixtargets as T


def test_filterbank_finds_the_pitch_of_a_sine():
    bank = M.log_filterbank()
    t = np.arange(M.N_FFT) / M.SR
    window = np.hanning(M.N_FFT + 1)[:-1]
    for midi in (45, 60, 81, 100):  # below ~MIDI 40 a 4096-point bin spans a semitone: harmonics decide
        spectrum = np.abs(np.fft.rfft(np.sin(2 * np.pi * M.midi_hz(midi) * t) * window))
        assert abs(M.LOW_MIDI + (spectrum @ bank).argmax() / M.PER_SEMITONE - midi) <= 1 / M.PER_SEMITONE


def test_harmonic_index_points_at_harmonics():
    index = M.harmonic_index()
    first = (T.PITCH_LOW - M.LOW_MIDI) * M.PER_SEMITONE
    assert index[M.HARMONICS.index(1), 0] == first
    assert index[M.HARMONICS.index(2), 0] == first + 12 * M.PER_SEMITONE
    assert (index <= M.LOG_BINS).all()


def test_decode_reads_back_a_roll():
    notes = [[0.2, 0.5, 40, 0.7], [0.9, 0.3, 52, 0.4], [1.5, 1.0, 47, 0.9]]
    roll = T.piano_roll(notes, M.mixsep.FRAMES)[..., :M.ROLL_USED]
    decoded = M.decode(roll)
    assert [n[2] for n in decoded] == [40, 52, 47]
    for got, want in zip(decoded, notes):
        assert abs(got[0] - want[0]) < 0.01 and abs(got[1] - want[1]) < 0.05 and abs(got[3] - want[3]) < 1e-6
    assert M.mixsep.note_f1(decoded, notes) == 1.0


def test_decode_poly_reads_back_overlapping_notes():
    notes = [[0.2, 1.0, 40, 0.7], [0.5, 0.5, 47, 0.4], [0.5, 0.3, 52, 0.9], [1.6, 0.4, 40, 0.5]]
    roll = T.piano_roll(notes, M.mixsep.FRAMES)[..., :M.ROLL_USED]
    decoded = M.decode_poly(roll)
    assert sorted(n[2] for n in decoded) == [40, 40, 47, 52]
    assert M.mixsep.note_f1(decoded, notes) == 1.0
