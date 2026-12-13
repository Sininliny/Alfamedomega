"""One-shot audition and DAW WAV import, including the actual polyphonic render path."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

from training.amo.corpus import audition, prepare, resynth_wav, wav_to_preset


def wav_bytes(tag, bits, data, extended=False):
    def chunk(name, body):
        return name + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)
    width = bits // 8
    fmt = struct.pack("<HHIIHH", 65534 if extended else tag, 1, 48000, 48000 * width, width, bits)
    if extended:
        fmt += struct.pack("<HHII", 22, bits, 4, tag) + bytes.fromhex("00001000800000aa00389b71")
    body = b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"JUNK", b"odd") + chunk(b"data", data)
    return chunk(b"RIFF", body)


class WavTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "音色.wav"

    def test_float_headroom_pcm_and_extensible(self):
        for tag, bits, data, value in [(3, 32, struct.pack("<f", -1.25), -1.25),
                                       (1, 32, struct.pack("<i", 1 << 30), .5),
                                       (1, 24, b"\0\0\xc0", -.5), (1, 16, b"\0\x40", .5)]:
            for extended in (False, True):
                self.path.write_bytes(wav_bytes(tag, bits, data, extended))
                audio, rate = resynth_wav.read_wav(self.path)
                self.assertEqual(rate, 48000)
                np.testing.assert_array_equal(audio, [[value, value]])

    def test_invalid_is_a_per_file_error(self):
        for data in (wav_bytes(3, 32, struct.pack("<f", float("nan"))),
                     wav_bytes(3, 32, b"bad"), wav_bytes(1, 16, b""),
                     wav_bytes(1, 8, b"no"), wav_bytes(1, 16, b"ab")[:-1]):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                resynth_wav.read_wav(self.path)

    def test_batch_continues_after_bad_file(self):
        self.path.write_bytes(wav_bytes(1, 8, b"no"))
        good = self.path.with_name("good.wav")
        good.write_bytes(wav_bytes(3, 32, np.sin(np.arange(48000) * .03).astype("<f4").tobytes()))
        info = {"input": str(good), "guessed_family": "sine_fm", "warnings": []}
        out = self.path.parent / "out"
        with mock.patch.object(resynth_wav, "Encoder", return_value=mock.Mock(typical_log_rms=-3)), \
                mock.patch.object(resynth_wav, "decode_wav", return_value={"construction": {}, "info": info}), \
                mock.patch.object(wav_to_preset, "make_preset", return_value={"preset": {}}), \
                mock.patch.object(wav_to_preset, "playable", return_value=True), redirect_stdout(io.StringIO()):
            status = wav_to_preset.main(["model.pt", str(self.path), str(good), "--out", str(out), "--no-controls"])
        self.assertEqual(status, 1)
        self.assertEqual(list(out.iterdir()), [out / "good.amo.json"])


class AuditionTests(unittest.TestCase):
    def test_melody_and_chord_are_in_separate_voice_rows(self):
        with mock.patch.object(audition, "NativeRuntime") as runtime:
            render = runtime.return_value.__enter__.return_value.render
            render.return_value = np.ones((100, 1))
            preset = {"performance": {"voice_capacity": 8, "release_seconds": .2}, "outputMix": [[0, 0, 1]]}
            audition.render(preset, 57, audition.PHRASE, 4)
            midi = render.call_args.kwargs["midi"]
            self.assertEqual(midi.shape, (4 * audition.RATE, 80))
            self.assertEqual(midi[0, 0], 220)
            self.assertEqual(midi[audition.RATE, 30], 440)
            self.assertEqual(midi[2 * audition.RATE, 2::10].sum(), 3)
            self.assertFalse(midi[-1].any())
            render.return_value = np.zeros((100, 1))
            with self.assertRaisesRegex(ValueError, "Silent"):
                audition.render(preset, 57, audition.PHRASE, 4)

    @unittest.skipUnless(prepare.LIB.is_file(), "alfa_tensor_c is not built")
    def test_compare_then_save_the_selected_sound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, out = root / "listen", root / "library"
            source = root / "source.wav"
            source.write_bytes(wav_bytes(3, 32, np.sin(np.arange(48000) * .03).astype("<f4").tobytes()))
            encoder = mock.Mock(typical_log_rms=-3)
            families = ["sine_fm", "saw_lowpass", "additive_sparse4"]

            def guess(x, cond, exclude):
                name = next(f for f in families if prepare.NAMES.index(f) not in exclude)
                mono, *_ = prepare.make_document(name, np.full(64, 0.5))
                values = {k: v["values"] for k, v in mono["tensors"].items()}
                values["assets"] = []
                index = prepare.NAMES.index(name)
                return index, values, np.eye(len(prepare.NAMES))[index]

            encoder.guess.side_effect = guess
            with mock.patch.object(wav_to_preset, "add_controls") as controls, \
                    mock.patch.object(resynth_wav, "read_wav", wraps=resynth_wav.read_wav) as read:
                report = audition.compare(encoder, source, stage, "57")
                read.assert_called_once()
                self.assertEqual([item["family"] for item in report["options"]], families)
                self.assertFalse(out.exists())
                controls.assert_not_called()
                with self.assertRaises(FileExistsError):
                    audition.compare(encoder, source, stage)
                for clip in ("reference.wav", "2.wav", "2-phrase.wav"):
                    with wave.open(str(stage / clip)) as stream:
                        y = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
                        self.assertGreater(np.max(y), 100)
                        self.assertLessEqual(np.abs(y.astype(float)).max(), 26215)
                source.unlink()
                choice = stage / "2.json"
                first = audition.save_choice(choice, out, preview=True)
                controls.assert_called_once()
                self.assertEqual(controls.call_args.args[2], "saw_lowpass")
                second = audition.save_choice(choice, out, workers=None)
                self.assertNotEqual(first, second)
                self.assertEqual((out / "source.preview.wav").read_bytes(), (stage / "2.wav").read_bytes())
                mono = json.loads(choice.read_text())["construction"]
                preset = json.loads(first.read_text())
                for name, tensor in mono["tensors"].items():
                    self.assertEqual(preset["tensors"][name]["values"], tensor["values"] * 8)
