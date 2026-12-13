# AMO Centre

AMO Centre opens on **WAV to Preset**. Drop a WAV to make a playable instrument.
Click **Open preset folder** to find saved sounds. **Options** contains sample pitch,
the save folder and the preview WAV switch.

**Debug** holds job logs, settings, model selection, training, evaluation, the older
template import and library tools. **Back to WAV to Preset** or Ctrl+1 returns to the
same audition. Ctrl+2 through Ctrl+9 still open the corresponding technical pages.

Why Python and Qt rather than JUCE: [CC-0001](../../docs/control-center/0001-app-stack.md).

## Run it

```bash
cd apps/control-center
python -m pip install -e ".[gui,test]"
alfa-cc-gui                 # the window
alfa-cc --help              # the same actions from a terminal
python -m pytest            # tests (no PyTorch needed)
```

For development with a different checkout, set **Debug → Settings → Repository folder**.
Training, the preference learner and a `.venv` with PyTorch inside it are found from there
(`alfa-cc settings --set repo_dir=~/src/Alfamedomega`). Run from source, nothing needs setting.

Development without touching system folders:

```bash
export ALFA_CC_HOME=/tmp/alfa/home
```

## What it does

| Area | Actions |
|---|---|
| **Debug → Datasets, Train, Evaluate, Import sound** | Build datasets, check manifests, train WAV recognition or runtime models, evaluate reconstruction and import editable tensor presets. [Training system guide](../../docs/control-center/amo-training-system.md). |
| **Debug → Preferences** (frozen) | Choose sample and preset folders, index them into weak text labels from file and folder names, and run the preference learner over them. Forget everything with one button. [preference-batch.md](../../docs/control-center/preference-batch.md). |
| **Debug → Plugin assimilation** | Find installed VST3 (and AU on macOS) instruments, open the ones you pick in a separate render host, find each preset's playable range, render it at Fast, Normal, Detailed or Unreasonable density and analyse the notes into a local timbre knowledge base. AAX can't be loaded outside Pro Tools; the page points to the VST3 or AU twin. [plugin-assimilation.md](../../docs/control-center/plugin-assimilation.md). |
| **Debug → Jobs** | One queue for all of the above, with progress, a live log and cancel. History survives restarts. |

## Compare a single WAV

On WAV to Preset, enable **Compare before saving**, then drop one
16/24/32-bit PCM or 32-bit floating-point WAV. Leave it off for direct batch conversion.
Use **Options → Sample pitch** to override automatic detection before dropping the file.
The manual range is C1 to C7 (MIDI 24–96). A failed file in a batch leaves successful
conversions in place. Check **Debug → Jobs** for the affected filenames.

- **Reference** plays the analysed excerpt (up to 2.4 s at 24 kHz).
- **Note** and **Phrase** play the 48 kHz eight-voice construction. Each phrase uses
  the same intervals and velocities, ending with a minor chord. Previews use RMS
  matching with peak headroom. The stored instrument keeps its original gain.
- Up to three sounds appear in encoder order. **Debug → Show sound details** reveals
  the synthesis families, MIDI note and detailed warnings. A pitch difference above
  half a semitone or an uncertain estimate prompts a listening check. Inharmonic sounds
  can trigger it.
- **Save preset** measures the selected construction's controls and adds it to the
  chosen folder. **Discard previews** removes the temporary files. Saved presets stay.
  Windows uses system WAV playback with a Stop button. Other systems open the WAV player.

To play the result, open the sound library in the plugin, select the preset under
**WAV import** and click **Load sound**. Reopen an existing library window to rescan.
If you chose a custom destination, match **Options → Save presets to** in Centre with
**Settings → Library folder** in the plugin.

### Command line

The same two steps are available from the repository root with the training Python
and native tensor library. Choose a new preview folder. Pick any generated numbered
JSON file in that folder, without needing to analyse the source again.

```bash
python -m training.amo wav-compare models/corpus-encoder/run3/model.pt note.wav --out audition
python -m training.amo wav-save audition/1.json --out presets --preview
```

The numbered JSON files are temporary candidate data. `wav-save` rebuilds the selected
instrument from that data and writes a new `.amo.json` preset. Keep the matching WAV
beside its JSON for `--preview`. The CLI leaves the audition folder in place.
Control measurement can take several minutes. If measurement reports a value error,
the preset is still saved without those controls and the job log includes a warning.

### Windows verification checklist

- Build the standalone app and VST3, then launch the packaged Centre. Check that the
  bundled encoder and native library work without setting a source checkout.
- Compare a float32 WAV. Start a phrase, interrupt it with another note and try **Stop**.
  Switch to **Debug → Jobs** and back. The same choices should still be available.
- Save a choice with **Save a preview WAV** enabled. Discard previews, reopen the
  plugin library and play the saved preset. Confirm the saved preview remains.
- Compare Harmonic Field and FIR Sculpt on Play. The former shows four Shape knobs,
  the latter none. Open **Debug → Sound analysis** to see all eight host controls.
  Return to Play and verify that the sound and host automation are unchanged.

## CLI examples

```bash
alfa-cc info                                          # paths, and whether training can run here
alfa-cc settings --set training_python=~/venvs/torch/bin/python
alfa-cc amo --repository . train-runtime events.json runtime.json
alfa-cc pref add ~/Samples && alfa-cc pref batch
alfa-cc plugins discover && alfa-cc plugins scan       # find and open installed instruments
alfa-cc plugins assimilate "Pigments" --density normal
alfa-cc jobs list
```

Plugin assimilation needs the render host, a small JUCE program in `render-host/`:

```bash
cmake -S render-host -B build-rh -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rh
export ALFA_RENDER_HOST=$PWD/build-rh/alfa_render_host_artefacts/Release/alfa-render-host
export ALFA_TEST_SYNTH=$PWD/build-rh/test-synth/alfa_test_synth_artefacts/Release/VST3/AlfaTestSynth.vst3
python -m pytest tests/test_assimilate.py    # the real-host test runs when both are set
```

## Layout

```
src/alfacc/
  settings.py    paths and settings.json
  jobs.py        background job queue with logs and progress
  amo.py         independent tensor training/data/evaluation jobs
  preference.py  libraries, index, labels, learner batches
  assimilate/    plugin discovery, range finding, densities, harvest jobs, analysis worker
  cli.py         alfa-cc
  gui/           alfa-cc-gui (PySide6): tensor_page.py holds WAV import and training pages,
                 app.py the window and Debug menu, widgets.py shared widgets
render-host/     alfa-render-host (JUCE console app) and AlfaTestSynth, a VST3 used in tests
tests/           pytest; fake_render_host.py stands in for the real render host
```

The core uses only the standard library. PySide6 is needed for the window only. The analysis
worker runs in the training Python and needs NumPy.
