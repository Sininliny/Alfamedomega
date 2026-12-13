Alfamedomega Suite (plugin + standalone + AMO Centre)
=====================================================

Install (Windows 10/11, 64-bit)
1. Unzip the whole archive into any folder (don't run it from inside the zip).
2. Double-click Install.bat. The first install downloads Python, PyTorch and a few other
   parts, about 400 MB, so it takes a few minutes.
   Windows will ask for administrator rights once: that is only to copy the VST3 plugin
   into C:\Program Files\Common Files\VST3. Click "Yes".
3. When the window says "Done." you're finished. You can delete the unzipped folder.

After installing
- Two icons appear on your desktop:
  Alfamedomega   the standalone synth (plays without a DAW; pick your audio device and
                 MIDI keyboard in its settings)
  AMO Centre     the control centre
- In your DAW (FL Studio, Ableton Live, Reaper, ...) rescan plugins and load
  Alfamedomega (VST3).

Turn a sample into a sound: WAV to Preset
1. Open AMO Centre. "WAV to Preset" is the first page; the model is already built in.
2. To listen before saving, check "Compare before saving" and
   drop one WAV. Leave it off to convert multiple files directly. The dashed box
   also opens a file picker. Use 16/24/32-bit PCM or 32-bit float WAV. Single-note
   one-shots work best: one note, a clean start, no reverb, no other instruments.
3. The pitch of the sample is detected automatically. If it's wrong, choose the sample's
   note under "Options > Sample pitch".
4. In Compare, listen to Reference (analysed excerpt), Note or Phrase (melody and chord).
   Pitch warnings are estimates. Choose "Save preset" to measure that sound's controls,
   or "Discard previews" to clear the temporary files. Only preview levels are matched.
5. In the plugin or standalone app, click the current sound name to open the library.
   If already open, close and reopen it. Select the preset under "WAV import" and
   click "Load sound".
   The preset files are saved in %APPDATA%\Alfamedomega\TensorPresets.

Everyday controls
- Play shows the Shape knobs connected to the current sound.
- Use Debug for sound analysis and engine details. Click Play to return.
- In AMO Centre use Debug > Jobs for logs and Debug > Settings to change the model.

Good to know
- This is not sample playback. The model looks for the closest sound that our own synth
  structures can make, then builds a playable preset from it. The more a sample sounds
  like a synth, the closer the result; voices, full songs and complex acoustic
  instruments only come out roughly similar.
- Very low notes (below about F#1 / MIDI 34) give weaker results.
- Conversion runs on the CPU. Measuring controls when saving can take several minutes.
- Start AMO Centre from its desktop or Start-menu shortcut.
- Uninstall: Start menu > Alfamedomega > Uninstall Alfamedomega. Presets you made are kept.

If something goes wrong, send a screenshot of the window to Sinin.
