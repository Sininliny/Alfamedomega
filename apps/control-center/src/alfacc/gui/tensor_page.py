"""AMO Centre pages for the Audio Tensor Space: one page per task, each asking only for its own inputs.

All work runs as durable jobs in a separate process (see ..amo). Results chain forward through
`win.amo_recent`: a built dataset fills the manifest fields, a trained WAV model fills Evaluate and
Import sound. Fields the user already filled are never overwritten.
"""
import json
from pathlib import Path
import sys

from PySide6.QtCore import Qt, QTemporaryDir, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget)

from ..amo import create_tensor_job, default_wav_preset_model, preset_library
from ..jobs import FINISHED
from .widgets import Page, PathField, button, card, label

STATUS = {"queued": "Queued", "running": "Working", "succeeded": "Completed", "failed": "Failed",
          "cancelled": "Cancelled", "interrupted": "Interrupted"}

# Separate model roles with separate data and budgets (docs/control-center/amo-training-system.md).
ROLES = [
    ("train", "WAV recognition", "wav_preset_learning", "model.pt", "PyTorch model (*.pt)",
     "Learns how a recording was constructed: the original preset before perturbation and the "
     "rendered variation. Needs a WAV manifest from Datasets."),
    ("train-runtime", "Runtime compiler", "runtime", "runtime-model.json", "JSON (*.json)",
     "Predicts tensor controls from MIDI, audio and context while playing. Exported as native "
     "weights the plugin can import."),
]


NAMES = {"wav_model": "WAV model", "recording": "Recording", "tensor_template": "Tensor template",
         "parameter_bounds": "Parameter bounds", "output": "Save as", "dataset_plan": "Dataset plan",
         "output_folder": "Output folder", "manifest": "Manifest", "report": "Save report as"}


def default_repository(win) -> str:
    return win.ctx.settings.repo_dir or str(Path(__file__).resolve().parents[5])


class JobPanel:
    """Status, progress and log tail of the latest job a page started."""

    def __init__(self, page: "AmoPage", compact=False):
        self.page = page
        self.compact = compact
        self.frame, lay = card()
        top = QHBoxLayout()
        self.status = label("No job started from this page yet.", "muted", wrap=True)
        top.addWidget(self.status, 1)
        self.cancel_btn = button("Cancel", self.cancel, tip="Stop cooperatively; training saves a checkpoint")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(not compact)
        top.addWidget(self.cancel_btn)
        if compact:
            self.frame.hide()
            self.cancel_btn.setToolTip("Stop this conversion")
        else:
            top.addWidget(button("Show in Jobs", self.show_in_jobs))
        lay.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(140)
        lay.addWidget(self.log)
        self.progress.hide()
        self.log.hide()
        self.job_id = None
        self._last_log = ""

    def track(self, job_id):
        self.job_id = job_id
        self._last_log = ""
        self.log.clear()
        self.progress.show()
        self.log.setVisible(not self.compact)
        self.refresh()

    def message(self, text: str, warn: bool = True):
        self.frame.show()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setObjectName("warn" if warn else "muted")
        self.status.setText(text)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def refresh(self):
        if not self.job_id:
            return
        jobs = self.page.ctx.jobs
        job = jobs.get(self.job_id)
        if not job:
            return
        state = job["status"]
        if self.compact:
            self._refresh_conversion(job)
            return
        text = jobs.read_log(self.job_id, tail=1000)
        if text != self._last_log:
            self.log.setPlainText(text)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
            self._last_log = text
        self.message(f"{job['title']}: {STATUS.get(state, state)}" + (f". {job['error']}" if job.get("error") else ""),
                     warn=state in ("failed", "interrupted"))
        self.cancel_btn.setEnabled(state not in FINISHED)
        progress = job.get("progress")
        if progress and progress[1] > 0:
            self.progress.setRange(0, progress[1])
            self.progress.setValue(progress[1] if state == "succeeded" else progress[0])
        elif state not in FINISHED:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(100 if state == "succeeded" else 0)
        if state == "succeeded" and job["id"] not in self.page.win.amo_finished:
            self.page.win.amo_finished.add(job["id"])
            self.page.finished(job)

    def _refresh_conversion(self, job):
        state = job["status"]
        done = state in FINISHED
        self.cancel_btn.setVisible(not done)
        self.cancel_btn.setEnabled(not done)
        self.progress.setVisible(not done)
        self.progress.setRange(0, 0)
        if done and job["id"] in self.page.win.amo_finished:
            return
        self.page.job_updated(job)
        if done:
            self.page.win.amo_finished.add(job["id"])
            if state == "succeeded":
                self.page.finished(job)

    def cancel(self):
        if self.job_id:
            self.page.ctx.jobs.cancel(self.job_id)
            self.message("Stopping…" if self.compact else
                         "Stopping. Training saves its last complete step to the checkpoint.", warn=False)

    def show_in_jobs(self):
        self.page.win.jobs_changed(self.job_id)


class AmoPage(Page):
    """A task page: a form card, one primary action, and the job panel underneath."""

    def __init__(self, win, title: str, subtitle: str):
        super().__init__(win, title, subtitle)
        self.panel = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.panel and self.panel.refresh())
        self.timer.start(500)

    def refresh(self):
        self.fill()
        if self.panel:
            self.panel.refresh()

    def fill(self):
        """Fill empty fields from results of earlier steps."""

    def form_card(self, heading: str, note: str = ""):
        frame, lay = card()
        lay.addWidget(label(heading, "h2"))
        if note:
            lay.addWidget(label(note, "muted", wrap=True))
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        lay.addLayout(form)
        self.lay.addWidget(frame)
        return form, lay

    def actions(self, lay, *buttons):
        row = QHBoxLayout()
        row.addStretch(1)
        for b in buttons:
            row.addWidget(b)
        lay.addLayout(row)

    def finish(self, compact=False):
        self.panel = JobPanel(self, compact)
        self.lay.addWidget(self.panel.frame)
        self.lay.addStretch(1)

    @property
    def job_id(self):
        return self.panel.job_id

    @property
    def progress(self):
        return self.panel.progress

    @property
    def log(self):
        return self.panel.log

    def recent(self, key: str, field):
        """Fill an empty field from the latest result of an earlier step."""
        value = self.win.amo_recent.get(key)
        if value and not field.text():
            field.setText(value)

    def require(self, **fields) -> dict | None:
        """Resolved paths by key, or None after naming the empty fields the way the form labels them."""
        missing = [NAMES.get(name, name.replace("_", " ")) for name, field in fields.items() if not field.text()]
        if missing:
            self.panel.message("Fill in: " + ", ".join(missing) + ".")
            return None
        return {name: str(Path(field.text()).expanduser().resolve()) for name, field in fields.items()}

    def run_task(self, action: str, arguments: list, **options) -> bool:
        try:
            job = create_tensor_job(self.ctx.jobs, default_repository(self.win), action, arguments,
                                    python=self.ctx.settings.resolved_training_python(), **options)
        except Exception as error:  # the service validates paths, roles and checkpoints
            self.panel.message(str(error))
            return False
        self.ctx.jobs.enqueue(job["id"])
        self.panel.track(job["id"])
        self.win.poll()
        return True

    def finished(self, job: dict):
        pass

    def job_updated(self, job: dict):
        pass


class ImportSoundPage(AmoPage):
    def __init__(self, win):
        super().__init__(win, "Import sound",
                         "Turn a recording into an editable tensor sound the plugin can open. The WAV model "
                         "predicts which primitives the template uses and their parameters, within the bounds you give.")
        form, lay = self.form_card("Recording to sound")
        self.model = PathField(filter="PyTorch model (*.pt)", placeholder="trained WAV recognition model")
        self.wav = PathField(filter="Audio (*.wav)", placeholder="the recording to import")
        self.template = PathField(filter="JSON (*.json)", placeholder="tensor template that names the primitives")
        self.bounds = PathField(filter="JSON (*.json)", placeholder="allowed parameter ranges")
        self.output = PathField(filter="JSON (*.json)", placeholder="new sound file", save=True)
        form.addRow("WAV model", self.model)
        form.addRow("Recording", self.wav)
        form.addRow("Tensor template", self.template)
        form.addRow("Parameter bounds", self.bounds)
        form.addRow("Save sound as", self.output)
        self.head = QComboBox()
        self.head.addItem("Original preset (before perturbation)", "primary_canonical")
        self.head.addItem("Rendered variation (as heard)", "secondary_rendered_instance")
        form.addRow("Recover", self.head)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(.01, .99)
        self.threshold.setSingleStep(.05)
        self.threshold.setValue(.5)
        self.threshold.setToolTip("A primitive is kept when its predicted presence is above this value")
        form.addRow("Presence threshold", self.threshold)
        self.rate = QDoubleSpinBox()
        self.rate.setRange(1000, 384000)
        self.rate.setDecimals(0)
        self.rate.setValue(48000)
        self.rate.setSuffix(" Hz")
        form.addRow("Render sample rate", self.rate)
        self.actions(lay, button("Import", self.start_import, "primary"))
        self.finish()

    def fill(self):
        self.recent("wav_model", self.model)

    def start_import(self):
        paths = self.require(wav_model=self.model, recording=self.wav, tensor_template=self.template,
                             parameter_bounds=self.bounds, output=self.output)
        if paths:
            self.run_task("import-wav", [*paths.values(), "--head", self.head.currentData(),
                                         "--mask-threshold", str(self.threshold.value()),
                                         "--sample-rate", str(self.rate.value())])


class DropArea(QFrame):
    """A large target that accepts dropped WAV files (and opens a file dialog when clicked)."""

    def __init__(self, on_files):
        super().__init__()
        self.on_files = on_files
        self.setObjectName("dropArea")
        self.setAcceptDrops(True)
        self.setMinimumHeight(154)
        self.setStyleSheet("#dropArea { border: 2px dashed palette(mid); border-radius: 10px; }"
                           "#dropArea[hover=\"true\"] { border-color: palette(highlight); }")
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        self.setCursor(Qt.PointingHandCursor)
        lay.addWidget(label("Drop WAV files here", "h2"), 0, Qt.AlignCenter)
        lay.addWidget(button("Choose files…", self.choose_files, "primary"), 0, Qt.AlignCenter)
        lay.addStretch(1)

    @staticmethod
    def _wavs(event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        return [u.toLocalFile() for u in urls if u.toLocalFile().lower().endswith(".wav")]

    def _hover(self, on):
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):
        if self._wavs(event):
            self._hover(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self._hover(False)

    def dropEvent(self, event):
        self._hover(False)
        files = self._wavs(event)
        if files:
            event.acceptProposedAction()
            self.on_files(files)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.choose_files()

    def choose_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose WAV samples", "", "Audio (*.wav)")
        if files:
            self.on_files(files)


def note_name(midi):
    pitch = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[midi % 12]
    return f"{pitch}{midi // 12 - 1} (MIDI {midi})"


class WavToPresetPage(AmoPage):
    """Drop samples, get presets: the bundled structure encoder guesses each sample's construction."""

    def __init__(self, win):
        super().__init__(win, "WAV to Preset", "Use a clean recording of one note, about 1–2 seconds long.")
        frame, lay = card()
        lay.setSpacing(12)
        self.drop = DropArea(self.convert)
        lay.addWidget(self.drop)
        row = QHBoxLayout()
        self.compare = QCheckBox("Compare before saving")
        self.compare.setToolTip("Try up to three sounds from one WAV. Leave off to save a batch directly.")
        row.addWidget(self.compare)
        row.addStretch(1)
        self.options = QWidget()
        self.options.hide()
        self.options_btn = QPushButton("Options")
        self.options_btn.toggled.connect(self.options.setVisible)
        self.options_btn.setCheckable(True)
        row.addWidget(self.options_btn)
        lay.addLayout(row)
        form = QFormLayout(self.options)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(16)
        self.folder = PathField(folder=True, placeholder="The plugin's sound library")
        self.note = QComboBox()
        self.note.addItem("Detect automatically", "auto")
        for midi in range(24, 97):
            self.note.addItem(note_name(midi), str(midi))
        form.addRow("Sample pitch", self.note)
        form.addRow("Save presets to", self.folder)
        self.preview = QCheckBox("Save a preview WAV")
        form.addRow("", self.preview)
        lay.addWidget(self.options)
        self.lay.addWidget(frame)
        self.session = None
        self.saving = None
        self.results = None
        self.save_buttons = []
        self.details = None
        self.finish(compact=True)

    def fill(self):
        if not self.folder.text():
            self.folder.setText(str(preset_library()))

    def model_path(self):
        saved = self.ctx.settings.extra.get("wav_preset_model")
        return Path(saved).expanduser() if saved else default_wav_preset_model(default_repository(self.win))

    def open_folder(self):
        self.fill()
        folder = Path(self.folder.text()).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def busy(self):
        job = self.ctx.jobs.get(self.job_id) if self.job_id else None
        if job and job["status"] not in FINISHED:
            self.panel.message("Wait for the current conversion to finish or cancel it first.")
            return True
        return False

    def convert(self, files):
        if self.session is not None and self.busy():
            return
        self.fill()
        model = self.model_path()
        if not model.is_file():
            self.panel.message("Model not found. Choose a model in Debug → Settings.")
            return
        if self.compare.isChecked() and len(files) != 1:
            self.panel.message("Drop one file to compare, or clear Compare for batch conversion.")
            return
        self.discard()
        if self.compare.isChecked():
            self.session = QTemporaryDir()
            if not self.session.isValid():
                self.panel.message(self.session.errorString())
                return
            self.audition = Path(self.session.path()) / "sounds"
            self.run_task("wav-compare", [str(model.resolve()), *files, "--out", str(self.audition),
                                          "--note", self.note.currentData()])
            return
        args = [str(model.resolve()), *files, "--out", str(Path(self.folder.text()).expanduser().resolve()),
                "--note", self.note.currentData()]
        if self.preview.isChecked():
            args.append("--preview")
        self.run_task("wav-to-preset", args)

    def finished(self, job):
        if job["params"].get("action") != "wav-compare":
            return
        try:
            report = json.loads((self.audition / "choices.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            self.panel.message(f"Cannot open previews: {error}")
            return
        self.results, lay = card()
        pitch = note_name(report["note"]).split()[0]
        heading = label(f"{report['source']}   ·   {pitch}", "h2", wrap=True)
        heading.setTextFormat(Qt.PlainText)
        lay.addWidget(heading)
        if any("no clear pitch" in warning for warning in report["warnings"]):
            lay.addWidget(label("Pitch unclear. Set the sample pitch under Options and try again.", "warn", wrap=True))
        elif report["warnings"]:
            lay.addWidget(label("Some sounds may be less accurate. See Debug → Show sound details.", "warn", wrap=True))
        self.details = label("", "muted", wrap=True)
        self.details.setTextFormat(Qt.PlainText)
        lines = [note_name(report["note"]), *report["warnings"]]
        for number, item in enumerate(report["options"], 1):
            row = QHBoxLayout()
            lines.append(f"{number}   {item['family']}   {item['warning']}")
            row.addWidget(label(f"Sound {number}", "h2"))
            if item["warning"]:
                row.addWidget(label("Check pitch", "warn"))
            row.addStretch(1)
            row.addWidget(button("Note", lambda checked=False, i=number: self.play(f"{i}.wav")))
            row.addWidget(button("Phrase", lambda checked=False, i=number: self.play(f"{i}-phrase.wav")))
            save = button("Save preset", lambda checked=False, i=number: self.save_choice(i), "primary")
            self.save_buttons.append(save)
            row.addWidget(save)
            lay.addLayout(row)
        self.details.setText("\n".join(lines))
        lay.addWidget(self.details)
        self.set_details(self.win.debug_details.isChecked())
        stop = button("Stop", self.stop)
        stop.setVisible(sys.platform == "win32")
        self.discard_button = button("Discard previews", self.discard)
        self.actions(lay, button("Reference", lambda: self.play("reference.wav")), stop, self.discard_button)
        self.feedback = label("", "muted", wrap=True)
        self.feedback.setTextFormat(Qt.PlainText)
        self.feedback.hide()
        lay.addWidget(self.feedback)
        self.lay.insertWidget(self.lay.indexOf(self.panel.frame), self.results)

    def set_details(self, visible):
        if self.details is not None:
            self.details.setVisible(visible)

    def job_updated(self, job):
        action = job["params"]["action"]
        done = job["status"] in FINISHED
        if not done:
            message = {"wav-compare": "Preparing sounds…", "wav-save": f"Saving sound {self.saving}…",
                       "wav-to-preset": "Making presets…"}[action]
            self.panel.message("Waiting…" if job["status"] == "queued" else message, warn=False)
        elif job["status"] == "succeeded":
            if action == "wav-to-preset":
                self.panel.message("Saved. Refresh the plugin library to play your presets.", warn=False)
            else:
                self.panel.frame.hide()
        elif job["status"] in ("failed", "interrupted"):
            self.panel.message("Could not finish. Check the WAV and save folder. See Debug → Jobs for details.")
        else:
            self.panel.message("Cancelled.", warn=False)
        if self.results is None or action != "wav-save":
            return
        for control in [*self.save_buttons, self.discard_button]:
            control.setEnabled(done)
        if job["status"] == "succeeded" and job["artifacts"]:
            message = f"Saved {Path(job['artifacts'][0]).name}. Refresh the plugin library to play it."
        else:
            self.feedback.hide()
            return
        self.feedback.setText(message)
        self.feedback.show()

    def play(self, name):
        path = self.audition / name
        if sys.platform == "win32":
            import winsound
            try:
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                return
            except RuntimeError:
                pass
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.panel.message(f"Could not play {path.name}. Check the system WAV player.")

    def stop(self):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(None, 0)

    def discard(self):
        if self.session is not None and self.busy():
            return
        if self.results is not None:
            self.stop()
            self.results.hide()
            self.results.deleteLater()
            self.results = None
            self.details = None
            self.save_buttons.clear()
        self.session = None

    def save_choice(self, number):
        if self.busy():
            return
        self.fill()
        self.saving = number
        args = [str(self.audition / f"{number}.json"), "--out", str(Path(self.folder.text()).expanduser().resolve())]
        if self.preview.isChecked():
            args.append("--preview")
        self.run_task("wav-save", args)


class DatasetsPage(AmoPage):
    def __init__(self, win):
        super().__init__(win, "Datasets",
                         "Render a controlled dataset through the native DSP, then check a manifest before training. "
                         "Checking reads the data and estimates memory; it starts no training.")
        form, lay = self.form_card("Build a controlled dataset",
                                   "The plan names original sounds, bounded perturbations and performances. "
                                   "Pick a new folder: existing datasets are never overwritten.")
        self.plan = PathField(filter="JSON (*.json)", placeholder="dataset plan, e.g. training/amo/examples/controlled-dataset-plan.json")
        self.folder = PathField(folder=True, placeholder="new dataset folder")
        form.addRow("Dataset plan", self.plan)
        form.addRow("Output folder", self.folder)
        self.actions(lay, button("Build dataset", self.build, "primary"))
        form, lay = self.form_card("Check a manifest",
                                   "Verifies hashes, splits by original sound, shapes and memory for one model role.")
        self.manifest = PathField(filter="JSON (*.json)", placeholder="manifest.json")
        self.category = QComboBox()
        for _, title, category, *_ in ROLES:
            self.category.addItem(title, category)
        form.addRow("Manifest", self.manifest)
        form.addRow("Model role", self.category)
        self.actions(lay, button("Check manifest", self.check, "primary"))
        self.finish()

    def fill(self):
        self.recent("manifest", self.manifest)

    def build(self):
        paths = self.require(dataset_plan=self.plan, output_folder=self.folder)
        if paths and self.run_task("build-dataset", [paths["dataset_plan"], paths["output_folder"]]):
            self.win.amo_recent["pending_manifest"] = str(Path(paths["output_folder"]) / "manifest.json")

    def finished(self, job: dict):
        pending = self.win.amo_recent.pop("pending_manifest", None)
        if pending and Path(pending).is_file():
            self.win.amo_recent["manifest"] = pending
            self.manifest.setText(pending)

    def check(self):
        paths = self.require(manifest=self.manifest)
        if paths:
            self.run_task("preflight", [paths["manifest"], "--category", self.category.currentData()])


class TrainPage(AmoPage):
    def __init__(self, win):
        super().__init__(win, "Train",
                         "Four separate models with separate data and budgets. Training runs in its own process "
                         "with the Python chosen in Settings, and can be cancelled and resumed.")
        form, lay = self.form_card("Model")
        self.role = QComboBox()
        for action, title, *_ in ROLES:
            self.role.addItem(title, action)
        self.role.currentIndexChanged.connect(self.role_changed)
        form.addRow("Role", self.role)
        self.about = label("", "muted", wrap=True)
        form.addRow("", self.about)
        self.manifest = PathField(filter="JSON (*.json)", placeholder="training manifest")
        self.output = PathField(placeholder="where to save the trained model", save=True)
        self.checkpoint = PathField(filter="Checkpoint (*.pt)", placeholder="optional; defaults to OUTPUT.checkpoint.pt",
                                    save=True)
        self.resume = QCheckBox("Resume from the checkpoint")
        form.addRow("Manifest", self.manifest)
        form.addRow("Save model as", self.output)
        form.addRow("Checkpoint", self.checkpoint)
        form.addRow("", self.resume)
        self.start_btn = button("Start training", self.train, "primary")
        self.actions(lay, self.start_btn)
        self.finish()
        self.role_changed()

    def role_changed(self, *_):
        action, title, category, filename, filt, about = ROLES[self.role.currentIndex()]
        self.about.setText(about)
        self.output.filter = filt
        self.output.edit.setPlaceholderText(f"where to save the trained model, e.g. {filename}")

    def set_role(self, action: str):
        self.role.setCurrentIndex(next(i for i, r in enumerate(ROLES) if r[0] == action))

    def fill(self):
        self.recent("manifest", self.manifest)

    def train(self):
        paths = self.require(manifest=self.manifest, output=self.output)
        if not paths:
            return
        action = ROLES[self.role.currentIndex()][0]
        checkpoint = self.checkpoint.text() or None
        if self.run_task(action, [paths["manifest"], paths["output"]], checkpoint=checkpoint,
                         resume=self.resume.isChecked()):
            self.pending = (action, paths["output"])

    def finished(self, job: dict):
        action, output = getattr(self, "pending", (None, None))
        if action == "train" and output:
            self.win.amo_recent["wav_model"] = output


class EvaluatePage(AmoPage):
    def __init__(self, win):
        super().__init__(win, "Evaluate",
                         "Measure how well a WAV model reconstructs held-out sounds through the native DSP. "
                         "The report lists canonical and rendered-instance errors per sound.")
        form, lay = self.form_card("Native reconstruction")
        self.model = PathField(filter="PyTorch model (*.pt)", placeholder="trained WAV recognition model")
        self.manifest = PathField(filter="JSON (*.json)", placeholder="manifest with a validation split")
        self.report = PathField(filter="JSON (*.json)", placeholder="report file to write", save=True)
        form.addRow("WAV model", self.model)
        form.addRow("Manifest", self.manifest)
        form.addRow("Save report as", self.report)
        self.actions(lay, button("Evaluate", self.evaluate, "primary"))
        self.finish()

    def fill(self):
        self.recent("wav_model", self.model)
        self.recent("manifest", self.manifest)

    def evaluate(self):
        paths = self.require(wav_model=self.model, manifest=self.manifest, report=self.report)
        if paths:
            self.run_task("evaluate-wav", list(paths.values()))
