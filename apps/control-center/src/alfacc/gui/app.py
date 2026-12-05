"""alfa-cc-gui: the AMO Centre window (PySide6).

A thin layer over the core: every button creates a job or calls the model store, so the GUI and
the CLI always agree. Jobs run one at a time in the background; the window polls their records.
"""

import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
                               QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSlider, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import __version__, jobs
from ..assimilate.harvest import create_assimilation_job, create_scan_job, host_formats
from ..assimilate.plans import DENSITIES, estimate
from ..context import Context
from ..preference import CATEGORIES, create_batch_job, reset_learning
from .theme import TOKENS, stylesheet
from .widgets import Page, PathField, button, card, label
from .tensor_page import DatasetsPage, EvaluatePage, ImportSoundPage, RankControlsPage, TrainPage, WavToPresetPage

STATUS_TEXT = {jobs.QUEUED: "Queued", jobs.RUNNING: "Running", jobs.SUCCEEDED: "Done",
               jobs.FAILED: "Failed", jobs.CANCELLED: "Cancelled", jobs.INTERRUPTED: "Interrupted"}


# ---------------------------------------------------------------------- small widgets

def item(text, align_right=False, mono=False) -> QTableWidgetItem:
    it = QTableWidgetItem(str(text))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if mono:
        it.setFont(QFont("IBM Plex Mono"))
    return it


def table(headers: list) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setHighlightSections(False)
    return t


def ago(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso).astimezone()
    except ValueError:
        return iso
    return dt.strftime("%Y-%m-%d %H:%M")



# ---------------------------------------------------------------------- Preference learning

class PreferencePage(Page):
    def __init__(self, win):
        super().__init__(win, "Preference learning",
                         "Teach Alfamedomega your taste from sample and preset folders you choose. "
                         "File and folder names become labels such as “warm”, “airy” or “dark”, and "
                         "the learner maps them to sounds. Everything stays on this computer.")
        f, lay = card()
        head = QHBoxLayout()
        head.addWidget(label("Libraries", "h2"))
        head.addStretch(1)
        head.addWidget(button("Add folder…", self.add))
        self.remove_btn = button("Remove", self.remove)
        head.addWidget(self.remove_btn)
        lay.addLayout(head)
        self.libs = table(["Use", "Name", "Folder"])
        self.libs.setMinimumHeight(150)
        self.libs.itemChanged.connect(self.toggled)
        self.libs.itemSelectionChanged.connect(
            lambda: self.remove_btn.setEnabled(bool(self.libs.selectionModel().selectedRows())))
        lay.addWidget(self.libs)
        self.lay.addWidget(f)

        f, lay = card()
        head = QHBoxLayout()
        head.addWidget(label("What it has learned from", "h2"))
        head.addStretch(1)
        head.addWidget(button("Forget everything…", self.forget, "danger",
                              "Delete the index, behaviour log and learned profiles"))
        self.batch_btn = button("Run batch", self.batch, "primary",
                                "Index the libraries, then run the preference learner")
        head.addWidget(self.batch_btn)
        lay.addLayout(head)
        self.summary = label("", "muted", wrap=True)
        lay.addWidget(self.summary)
        self.labels = label("", "", wrap=True)
        self.labels.setTextFormat(Qt.RichText)
        lay.addWidget(self.labels)
        self.learner = label("", "muted", wrap=True)
        lay.addWidget(self.learner)
        head = QHBoxLayout()
        head.addStretch(1)
        head.addWidget(button("Tag or label files…", self.annotate,
                              tip="Add your own tags, a description or hand labels to sound files"))
        lay.addLayout(head)
        self.lay.addWidget(f)

        # Behaviour learning: strictly opt-in, per kind of data (preference design, section 7.1).
        f, lay = card()
        lay.addWidget(label("Learn from how I play", "h2"))
        lay.addWidget(label("Off unless you turn it on. The plugin reads these switches too, and the "
                            "learner stops using a kind of data the moment it is off, including what "
                            "was recorded before.", "muted", wrap=True))
        self.learn = QCheckBox("Learn from how I play")
        self.learn.toggled.connect(self.consent_changed)
        lay.addWidget(self.learn)
        self.cats = {}
        sub = QVBoxLayout()
        sub.setContentsMargins(26, 0, 0, 0)
        for name, text in CATEGORIES.items():
            cb = QCheckBox(f"{name.capitalize()}: {text}")
            cb.toggled.connect(self.consent_changed)
            sub.addWidget(cb)
            self.cats[name] = cb
        lay.addLayout(sub)
        row = QHBoxLayout()
        row.addWidget(label("Personalization"))
        self.personal = QSlider(Qt.Horizontal)
        self.personal.setRange(0, 100)
        self.personal.setToolTip("How strongly your taste steers Generate and Randomize nearby")
        self.personal.sliderReleased.connect(self.consent_changed)
        row.addWidget(self.personal, 1)
        self.personal_val = label("", "muted")
        self.personal.valueChanged.connect(lambda v: self.personal_val.setText(f"{v}%"))
        row.addWidget(self.personal_val)
        lay.addLayout(row)
        self.lay.addWidget(f)

        f, lay = card()
        head = QHBoxLayout()
        head.addWidget(label("What's learned", "h2"))
        head.addStretch(1)
        head.addWidget(button("Reset learning…", self.reset, "danger",
                              "Forget the learned model and the behaviour log; your libraries stay"))
        lay.addLayout(head)
        self.explain = label("", "", wrap=True)
        lay.addWidget(self.explain)
        self.lay.addWidget(f)
        self.lay.addStretch(1)
        self._filling = False
        self.refresh()

    def refresh(self):
        p = self.ctx.prefs
        libs = p.libraries()
        self._filling = True
        c = p.consent()
        self.learn.setChecked(c["learn"])
        for name, cb in self.cats.items():
            cb.setChecked(c["categories"][name])
            cb.setEnabled(c["learn"])
        self.personal.setValue(round(c["personalization"] * 100))
        self.personal_val.setText(f"{self.personal.value()}%")
        lines = p.explain()
        self.explain.setText("\n".join(lines) if lines else
                             "Nothing learned yet. Run a batch to see what the learner takes from "
                             "your libraries and, if you allow it, from how you play.")
        self.libs.setRowCount(len(libs))
        for r, lib in enumerate(libs):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            use.setCheckState(Qt.Checked if lib.get("enabled", True) else Qt.Unchecked)
            use.setData(Qt.UserRole, lib["path"])
            self.libs.setItem(r, 0, use)
            self.libs.setItem(r, 1, item(lib["label"]))
            self.libs.setItem(r, 2, item(lib["path"]))
        self.libs.resizeColumnsToContents()
        self._filling = False
        self.remove_btn.setEnabled(bool(self.libs.selectionModel().selectedRows()))
        self.batch_btn.setEnabled(any(lib.get("enabled", True) for lib in libs))

        voc = p.vocabulary()
        s = voc["summary"]
        if s:
            self.summary.setText(
                f"{s['files']} sounds in {s['libraries']} "
                f"{'library' if s['libraries'] == 1 else 'libraries'}, {s['labelled_files']} with name "
                f"labels, {s['labels']} distinct labels. Indexed {ago(s['scanned_at'])}. "
                f"Learned profiles: {len(p.profiles())}.")
            chips = " ".join(
                f"<span style='color:{TOKENS['accent']}'>{k}</span>"
                f"<span style='color:{TOKENS['text2']}'>&nbsp;{v}</span>&nbsp;&nbsp;"
                for k, v in list(voc["labels"].items())[:40])
            self.labels.setText(chips)
        else:
            self.summary.setText("Nothing indexed yet. Add a folder and run a batch.")
            self.labels.setText("")
        learner = self.ctx.settings.resolved_preference_learner()
        self.learner.setText(f"Learner: {learner}" if learner else
                             "The preference learner wasn't found, so a batch indexes your libraries "
                             "and stops there. Set the repository folder in Settings.")

    def toggled(self, it: QTableWidgetItem):
        if self._filling or it.column() != 0:
            return
        self.ctx.prefs.set_enabled(Path(it.data(Qt.UserRole)), it.checkState() == Qt.Checked)
        self.refresh()

    def add(self):
        path = QFileDialog.getExistingDirectory(self, "Choose a sample or preset folder", str(Path.home()))
        if path:
            try:
                self.ctx.prefs.add_library(Path(path))
            except ValueError as e:
                self.win.error(str(e))
            self.refresh()

    def remove(self):
        rows = self.libs.selectionModel().selectedRows()
        if rows:
            self.ctx.prefs.remove_library(Path(self.libs.item(rows[0].row(), 0).data(Qt.UserRole)))
            self.refresh()

    def batch(self):
        try:
            job = create_batch_job(self.ctx.jobs, self.ctx.home, self.ctx.settings.resolved_preference_learner())
        except ValueError as e:
            return self.win.error(str(e))
        self.start(job)

    def consent_changed(self, *_):
        if self._filling:
            return
        learn = self.learn.isChecked()
        was = self.ctx.prefs.consent()["learn"]
        cats = None if learn and not was else {n: cb.isChecked() for n, cb in self.cats.items()}
        self.ctx.prefs.set_consent(learn, cats, self.personal.value() / 100)
        self.refresh()

    def reset(self):
        box = QMessageBox(QMessageBox.Warning, "Reset learning",
                          "Forget the learned model and delete the behaviour log? Your libraries, "
                          "their index and your own tags and labels stay.", parent=self)
        box.addButton("Reset", QMessageBox.DestructiveRole)
        drop_all = box.addButton("Reset and drop examples", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        if box.buttonRole(box.clickedButton()) != QMessageBox.DestructiveRole:
            return
        try:
            msg = reset_learning(self.ctx.prefs, self.ctx.settings.resolved_preference_learner(),
                                 box.clickedButton() is drop_all)
        except (RuntimeError, OSError) as e:
            return self.win.error(str(e))
        self.win.statusBar().showMessage(msg, 6000)
        self.refresh()

    def annotate(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose sound files", str(Path.home()),
                                                "Audio (*.wav *.aif *.aiff *.flac *.mp3 *.ogg)")
        if not paths:
            return
        notes = self.ctx.prefs.annotations()
        first = notes.get(str(Path(paths[0]).resolve()), {})
        dlg = QDialog(self)
        dlg.setWindowTitle("Tag or label files")
        form = QFormLayout(dlg)
        form.addRow(label(f"{len(paths)} file{'s' if len(paths) > 1 else ''}: "
                          + ", ".join(Path(x).name for x in paths[:3]) + ("…" if len(paths) > 3 else ""),
                          "muted", wrap=True))
        tags = QLineEdit(", ".join(first.get("tags", [])))
        tags.setPlaceholderText("e.g. pad, evolving, 90s")
        labels_ = QLineEdit(", ".join(first.get("labels", [])))
        labels_.setPlaceholderText("words you'd search for: warm, airy, dark")
        desc = QLineEdit(first.get("description", ""))
        form.addRow("Tags", tags)
        form.addRow("Hand labels", labels_)
        form.addRow("Description", desc)
        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() != QDialog.Accepted:
            return
        split = (lambda t: [w for w in t.split(",")])
        for path in paths:
            self.ctx.prefs.annotate(Path(path), split(tags.text()), desc.text(), split(labels_.text()))
        self.win.statusBar().showMessage("Saved. The next batch uses these words.", 5000)

    def forget(self):
        if QMessageBox.question(self, "Forget everything",
                                "Delete the library index, the behaviour log and every learned "
                                "profile? Your sample folders are not touched.") == QMessageBox.Yes:
            self.ctx.prefs.forget()
            self.refresh()


# ---------------------------------------------------------------------- Plugins

class PluginsPage(Page):
    """Local Plugin Assimilation: pick installed instruments, render their presets, learn timbres."""

    def __init__(self, win):
        super().__init__(win, "Plugin assimilation",
                         "Learn the sounds of instruments you already own. Each preset is played "
                         "across its playable range, and the recordings are analysed into timbre "
                         "features on this computer. Audio is deleted after analysis unless you keep it.")
        f, lay = card()
        head = QHBoxLayout()
        head.addWidget(label("Installed plugins", "h2"))
        head.addStretch(1)
        head.addWidget(button("Find plugins", self.discover, tip="Look in the standard plugin folders"))
        self.scan_btn = button("Open selected", self.scan, "primary",
                               "Open each ticked plugin in a separate process and list its presets")
        head.addWidget(self.scan_btn)
        lay.addLayout(head)
        self.files = table(["Use", "Plugin", "Format", "Status"])
        self.files.setMinimumHeight(180)
        lay.addWidget(self.files)
        self.host_note = label("", "muted", wrap=True)
        lay.addWidget(self.host_note)
        self.lay.addWidget(f)

        f, lay = card()
        head = QHBoxLayout()
        head.addWidget(label("Assimilate", "h2"))
        head.addStretch(1)
        head.addWidget(button("Forget this plugin…", self.forget, "danger",
                              "Delete the ranges and features learned from this plugin"))
        lay.addLayout(head)
        row = QHBoxLayout()
        self.plugin = QComboBox()
        self.plugin.currentIndexChanged.connect(self.fill_presets)
        row.addWidget(label("Instrument"))
        row.addWidget(self.plugin, 1)
        lay.addLayout(row)
        self.presets = table(["Use", "Preset", "Range", "Status"])
        self.presets.setMinimumHeight(200)
        self.presets.itemChanged.connect(lambda _it: self.update_estimate())
        lay.addWidget(self.presets)
        row = QHBoxLayout()
        row.addWidget(label("Density"))
        self.density = QComboBox()
        for d in DENSITIES.values():
            self.density.addItem(d.label, d.name)
        self.density.setCurrentIndex(1)
        self.density.currentIndexChanged.connect(lambda _i: self.update_estimate())
        row.addWidget(self.density)
        self.keep_audio = QCheckBox("Keep audio")
        row.addWidget(self.keep_audio)
        row.addStretch(1)
        self.start_btn = button("Start", self.assimilate, "primary",
                                "Find each preset's playable range, then render and analyse it")
        row.addWidget(self.start_btn)
        lay.addLayout(row)
        self.estimate = label("", "muted", wrap=True)
        lay.addWidget(self.estimate)
        self.lay.addWidget(f)
        self.lay.addStretch(1)
        self._filling = False
        self.refresh()

    # -- installed plugin files

    def refresh(self):
        store = self.ctx.assimilation
        cat = store.catalog()
        host = self.ctx.render_host
        self.host_note.setText(
            f"Render host: {host}. VST3 plugins open on every system and Audio Units on macOS. "
            "AAX plugins only open in Pro Tools, so use the VST3 or AU version of the same instrument."
            if host else "The render host (alfa-render-host) wasn't found. Set it in Settings.")
        self._filling = True
        files = cat["files"]
        failed = cat.get("failed", {})
        scanned = {p["file"] for p in cat["plugins"].values()}
        self.files.setRowCount(len(files))
        for r, fl in enumerate(files):
            use = QTableWidgetItem()
            flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
            use.setFlags(flags | Qt.ItemIsUserCheckable if fl["loadable"] else flags)
            use.setCheckState(Qt.Checked if fl["loadable"] and fl["path"] not in scanned else Qt.Unchecked)
            use.setData(Qt.UserRole, fl["path"])
            self.files.setItem(r, 0, use)
            self.files.setItem(r, 1, item(fl["name"]))
            self.files.setItem(r, 2, item(fl["format"]))
            if fl["path"] in failed:
                status = "Failed to open: " + failed[fl["path"]]["error"]
            elif fl["path"] in scanned:
                status = "Opened"
            elif fl["loadable"]:
                status = "Can open"
            else:
                status = fl["reason"] + (" (a loadable version is installed)" if fl["twin"] else "")
            self.files.setItem(r, 3, item(status))
        self.files.resizeColumnsToContents()
        self._filling = False
        self.scan_btn.setEnabled(bool(host) and any(fl["loadable"] for fl in files))

        current = self.plugin.currentData()
        self.plugin.blockSignals(True)
        self.plugin.clear()
        for p in sorted(store.instruments(), key=lambda p: p["name"].lower()):
            self.plugin.addItem(f"{p['name']} ({p['format']}, {p.get('vendor', '')})", p["uid"])
        if current:
            self.plugin.setCurrentIndex(max(0, self.plugin.findData(current)))
        self.plugin.blockSignals(False)
        self.fill_presets()

    def discover(self):
        host = self.ctx.render_host
        try:
            formats = host_formats(host) if host else ["VST3"]
        except RuntimeError as e:
            return self.win.error(f"The render host didn't start: {e}")
        self.ctx.assimilation.discover(formats, self.ctx.plugin_folders())
        self.refresh()

    def scan(self):
        files = [self.files.item(r, 0).data(Qt.UserRole) for r in range(self.files.rowCount())
                 if self.files.item(r, 0).checkState() == Qt.Checked]
        try:
            job = create_scan_job(self.ctx.jobs, self.ctx.home, self.ctx.render_host, files)
        except ValueError as e:
            return self.win.error(str(e))
        self.start(job)

    # -- presets of one instrument

    def _plugin(self):
        uid = self.plugin.currentData()
        return self.ctx.assimilation.catalog()["plugins"].get(uid) if uid else None

    def fill_presets(self, *_):
        plugin = self._plugin()
        store = self.ctx.assimilation
        refs = store.presets_for(plugin) if plugin else []
        res = store.results(plugin) if plugin else {}
        self._filling = True
        self.presets.setRowCount(len(refs))
        for r, ref in enumerate(refs):
            got = res.get(ref.key, {})
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            use.setCheckState(Qt.Unchecked if got.get("status") in ("silent", "unusable") else Qt.Checked)
            use.setData(Qt.UserRole, ref.key)
            self.presets.setItem(r, 0, use)
            self.presets.setItem(r, 1, item(ref.name if not ref.category else f"{ref.category}/{ref.name}"))
            rng = got.get("range", "")
            if rng:
                rng += "  pitched" if got.get("pitched") else "  unpitched"
            self.presets.setItem(r, 2, item(rng))
            status = got.get("status", "")
            if status == "harvested":
                d = DENSITIES.get(got.get("density"))
                status = f"Learned, {got.get('renders', 0)} notes" + (f" ({d.label})" if d else "")
            else:
                status = {"": "Not yet", "ranged": "Range found", "silent": "Silent, skipped",
                          "unusable": "No usable keys, skipped",
                          "failed": "The plugin failed on this preset"}.get(status, status)
            self.presets.setItem(r, 3, item(status))
        self.presets.resizeColumnsToContents()
        self._filling = False
        self.update_estimate()

    def chosen_presets(self) -> list:
        return [self.presets.item(r, 0).data(Qt.UserRole) for r in range(self.presets.rowCount())
                if self.presets.item(r, 0).checkState() == Qt.Checked]

    def update_estimate(self):
        if self._filling:
            return
        d = DENSITIES[self.density.currentData()]
        n = len(self.chosen_presets())
        self.estimate.setText(f"{d.label}: {d.summary}. {n} presets: {estimate(n, d).text()} "
                              "(before playable ranges are known).")
        self.start_btn.setEnabled(bool(n and self.ctx.render_host))

    def assimilate(self):
        plugin = self._plugin()
        if plugin is None:
            return
        d = DENSITIES[self.density.currentData()]
        if d.name == "unreasonable" and QMessageBox.question(
                self, "Unreasonable density",
                "This renders every playable key at 8 velocities and 3 note lengths, and can take "
                "hours per preset. Start it?") != QMessageBox.Yes:
            return
        try:
            job = create_assimilation_job(self.ctx.jobs, self.ctx.home, plugin["uid"], d,
                                          self.ctx.render_host, self.ctx.python,
                                          self.ctx.settings.resolved_descriptor(),
                                          self.chosen_presets(), self.keep_audio.isChecked())
        except ValueError as e:
            return self.win.error(str(e))
        self.start(job)

    def forget(self):
        plugin = self._plugin()
        if plugin and QMessageBox.question(
                self, "Forget this plugin",
                f"Delete the ranges and timbre features learned from {plugin['name']}? The plugin "
                "itself is not touched.") == QMessageBox.Yes:
            self.ctx.assimilation.forget(plugin)
            self.refresh()


# ---------------------------------------------------------------------- Jobs

class JobsPage(Page):
    def __init__(self, win):
        super().__init__(win, "Jobs", "Training, exports, imports and preference batches, one at a time.")
        self.table = table(["Job", "Status", "Progress", "Started", "Finished"])
        self.table.setMinimumHeight(200)
        self.table.itemSelectionChanged.connect(self.show_log)
        self.lay.addWidget(self.table)
        row = QHBoxLayout()
        self.detail = label("", "muted", wrap=True)
        row.addWidget(self.detail, 1)
        self.cancel_btn = button("Cancel", self.cancel, "danger")
        row.addWidget(self.cancel_btn)
        self.lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(240)
        self.log.setMaximumBlockCount(5000)
        self.lay.addWidget(self.log, 1)
        self.ids = []
        self.refresh()

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.ids[rows[0].row()] if rows and rows[0].row() < len(self.ids) else None

    def select(self, job_id):
        if job_id in self.ids:
            self.table.selectRow(self.ids.index(job_id))

    def refresh(self):
        keep = self.selected()
        all_jobs = self.ctx.jobs.list()[:200]
        self.ids = [j["id"] for j in all_jobs]
        self.table.setRowCount(len(all_jobs))
        for r, j in enumerate(all_jobs):
            self.table.removeCellWidget(r, 2)
            self.table.setItem(r, 0, item(j["title"]))
            st = item(STATUS_TEXT.get(j["status"], j["status"]))
            color = {jobs.RUNNING: TOKENS["mod"], jobs.FAILED: TOKENS["warn"],
                     jobs.INTERRUPTED: TOKENS["warn"], jobs.SUCCEEDED: TOKENS["ok"]}.get(j["status"])
            if color:
                st.setForeground(QColor(color))
            self.table.setItem(r, 1, st)
            prog = j.get("progress")
            n_steps = max(1, len(j["steps"]))
            if j["status"] == jobs.RUNNING:
                bar = QProgressBar()
                if prog:
                    bar.setRange(0, prog[1])
                    bar.setValue(prog[0])
                    bar.setFormat(f"{prog[0]}/{prog[1]}  · step {j['current_step'] + 1}/{n_steps}")
                else:
                    bar.setRange(0, 0)  # busy, no count yet
                self.table.setItem(r, 2, item(""))
                self.table.setCellWidget(r, 2, bar)
            elif j["status"] == jobs.SUCCEEDED:
                self.table.setItem(r, 2, item(f"{n_steps} of {n_steps} steps", mono=True))
            elif j["status"] == jobs.QUEUED:
                self.table.setItem(r, 2, item("waiting"))
            else:
                self.table.setItem(r, 2, item(f"stopped at step {j['current_step'] + 1} of {n_steps}"))
            self.table.setItem(r, 3, item(ago(j.get("started"))))
            self.table.setItem(r, 4, item(ago(j.get("finished"))))
        self.table.setColumnWidth(0, 300)
        self.table.setColumnWidth(1, 100)
        self.table.setColumnWidth(2, 220)
        self.table.setColumnWidth(3, 140)
        if keep:
            self.select(keep)
        elif self.ids:
            self.table.selectRow(0)
        self.show_log()

    def show_log(self):
        jid = self.selected()
        if not jid:
            self.detail.setText("")
            self.log.setPlainText("")
            self.cancel_btn.setEnabled(False)
            return
        j = self.ctx.jobs.get(jid)
        steps = " → ".join(s["label"] for s in j["steps"])
        err = f"   Error: {j['error']}" if j.get("error") else ""
        res = "   " + ", ".join(f"{k}: {v}" for k, v in j["result"].items()
                                 if isinstance(v, str)) if j.get("result") else ""
        self.detail.setText(f"{steps}{err}{res}")
        self.cancel_btn.setEnabled(j["status"] in (jobs.QUEUED, jobs.RUNNING))
        text = self.ctx.jobs.read_log(jid, tail=2000)
        if text != self.log.toPlainText():
            at_end = self.log.verticalScrollBar().value() >= self.log.verticalScrollBar().maximum() - 4
            self.log.setPlainText(text)
            if at_end:
                self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def cancel(self):
        jid = self.selected()
        if jid:
            self.ctx.jobs.cancel(jid)
            self.refresh()


# ---------------------------------------------------------------------- Settings

class SettingsPage(Page):
    def __init__(self, win):
        super().__init__(win, "Settings", f"AMO Centre {__version__}. Data folder: {win.ctx.home}")
        f, lay = card()
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(16)
        self.repo = PathField(folder=True, placeholder="the Alfamedomega source folder")
        self.python = PathField(placeholder="Python with PyTorch")
        self.runs = PathField(folder=True)
        self.learner = QLineEdit()
        self.learner.setObjectName("mono")
        self.render_host = PathField(placeholder="alfa-render-host")
        self.plugin_folders = QLineEdit()
        self.plugin_folders.setPlaceholderText("extra plugin folders, separated by " +
                                               ("“;”" if sys.platform == "win32" else "“:”"))

        form.addRow("Repository folder", self.repo)
        form.addRow("", label("Training and preference learning run from the Alfamedomega source. "
                              "Set this once; the learner and a .venv inside it are found "
                              "automatically.", "muted", wrap=True))
        form.addRow("Training Python", self.python)
        form.addRow("Training runs", self.runs)
        form.addRow("Preference learner", self.learner)
        form.addRow("Render host", self.render_host)
        form.addRow("Extra plugin folders", self.plugin_folders)
        lay.addLayout(form)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(button("Save", self.save, "primary"))
        lay.addLayout(row)
        self.lay.addWidget(f)
        self.lay.addStretch(1)
        self.refresh()

    def refresh(self):
        s = self.ctx.settings
        self.repo.setText(s.repo_dir)
        self.python.setText(s.training_python)
        self.python.edit.setPlaceholderText(self.ctx.python)
        self.runs.setText(s.runs_dir)
        self.runs.edit.setPlaceholderText(str(self.ctx.runs_dir))
        self.learner.setText(s.preference_learner)
        self.learner.setPlaceholderText(s.resolved_preference_learner() or "python <repo>/preference/learner.py")
        self.render_host.setText(s.render_host)
        self.render_host.edit.setPlaceholderText(self.ctx.render_host or "not found")
        self.plugin_folders.setText(s.plugin_folders)

    def save(self):
        s = self.ctx.settings
        s.training_python = self.python.text()
        s.repo_dir = self.repo.text()
        s.runs_dir = self.runs.text()
        s.preference_learner = self.learner.text().strip()
        s.render_host, s.plugin_folders = self.render_host.text(), self.plugin_folders.text().strip()
        self.ctx.save_settings()
        self.win.statusBar().showMessage("Settings saved", 4000)
        self.win.refresh_all()


# ---------------------------------------------------------------------- window

class MainWindow(QMainWindow):
    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("AMO Centre")
        self.resize(1180, 800)
        self.amo_recent, self.amo_finished = {}, set()
        central = QWidget()
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(200)
        self.stack = QStackedWidget()
        self.import_page, self.datasets_page = ImportSoundPage(self), DatasetsPage(self)
        self.train_page, self.evaluate_page = TrainPage(self), EvaluatePage(self)
        self.rank_page = RankControlsPage(self)
        self.wav_preset_page = WavToPresetPage(self)
        self.jobs_page, self.settings_page = JobsPage(self), SettingsPage(self)
        self.preference_page, self.plugins_page = PreferencePage(self), PluginsPage(self)
        sections = [("Audio Tensor Space", [("WAV to Preset", self.wav_preset_page), ("Import sound", self.import_page), ("Datasets", self.datasets_page),
                                            ("Train", self.train_page), ("Evaluate", self.evaluate_page),
                                            ("Rank controls", self.rank_page)]),
                    ("", [("Jobs", self.jobs_page), ("Settings", self.settings_page)]),
                    ("Library", [("Preferences", self.preference_page),
                                ("Plugin assimilation", self.plugins_page)])]
        self.pages, self._rows = [], {}
        for heading, entries in sections:
            if heading:
                head = QListWidgetItem(heading.upper())
                head.setFlags(Qt.NoItemFlags)
                head.setForeground(QColor(TOKENS["text2"]))
                font = head.font()
                font.setPointSizeF(font.pointSizeF() * 0.8)
                font.setBold(True)
                head.setFont(font)
                self.nav.addItem(head)
            else:
                spacer = QListWidgetItem("")
                spacer.setFlags(Qt.NoItemFlags)
                self.nav.addItem(spacer)
            for name, page in entries:
                item = QListWidgetItem(name)
                item.setData(Qt.UserRole, len(self.pages))
                self._rows[page] = self.nav.count()
                self.nav.addItem(item)
                self.pages.append(page)
                self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.show_row)
        brand = QWidget()
        brand.setStyleSheet(f"background:{TOKENS['panel']}")
        bl = QVBoxLayout(brand)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        title = label("  Alfamedomega", "h2")
        title.setContentsMargins(12, 18, 0, 0)
        bl.addWidget(title)
        sub = label("   AMO Centre", "muted")
        sub.setContentsMargins(12, 0, 0, 8)
        bl.addWidget(sub)
        bl.addWidget(self.nav, 1)
        brand.setFixedWidth(200)
        h.addWidget(brand)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.job_status = QLabel("")
        self.statusBar().addPermanentWidget(self.job_status)
        self.show_page(self.wav_preset_page)
        for i, page in enumerate(self.pages[:9]):
            act = QAction(self)
            act.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            act.triggered.connect(lambda _=False, page=page: self.show_page(page))
            self.addAction(act)
        self._last_state = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1000)

    def show_row(self, row):
        item = self.nav.item(row)
        index = item.data(Qt.UserRole) if item else None
        if index is None:
            return
        self.stack.setCurrentIndex(index)
        self.pages[index].refresh()

    def show_page(self, page):
        self.nav.setCurrentRow(self._rows[page])

    def refresh_all(self):
        for p in self.pages:
            p.refresh()

    def jobs_changed(self, job_id=None):
        self.show_page(self.jobs_page)
        if job_id:
            self.jobs_page.select(job_id)
        self.poll()

    def poll(self):
        live = [j for j in self.ctx.jobs.list()[:50] if j["status"] in (jobs.RUNNING, jobs.QUEUED)]
        running = next((j for j in live if j["status"] == jobs.RUNNING), None)
        if running:
            p = running.get("progress")
            self.job_status.setText(f"● {running['title']}" + (f"  {p[0]}/{p[1]}" if p else "")
                                    + (f"  (+{len(live) - 1} queued)" if len(live) > 1 else ""))
            self.job_status.setStyleSheet(f"color:{TOKENS['mod']}")
        else:
            self.job_status.setText("No jobs running")
            self.job_status.setStyleSheet("")
        state = tuple((j["id"], j["status"], tuple(j.get("progress") or ())) for j in live)
        if state != self._last_state or live:
            if self.stack.currentWidget() is self.jobs_page:
                self.jobs_page.refresh()
            if state != self._last_state:
                # A job just finished or started: the index or plugin results may have changed.
                for page in (self.preference_page, self.plugins_page):
                    page.refresh()
        self._last_state = state

    def error(self, text: str):
        QMessageBox.warning(self, "Alfamedomega", text)


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("AMO Centre")
    app.setStyleSheet(stylesheet())
    home = models = None
    args = argv[1:]
    for flag in ("--home", "--models-dir"):
        if flag in args and args.index(flag) + 1 < len(args):
            val = args[args.index(flag) + 1]
            home, models = (val, models) if flag == "--home" else (home, val)
    win = MainWindow(Context(home, models))
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
