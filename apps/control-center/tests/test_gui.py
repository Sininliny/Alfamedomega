import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)


@pytest.fixture(scope="module")
def qapp():
    from alfacc.gui.theme import stylesheet
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # Windows offscreen sessions can lack the system font database. Load one
    # explicit system font so rendered QA also verifies readable labels.
    if os.name == "nt":
        from PySide6.QtGui import QFontDatabase
        if not QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    app.setStyleSheet(stylesheet())
    return app


def test_window_visits_every_page_and_shows_a_job_log(qapp, ctx):
    import sys
    from alfacc import jobs
    from alfacc.gui.app import MainWindow
    win = MainWindow(ctx)
    win.show()
    for i in range(win.nav.count()):
        win.nav.setCurrentRow(i)
        qapp.processEvents()
    job = ctx.jobs.create("test", "count", [jobs.cmd_step([sys.executable, "-c",
                                                           "print('progress 4/4', flush=True)"])])
    ctx.jobs.enqueue(job["id"])
    deadline = time.time() + 20
    while time.time() < deadline and not ctx.jobs.wait(0.05):
        qapp.processEvents()
    win.poll()
    assert ctx.jobs.list()[0]["status"] == "succeeded"
    win.nav.setCurrentRow(win._rows[win.jobs_page])
    win.jobs_page.refresh()
    assert "progress 4/4" in win.jobs_page.log.toPlainText()
    win.close()


def test_tensor_page_uses_durable_training_jobs(qapp, ctx, tmp_path):
    python = os.environ.get("AMO_TRAINING_TEST_PYTHON")
    if not python:
        pytest.skip("Set AMO_TRAINING_TEST_PYTHON for the offline AMO integration")
    import json
    from pathlib import Path
    from alfacc.gui.app import MainWindow
    ctx.settings.training_python = python
    from test_amo_jobs import runtime_manifest
    manifest = tmp_path / "events.json"
    manifest.write_text(json.dumps(runtime_manifest(tmp_path, steps=3)), encoding="utf-8")
    output = tmp_path / "runtime-model.json"
    win = MainWindow(ctx)
    win.show()
    ctx.settings.repo_dir = str(Path(__file__).resolve().parents[3])
    page = win.train_page
    page.set_role("train-runtime")
    page.manifest.setText(str(manifest))
    page.output.setText(str(output))
    page.train()
    first_job_id = page.job_id
    second_output = tmp_path / "second-runtime-model.json"
    page.output.setText(str(second_output))
    page.train()
    assert page.job_id != first_job_id
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not ctx.jobs.wait(.03):
        qapp.processEvents()
    page.refresh()
    assert ctx.jobs.get(page.job_id)["status"] == "succeeded", page.log.toPlainText()
    assert ctx.jobs.get(first_job_id)["status"] == "succeeded"
    assert page.progress.value() == page.progress.maximum()
    assert "saved " in page.log.toPlainText()
    assert json.loads(output.read_text())["schema"].startswith("amo.runtime")
    win.grab().save(str(tmp_path / "amo-centre.png"))
    win.close()


def test_amo_centre_puts_tensor_work_first_and_checks_inputs(qapp, ctx):
    from alfacc.gui.app import MainWindow
    win = MainWindow(ctx)
    win.show()
    assert win.windowTitle() == "AMO Centre"
    assert win.stack.currentWidget() is win.wav_preset_page
    names = [win.nav.item(i).text() for i in range(win.nav.count())]
    assert names.index("WAV to Preset") < names.index("Import sound") < names.index("Jobs") < names.index("LIBRARY") < names.index("Preferences")
    # Section headings cannot be selected and do not change the page.
    win.nav.setCurrentRow(names.index("LIBRARY"))
    assert win.stack.currentWidget() is win.wav_preset_page
    # A task with missing inputs says which ones instead of queuing a job.
    win.show_page(win.evaluate_page)
    win.evaluate_page.evaluate()
    assert win.evaluate_page.job_id is None
    assert "WAV model" in win.evaluate_page.panel.status.text()
    assert ctx.jobs.list() == []
    # Results chain forward into empty fields only.
    win.amo_recent.update(manifest="/data/manifest.json", wav_model="/data/model.pt")
    win.evaluate_page.manifest.setText("/mine/manifest.json")
    win.show_page(win.datasets_page)
    win.show_page(win.evaluate_page)
    assert win.evaluate_page.model.text() == "/data/model.pt"
    assert win.evaluate_page.manifest.text() == "/mine/manifest.json"
    win.close()


def test_wav_to_preset_defaults_to_bundled_model_and_queues_a_job(qapp, ctx, tmp_path):
    from alfacc.amo import DEFAULT_WAV_PRESET_MODEL
    from alfacc.gui.app import MainWindow
    win = MainWindow(ctx)
    page = win.wav_preset_page
    page.fill()
    assert page.model.text().replace("\\", "/").endswith(DEFAULT_WAV_PRESET_MODEL.as_posix())
    assert page.folder.text().replace("\\", "/").endswith("Alfamedomega/TensorPresets")
    # A missing model is reported instead of queuing a job.
    page.model.setText(str(tmp_path / "missing.pt"))
    page.convert([str(tmp_path / "a.wav")])
    assert page.job_id is None and "Model not found" in page.panel.status.text()
    # A changed model path is remembered; the default is stored as empty.
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    page.model.setText(str(model))
    page.remember_model()
    assert ctx.settings.extra["wav_preset_model"] == str(model)
    page.folder.setText(str(tmp_path / "presets"))
    page.convert([str(tmp_path / "a.wav")])
    job = ctx.jobs.get(page.job_id)
    argv = job["steps"][0]["argv"]
    assert argv[3:5] == ["training.amo", "wav-to-preset"]
    assert argv[5] == str(model.resolve()) and argv[6] == str(tmp_path / "a.wav")
    assert argv[argv.index("--out") + 1] == str((tmp_path / "presets").resolve())
    win.close()


def test_compare_and_save_stages_only_the_selection(qapp, ctx, tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from alfacc.gui.app import MainWindow
    from alfacc.jobs import SUCCEEDED

    win = MainWindow(ctx)
    win.show()
    page = win.wav_preset_page
    page.fill()
    page.compare.setChecked(True)
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    page.model.setText(str(model))
    page.folder.setText(str(tmp_path / "saved"))
    page.note.setCurrentIndex(page.note.findData("24"))
    page.preview.setChecked(True)
    monkeypatch.setattr(ctx.jobs, "enqueue", lambda job_id: None)
    page.convert(["a.wav", "b.wav"])
    assert page.job_id is None and "one file" in page.panel.status.text()
    page.convert(["example.wav"])
    job = ctx.jobs.get(page.job_id)
    args = job["steps"][0]["argv"]
    assert args[4] == "wav-compare" and args[-1] == "24"
    folder = Path(args[args.index("--out") + 1])
    assert folder != tmp_path / "saved"
    page.convert(["second.wav"])
    assert page.job_id == job["id"]
    folder.mkdir()
    report = {"source": "example.wav", "note": 24, "warnings": [],
              "options": [{"family": "sine_fm", "warning": "Check pitch."},
                          {"family": "saw_lowpass", "warning": ""}]}
    (folder / "choices.json").write_text(json.dumps(report), encoding="utf-8")
    job["status"] = SUCCEEDED
    ctx.jobs._save(job)
    page.refresh()
    qapp.processEvents()
    assert page.results.isVisible()
    played = []
    monkeypatch.setattr(page, "play", played.append)
    buttons = page.results.findChildren(QtWidgets.QPushButton)
    for name in ("Reference", "Note", "Phrase"):
        [b for b in buttons if b.text() == name][-1].click()
    assert played == ["reference.wav", "2.wav", "2-phrase.wav"]
    [b for b in buttons if b.text() == "Save preset"][1].click()
    save = ctx.jobs.get(page.job_id)
    assert save["steps"][0]["argv"][4:] == ["wav-save", str(folder / "2.json"), "--out",
                                            str((tmp_path / "saved").resolve()), "--preview"]
    assert not page.discard_button.isEnabled() and not any(b.isEnabled() for b in page.save_buttons)
    assert "sound 2" in page.feedback.text()
    page.discard()
    assert folder.exists()
    save["status"] = SUCCEEDED
    save["artifacts"] = [str(tmp_path / "saved" / "example.amo.json")]
    ctx.jobs._save(save)
    page.refresh()
    assert page.discard_button.isEnabled() and all(b.isEnabled() for b in page.save_buttons)
    assert "example.amo.json" in page.feedback.text()
    page.discard()
    assert not folder.exists() and page.results is None
    win.close()
