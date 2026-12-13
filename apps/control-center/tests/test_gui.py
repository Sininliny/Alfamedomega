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
    actions = [a for a in win.debug_menu.actions() if not a.isSeparator() and not a.isCheckable()]
    assert len(actions) == len(win.pages) - 1
    for action, page in zip(actions, win.pages[1:]):
        action.trigger()
        qapp.processEvents()
        assert win.stack.currentWidget() is page
        assert win.home_btn.isVisible()
        win.home_btn.click()
        assert win.stack.currentWidget() is win.wav_preset_page
    job = ctx.jobs.create("test", "count", [jobs.cmd_step([sys.executable, "-c",
                                                           "print('progress 4/4', flush=True)"])])
    ctx.jobs.enqueue(job["id"])
    deadline = time.time() + 20
    while time.time() < deadline and not ctx.jobs.wait(0.05):
        qapp.processEvents()
    win.poll()
    assert ctx.jobs.list()[0]["status"] == "succeeded"
    win.jobs_changed(job["id"])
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


def test_amo_centre_starts_with_only_wav_tasks_and_checks_inputs(qapp, ctx):
    from alfacc.gui.app import MainWindow
    win = MainWindow(ctx)
    win.show()
    assert win.windowTitle() == "AMO Centre"
    assert win.stack.currentWidget() is win.wav_preset_page
    page = win.wav_preset_page
    assert win.folder_btn.isVisible() and win.debug_btn.isVisible()
    assert not win.home_btn.isVisible()
    assert not page.panel.frame.isVisible() and not win.settings_page.model.isVisible()
    assert not page.options.isVisible()
    page.options_btn.click()
    assert page.folder.isVisible() and page.note.isVisible() and page.preview.isVisible()
    page.options_btn.click()
    assert not page.options.isVisible()
    win.show_page(win.settings_page)
    assert win.settings_page.model.isVisible()
    win.settings_page.model.setText("unsaved.pt")
    win.home_btn.click()
    assert page.model_path().name != "unsaved.pt"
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
    assert str(page.model_path()).replace("\\", "/").endswith(DEFAULT_WAV_PRESET_MODEL.as_posix())
    assert page.folder.text().replace("\\", "/").endswith("Alfamedomega/TensorPresets")
    # A missing model is reported instead of queuing a job.
    win.settings_page.model.setText(str(tmp_path / "missing.pt"))
    win.settings_page.save()
    page.convert([str(tmp_path / "a.wav")])
    assert page.job_id is None and "Model not found" in page.panel.status.text()
    # A changed model path is remembered; the default is stored as empty.
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    win.settings_page.model.setText(str(model))
    win.settings_page.save()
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
    win.settings_page.model.setText(str(model))
    win.settings_page.save()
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
    assert page.results.isVisible() and not page.panel.frame.isVisible()
    assert not page.log.isVisible() and not page.details.isVisible()
    win.debug_details.trigger()
    assert page.details.isVisible() and "sine_fm" in page.details.text()
    win.debug_details.trigger()
    assert not page.details.isVisible()
    win.show_page(win.jobs_page)
    win.home_btn.click()
    assert page.results.isVisible() and folder.exists()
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
    assert page.panel.cancel_btn.isVisible() and not page.log.isVisible()
    save["status"] = "running"
    ctx.jobs._save(save)
    page.refresh()
    assert "sound 2" in page.panel.status.text()
    page.discard()
    assert folder.exists()
    save["status"] = SUCCEEDED
    save["artifacts"] = [str(tmp_path / "saved" / "example.amo.json")]
    ctx.jobs._save(save)
    page.refresh()
    assert page.discard_button.isEnabled() and all(b.isEnabled() for b in page.save_buttons)
    assert "example.amo.json" in page.feedback.text() and not page.panel.frame.isVisible()
    page.discard()
    assert not folder.exists() and page.results is None
    win.close()


def test_conversion_failure_keeps_details_in_debug(qapp, ctx, tmp_path, monkeypatch):
    from alfacc.gui.app import MainWindow
    from alfacc.jobs import FAILED

    win = MainWindow(ctx)
    win.show()
    page = win.wav_preset_page
    model = tmp_path / "model.pt"
    model.write_bytes(b"x")
    ctx.settings.extra["wav_preset_model"] = str(model)
    monkeypatch.setattr(ctx.jobs, "enqueue", lambda job_id: None)
    page.convert(["broken.wav"])
    job = ctx.jobs.get(page.job_id)
    job["status"] = FAILED
    job["error"] = "Internal stack trace"
    ctx.jobs._save(job)
    page.refresh()
    assert page.panel.status.isVisible()
    assert "Debug" in page.panel.status.text() and job["error"] not in page.panel.status.text()
    assert not page.log.isVisible() and not page.panel.cancel_btn.isVisible()
    next(action for action in win.debug_menu.actions() if action.text() == "Jobs").trigger()
    assert win.jobs_page.log.isVisible() and job["error"] in win.jobs_page.detail.text()
    win.close()
