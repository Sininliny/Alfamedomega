"""AMO queue integration without a DAW."""
import json
import os
from pathlib import Path
import sys
import time

import pytest
from alfacc.amo import create_tensor_job
from alfacc.jobs import JobManager, cmd_step, SUCCEEDED, CANCELLED
from alfacc.cli import build_parser


REPOSITORY = Path(__file__).resolve().parents[3]
INPUT_CATEGORIES = ("audio", "midi", "gesture", "user_preference", "latent", "context", "wave_feature")


def runtime_manifest(folder: Path, steps: int) -> dict:
    """The smallest runtime-compiler manifest: one MIDI value -> one parameter, train + held-out."""
    widths = {k: 0 for k in INPUT_CATEGORIES}
    widths["midi"] = 1
    groups = []
    for index, value in enumerate((.2, .8)):
        (folder / f"target-{index}.json").write_text(json.dumps({"ontology": "test", "tensors": {
            "parameters": {"axes": ["parameter"], "shape": [1], "values": [value]}}}), encoding="utf-8")
        inputs = {k: [] for k in INPUT_CATEGORIES}
        inputs["midi"] = [value]
        groups.append({"canonical_id": f"group-{index}", "split": "train" if index == 0 else "validation",
                       "events": [{"inputs": inputs, "target_json": f"target-{index}.json"}]})
    return {"schema": "amo.training-manifest/1", "category": "runtime", "ontology": "test",
            "input_widths": widths, "hidden_width": 4, "schemas": {"parameters": {"axes": ["parameter"], "padded_shape": [1]}},
            "steps": steps, "learning_rate": .02, "mask_weight": .1, "available_ram_bytes": 1_000_000_000,
            "clock": {"period_samples": 7, "phase_samples": 2}, "mask_threshold": .5,
            "bounds": {"parameters": [[0., 1.]]}, "seed": 7, "sequences": groups, "require_validation": True}


def test_amo_jobs_use_selected_interpreter_and_private_checkpoint(tmp_path):
    manager = JobManager(tmp_path)
    model, manifest = tmp_path / "model.json", tmp_path / "manifest.json"
    job = create_tensor_job(manager, REPOSITORY, "train-runtime", [manifest, model], python="chosen-python", resume=True)
    assert job["steps"][0]["argv"][0] == "chosen-python"
    assert job["params"]["category"] == "runtime"
    assert job["params"]["checkpoint"] != str(model)
    assert "--resume" in job["steps"][0]["argv"]
    assert Path(job["steps"][0]["cancel_file"]).is_absolute()
    assert len(job["steps"]) == 1
    with pytest.raises(ValueError, match="separate"):
        create_tensor_job(manager, REPOSITORY, "train", [manifest, model], checkpoint=model)
    parser = build_parser()
    args = parser.parse_args(["amo", "--repository", str(REPOSITORY), "train-runtime", str(manifest), str(model), "--resume", "--python", "torch-python"])
    assert args.resume and args.python == "torch-python"


def test_cancelling_unrelated_job_does_not_terminate_current_process(tmp_path):
    manager = JobManager(tmp_path)
    running = manager.create("test", "running", [cmd_step([sys.executable, "-u", "-c",
        "import time; print('progress 1/1', flush=True); time.sleep(.7)"])])
    unrelated = manager.create("test", "not enqueued", [])
    manager.enqueue(running["id"])
    deadline = time.monotonic() + 10
    while not manager.read_log(running["id"]) and time.monotonic() < deadline:
        time.sleep(.02)
    manager.cancel(unrelated["id"])
    assert manager.wait(10)
    assert manager.get(running["id"])["status"] == SUCCEEDED
    assert manager.run(unrelated["id"])["status"] == CANCELLED


def test_external_cancel_bounds_a_hung_process(tmp_path):
    manager = JobManager(tmp_path)
    flag = tmp_path / "cancel.flag"
    step = cmd_step([sys.executable, "-u", "-c", "import time; print('progress 1/2',flush=True); time.sleep(60)"])
    step["cancel_file"] = str(flag)
    job = manager.create("amo", "hung native-call fixture", [step])
    manager.enqueue(job["id"])
    deadline = time.monotonic() + 10
    while "progress 1/2" not in manager.read_log(job["id"]) and time.monotonic() < deadline:
        time.sleep(.02)
    assert "progress 1/2" in manager.read_log(job["id"])
    JobManager(tmp_path).cancel(job["id"])
    assert manager.wait(18)
    assert manager.get(job["id"])["status"] == CANCELLED


def test_log_tail_reads_unicode_across_chunk_boundaries(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.create("test", "large log", [])
    lines = [f"记录 {i}: 音色与时间保持" for i in range(6000)]
    manager.log_path(job["id"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert manager.read_log(job["id"], tail=3) == "\n".join(lines[-3:])
    assert manager.read_log(job["id"], tail=0) == ""


def test_real_training_job_cancel_from_another_manager_and_resume(tmp_path):
    python = os.environ.get("AMO_TRAINING_TEST_PYTHON")
    if not python:
        pytest.skip("Set AMO_TRAINING_TEST_PYTHON to an installed PyTorch interpreter")
    manager = JobManager(tmp_path / "home")
    manifest, model = tmp_path / "manifest.json", tmp_path / "model.json"
    data = runtime_manifest(tmp_path, steps=100000)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    job = create_tensor_job(manager, REPOSITORY, "train-runtime", [manifest, model], python=python, checkpoint_every=2)
    manager.enqueue(job["id"])
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        record = manager.get(job["id"])
        if record.get("progress") or record["status"] in ("failed", "succeeded"):
            break
        time.sleep(.03)
    assert manager.get(job["id"]).get("progress"), manager.read_log(job["id"])
    JobManager(tmp_path / "home").cancel(job["id"])
    assert manager.wait(25)
    assert manager.get(job["id"])["status"] == CANCELLED, manager.read_log(job["id"])
    assert not model.exists() and Path(job["params"]["checkpoint"]).is_file()
    # Finish three more optimizer steps after the exact saved boundary.
    import subprocess
    result = subprocess.run([python, "-c", "import torch,sys; print(torch.load(sys.argv[1],weights_only=True)['step'])",
                             job["params"]["checkpoint"]], capture_output=True, text=True, check=True)
    data["steps"] = int(result.stdout.strip()) + 3
    manifest.write_text(json.dumps(data), encoding="utf-8")
    resumed = create_tensor_job(manager, REPOSITORY, "train-runtime", [manifest, model], python=python, resume=True)
    done = manager.run(resumed["id"])
    assert done["status"] == SUCCEEDED, manager.read_log(resumed["id"])
    assert done["progress"] == [data["steps"], data["steps"]]
    assert str(model) in done["artifacts"]
    assert json.loads(model.read_text())["schema"].startswith("amo.runtime")
