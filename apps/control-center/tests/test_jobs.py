import sys
import time

from alfacc import jobs
from alfacc.cli import main


def test_failed_command_stops_the_job(ctx):
    job = ctx.jobs.create("test", "fails", [jobs.cmd_step([sys.executable, "-c", "import sys; sys.exit(3)"]),
                                            jobs.cmd_step([sys.executable, "-c", "print(1)"])])
    done = ctx.jobs.run(job["id"])
    assert done["status"] == jobs.FAILED and "exited with code 3" in done["error"]
    assert done["current_step"] == 0


def test_background_queue_and_cancel(ctx, tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text("import time\nfor i in range(100):\n    print(f'progress {i}/100', flush=True)\n"
                    "    time.sleep(0.05)\n")
    a = ctx.jobs.create("test", "slow", [jobs.cmd_step([sys.executable, slow])])
    b = ctx.jobs.create("test", "queued", [jobs.cmd_step([sys.executable, "-c", "print(1)"])])
    ctx.jobs.enqueue(a["id"])
    ctx.jobs.enqueue(b["id"])
    deadline = time.time() + 10
    while ctx.jobs.get(a["id"])["status"] != jobs.RUNNING and time.time() < deadline:
        time.sleep(0.05)
    ctx.jobs.cancel(b["id"])
    time.sleep(0.4)
    ctx.jobs.cancel(a["id"])
    assert ctx.jobs.wait(10)
    assert ctx.jobs.get(a["id"])["status"] == jobs.CANCELLED
    assert ctx.jobs.get(b["id"])["status"] == jobs.CANCELLED
    assert ctx.jobs.get(a["id"])["progress"][0] > 0


def test_stale_running_job_is_marked_interrupted(ctx):
    job = ctx.jobs.create("test", "orphan", [])
    job.update(status=jobs.RUNNING, heartbeat=time.time() - 3600)
    ctx.jobs._save(job)
    fresh = ctx.jobs.create("test", "someone else's live job", [])
    fresh.update(status=jobs.RUNNING, heartbeat=time.time())
    ctx.jobs._save(fresh)
    manager = jobs.JobManager(ctx.home)
    assert manager.get(job["id"])["status"] == jobs.INTERRUPTED
    assert manager.get(fresh["id"])["status"] == jobs.RUNNING


def test_cli_info_and_settings(ctx, capsys):
    base = ["--home", str(ctx.home)]
    assert main(base + ["settings", "--set", f"training_python={sys.executable}"]) == 0
    assert main(base + ["info"]) == 0
    assert sys.executable in capsys.readouterr().out
    assert main(base + ["settings", "--set", "training_script=x"]) == 2  # removed with the legacy trainer
