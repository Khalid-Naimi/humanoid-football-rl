"""Auto-chain: run training stages one after another with nobody watching.

For each stage in stages.json: wait while its training runs, train what is
missing (resuming after a crash), run the stage's pass/fail check (the gate),
add more training when the gate fails (up to a limit), then go on to the next
stage. All state is written to disk before acting, so killing and restarting
the driver continues exactly where it stopped. stages.json is re-read after
every stage, so stages can be appended while the chain is running.

Stage fields: name, steps, extend_steps, max_extends, train_args (list for
scripts/train.py), gate (script + args, run with --run runs/<name>; exit 0 =
pass, 1 = fail, 2 = could not run), on_fail ("stop" or "continue").
"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PASS, FAIL, ERROR = 0, 1, 2
POLL_SECONDS, IDLE_SECONDS, CRASH_PAUSE = 60, 300, 60
MAX_CRASHES = 3
MIN_FREE_GB, DISK_WAIT, RESTART_PAUSE = 5.0, 600, 60
STALL_SECONDS = 1800          # no new training steps for this long = hung
REQUIRED = ("name", "steps", "extend_steps", "max_extends", "train_args",
            "gate", "on_fail")
STEPS_LINE = re.compile(r"total_timesteps\s*\|\s*(\d+)")


def read_json(path, default):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, data):
    """Write safely: a half-written file is never seen."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def acquire_lock(path):
    """Only one driver at a time: returns the open lock, or None if taken."""
    handle = open(path, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


class RealIo:
    """Talks to the real machine: processes, run folders, scripts."""

    def __init__(self, root, envs=8):
        self.root, self.envs = Path(root), envs

    def alive(self, name):
        """Is a train.py for this run name still running?"""
        out = subprocess.run(["pgrep", "-f", rf"train\.py.*--name {name}( |$)"],
                             capture_output=True, text=True)
        return bool(out.stdout.strip())

    def progress(self, name):
        """Training steps done: progress.json, else the last line of the log."""
        saved = read_json(self.root / "runs" / name / "progress.json", None)
        if saved:
            return int(saved["num_timesteps"])
        log = self.root / "runs" / f"{name}_train.log"
        found = STEPS_LINE.findall(log.read_text()) if log.exists() else []
        return int(found[-1]) if found else 0

    def kill(self, name):
        subprocess.run(["pkill", "-f", rf"train\.py.*--name {name}( |$)"])

    def now(self):
        """Clock that stands still while the Mac sleeps (no false hang alarms)."""
        return time.monotonic()

    def watch(self, proc, name, poll=POLL_SECONDS, stall=STALL_SECONDS):
        """Wait for a process; kill it when training steps stop increasing."""
        last, since = self.progress(name), time.monotonic()
        while proc.poll() is None:
            time.sleep(poll)
            steps = self.progress(name)
            if steps != last:
                last, since = steps, time.monotonic()
            elif time.monotonic() - since > stall:
                proc.kill()
                proc.wait()
        return proc.returncode

    def _run(self, command, log=None):
        env = dict(os.environ, PYTHONPATH=".")
        out = open(log, "a") if log else None
        try:
            return subprocess.run(command, cwd=self.root, env=env, stdout=out,
                                  stderr=subprocess.STDOUT if out else None).returncode
        finally:
            if out:
                out.close()

    def train_command(self, stage, steps):
        """train.py command: continue this run, else start from init_from, else fresh.

        --init copies the other run's weights but counts steps from 0 (a plain
        copy would carry the old step count and shorten the new training).
        """
        name = stage["name"]
        command = [sys.executable, "scripts/train.py", *stage["train_args"],
                   "--steps", str(steps), "--envs", str(self.envs), "--name", name]
        if (self.root / "runs" / name / "model.zip").exists():
            command += ["--resume", f"runs/{name}"]
        elif stage.get("init_from"):
            command += ["--init", f"runs/{stage['init_from']}"]
        return command

    def train(self, stage, steps):
        name = stage["name"]
        env = dict(os.environ, PYTHONPATH=".")
        with open(self.root / "runs" / f"{name}_train.log", "a") as out:
            proc = subprocess.Popen(self.train_command(stage, steps), cwd=self.root,
                                    env=env, stdout=out, stderr=subprocess.STDOUT)
            return self.watch(proc, name)

    def gate(self, stage):
        return self._run([sys.executable, *stage["gate"], "--run",
                          f"runs/{stage['name']}"])

    def free_gb(self):
        return shutil.disk_usage(self.root).free / 1e9

    def notify(self, text):
        subprocess.run(["osascript", "-e",
                        f'display notification "{text}" with title "Humanoid chain"'],
                       capture_output=True)

    def sleep(self, seconds):
        time.sleep(seconds)


class Chain:
    def __init__(self, io, stages_path, state_path, log_path):
        self.io, self.stages_path = io, Path(stages_path)
        self.state_path, self.log_path = Path(state_path), Path(log_path)
        self.state = read_json(self.state_path, {})

    def log(self, text):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a") as handle:
            handle.write(f"{stamp} {text}\n")

    def save(self):
        write_json(self.state_path, self.state)

    def stage_state(self, stage):
        return self.state.setdefault(stage["name"], {
            "status": "new", "extends": 0, "crashes": 0, "target": stage["steps"]})

    def wait_while_alive(self, name):
        """Wait for a running training; kill it if it stops making progress."""
        last, since = self.io.progress(name), self.io.now()
        while self.io.alive(name):
            self.io.sleep(POLL_SECONDS)
            steps = self.io.progress(name)
            if steps != last:
                last, since = steps, self.io.now()
            elif self.io.now() - since > STALL_SECONDS:
                self.log(f"{name}: no progress for {STALL_SECONDS}s, killing it")
                self.io.notify(f"{name} hung, restarting it")
                self.io.kill(name)
                return

    def wait_for_disk(self):
        """Never start training on a nearly full disk: wait until space is back."""
        warned = False
        while self.io.free_gb() < MIN_FREE_GB:
            if not warned:
                self.log(f"disk almost full (< {MIN_FREE_GB} GB), waiting")
                self.io.notify("disk almost full, training paused")
                warned = True
            self.io.sleep(DISK_WAIT)

    def train_missing(self, stage, st):
        """Train up to the target. False when it keeps crashing or stalls."""
        self.wait_for_disk()
        name, before = stage["name"], self.io.progress(stage["name"])
        steps = st["target"] - before
        self.log(f"{name}: training {steps} steps (done {before})")
        code = self.io.train(stage, steps)
        if code == 0 and self.io.progress(name) > before:
            st["crashes"] = 0                  # a good leg forgives old crashes
            self.save()
            return True
        st["crashes"] += 1
        self.log(f"{name}: training stopped early (code {code}), crash {st['crashes']}")
        self.save()
        if st["crashes"] > MAX_CRASHES:
            return False
        self.io.sleep(CRASH_PAUSE)
        return True

    def run_gate(self, stage):
        """Run the pass/fail check; an error is retried once."""
        verdict = self.io.gate(stage)
        if verdict == ERROR:
            self.log(f"{stage['name']}: gate could not run, retrying")
            verdict = self.io.gate(stage)
        return PASS if verdict == PASS else FAIL

    def fresh(self, stage):
        """The stage as it is in stages.json now (edits while running count)."""
        return next((s for s in self.stages() if s["name"] == stage["name"]), stage)

    def give_up(self, stage, st, why):
        stage = self.fresh(stage)
        st["status"] = "failed"
        self.save()
        self.log(f"{stage['name']}: FAILED ({why}), on_fail={stage['on_fail']}")
        self.io.notify(f"{stage['name']} failed: {why}")
        return stage["on_fail"] == "continue"

    def run_stage(self, stage):
        """Train + gate one stage. True if the chain may go on after it."""
        st = self.stage_state(stage)
        if st["status"] == "passed":
            return True
        while True:
            self.wait_while_alive(stage["name"])
            if self.io.progress(stage["name"]) < st["target"]:
                if not self.train_missing(stage, st):
                    return self.give_up(stage, st, "training keeps crashing")
                continue
            if self.run_gate(stage) == PASS:
                st["status"] = "passed"
                self.save()
                self.log(f"{stage['name']}: gate PASSED")
                self.io.notify(f"{stage['name']} passed")
                return True
            if st["extends"] >= stage.get("max_extends", 0):
                return self.give_up(stage, st, "gate failed after extra training")
            st["extends"] += 1
            st["target"] += stage["extend_steps"]
            self.save()
            self.log(f"{stage['name']}: gate failed, extension {st['extends']}")

    def stages(self):
        """stages.json, checked. A bad edit keeps the last good list."""
        try:
            stages = read_json(self.stages_path, [])
            for stage in stages:
                missing = [k for k in REQUIRED if k not in stage]
                if missing:
                    raise ValueError(f"{stage.get('name', '?')} missing {missing}")
        except (ValueError, TypeError, AttributeError) as err:
            self.log(f"stages.json problem: {err}")
            self.io.notify(f"stages.json problem: {err}")
            return getattr(self, "_good", [])
        self._good = stages
        return stages

    def next_stage(self):
        """First stage in stages.json that has not passed or failed yet."""
        for stage in self.stages():
            if self.state.get(stage["name"], {}).get("status") not in ("passed", "failed"):
                return stage
        return None

    def run(self, idle_when_done=True):
        """Go through all stages; wait for new ones when the list is finished."""
        while True:
            stage = self.next_stage()
            if stage is None:
                if not idle_when_done:
                    return
                self.io.sleep(IDLE_SECONDS)
                continue
            if not self.run_stage(stage):
                self.log("chain stopped")
                return

    def run_forever(self, idle_when_done=True):
        """run(), but an unexpected error only pauses the chain, never ends it.

        All state is on disk, so after the pause it carries on where it was.
        """
        while True:
            try:
                return self.run(idle_when_done)
            except Exception as err:             # noqa: BLE001 - must survive anything
                self.log(f"chain crashed: {err!r}\n{traceback.format_exc()}")
                self.io.notify(f"chain crashed ({err!r}), restarting")
                self.io.sleep(RESTART_PAUSE)
