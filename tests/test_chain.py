"""The auto-chain runs stages one after another and never needs a human."""
import json

import pytest

from humanoid_football import chain

STAGE = {"name": "a", "steps": 100, "extend_steps": 50, "max_extends": 2,
         "train_args": ["--walk"], "gate": ["scripts/eval_walk.py"],
         "on_fail": "stop"}


class FakeIo:
    """Pretend world: training adds steps, the gate answers from a list."""

    def __init__(self, verdicts, start=0, alive_polls=0, crashes=0):
        self.verdicts, self.steps, self.alive_polls = list(verdicts), start, alive_polls
        self.crashes, self.trained, self.notes, self.napped = crashes, [], [], 0
        self.gated = []

    def alive(self, name):
        self.alive_polls -= 1
        if self.alive_polls >= 0:
            self.steps += 40
        return self.alive_polls >= 0

    def progress(self, name):
        return self.steps

    def train(self, stage, steps):
        self.trained.append(steps)
        if self.crashes > 0:
            self.crashes -= 1
            return 1
        self.steps += steps
        return 0

    def gate(self, stage):
        self.gated.append(stage["name"])
        return self.verdicts.pop(0)

    def notify(self, text):
        self.notes.append(text)

    def sleep(self, seconds):
        self.napped += 1

    def now(self):
        return 0

    def free_gb(self):
        return 100.0

    def kill(self, name):
        pass


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "stages.json", tmp_path / "state.json", tmp_path / "chain.log"


def make(paths, io, stages):
    paths[0].write_text(json.dumps(stages))
    return chain.Chain(io, *paths)


def test_running_stage_is_waited_for_then_gated_without_new_training(paths):
    io = FakeIo([chain.PASS], alive_polls=3)
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.trained == []
    assert io.gated == ["a"]


def test_fresh_stage_trains_the_full_target_first(paths):
    io = FakeIo([chain.PASS])
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.trained == [100]


def test_failed_gate_adds_training_up_to_the_limit_then_gives_up(paths):
    io = FakeIo([chain.FAIL] * 3, start=100)
    assert not make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.trained == [50, 50]
    assert len(io.gated) == 3
    assert io.notes and "failed" in io.notes[-1]


def test_passing_after_one_extension(paths):
    io = FakeIo([chain.FAIL, chain.PASS], start=100)
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.trained == [50]


def test_gate_error_is_retried_once_before_counting_as_a_fail(paths):
    io = FakeIo([chain.ERROR, chain.PASS], start=100)
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.gated == ["a", "a"]


def test_crashed_training_resumes_with_only_the_remaining_steps(paths):
    io = FakeIo([chain.PASS], start=30, crashes=1)
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.trained == [70, 70]
    assert io.napped >= 1


def test_too_many_crashes_stop_the_stage(paths):
    io = FakeIo([], crashes=99)
    assert not make(paths, io, [STAGE]).run_stage(STAGE)
    assert len(io.trained) == chain.MAX_CRASHES + 1


def test_stage_that_does_not_advance_counts_as_a_crash(paths):
    io = FakeIo([])
    io.train = lambda stage, steps: 0          # exits fine but learned nothing
    assert not make(paths, io, [STAGE]).run_stage(STAGE)


def test_chain_state_survives_a_restart(paths):
    io = FakeIo([chain.PASS])
    make(paths, io, [STAGE]).run_stage(STAGE)
    again = FakeIo([])
    assert make(paths, again, [STAGE]).run_stage(STAGE)
    assert again.trained == [] and again.gated == []


def test_failed_stage_with_continue_lets_the_next_stage_run(paths):
    first = dict(STAGE, max_extends=0, on_fail="continue")
    second = dict(STAGE, name="b")
    io = FakeIo([chain.FAIL, chain.PASS], start=100)
    io.progress = lambda name: 100 if name == "a" else io.steps
    ch = make(paths, io, [first, second])
    ch.run(idle_when_done=False)
    assert io.gated == ["a", "b"]


def test_failed_stage_with_stop_halts_the_chain(paths):
    first = dict(STAGE, max_extends=0)
    second = dict(STAGE, name="b")
    io = FakeIo([chain.FAIL], start=100)
    make(paths, io, [first, second]).run(idle_when_done=False)
    assert io.gated == ["a"]


def test_stages_added_while_running_are_picked_up(paths):
    io = FakeIo([chain.PASS, chain.PASS], start=100)
    ch = make(paths, io, [STAGE])
    original = io.gate

    def gate_then_add(stage):
        paths[0].write_text(json.dumps([STAGE, dict(STAGE, name="c")]))
        return original(stage)
    io.gate = gate_then_add
    io.progress = lambda name: 100
    ch.run(idle_when_done=False)
    assert io.gated == ["a", "c"]


def test_every_event_is_logged_with_a_time(paths):
    io = FakeIo([chain.PASS])
    make(paths, io, [STAGE]).run_stage(STAGE)
    lines = paths[2].read_text().strip().splitlines()
    assert lines and all(line[:2] == "20" for line in lines)


def test_broken_stages_file_keeps_the_last_good_list_and_tells_khalid(paths):
    io = FakeIo([chain.PASS])
    ch = make(paths, io, [STAGE])
    assert ch.next_stage()["name"] == "a"
    paths[0].write_text('[{"name": "a", "steps": ')          # half-written save
    assert ch.next_stage()["name"] == "a"
    assert any("stages.json" in n for n in io.notes)


def test_a_stage_missing_a_field_is_refused_not_a_crash(paths):
    io = FakeIo([])
    ch = make(paths, io, [{"name": "x"}])
    assert ch.next_stage() is None
    assert any("missing" in n for n in io.notes)


def test_hung_training_is_killed_after_no_progress(paths):
    io = FakeIo([chain.PASS], start=100)
    io.killed, ticks = [], iter(range(0, 10 ** 6, 600))
    io.now = lambda: next(ticks)
    io.alive = lambda name: not io.killed
    io.kill = lambda name: io.killed.append(name)
    ch = make(paths, io, [STAGE])
    ch.wait_while_alive("a")
    assert io.killed == ["a"]


def test_second_copy_of_the_driver_cannot_start(tmp_path):
    first = chain.acquire_lock(tmp_path / "chain.lock")
    assert first is not None
    assert chain.acquire_lock(tmp_path / "chain.lock") is None


def test_real_io_kills_a_training_that_hangs(tmp_path):
    import subprocess
    io = chain.RealIo(tmp_path)
    proc = subprocess.Popen(["sleep", "30"])
    code = io.watch(proc, "ghost", poll=0.05, stall=0.3)
    assert code != 0 and proc.poll() is not None


def test_on_fail_edited_while_the_chain_runs_is_respected(paths):
    first = dict(STAGE, max_extends=0)
    io = FakeIo([chain.FAIL], start=100)
    ch = make(paths, io, [first])
    original = io.gate

    def gate_then_edit(stage):
        paths[0].write_text(json.dumps([dict(first, on_fail="continue")]))
        return original(stage)
    io.gate = gate_then_edit
    assert ch.run_stage(first) is True          # now allowed to go on


def test_a_stage_can_start_from_another_runs_weights(tmp_path):
    runs = tmp_path / "runs"
    (runs / "old").mkdir(parents=True)
    (runs / "old" / "model.zip").write_text("m")
    (runs / "old" / "vecnorm.pkl").write_text("v")
    io = chain.RealIo(tmp_path)
    io.seed_from({"name": "new", "init_from": "old"})
    assert (runs / "new" / "model.zip").read_text() == "m"
    (runs / "new" / "model.zip").write_text("trained")
    io.seed_from({"name": "new", "init_from": "old"})          # never overwrites
    assert (runs / "new" / "model.zip").read_text() == "trained"


def test_low_disk_waits_instead_of_crashing_training(paths):
    io = FakeIo([chain.PASS])
    free = iter([1.0, 2.0, 50.0])
    io.free_gb = lambda: next(free)
    assert make(paths, io, [STAGE]).run_stage(STAGE)
    assert io.napped >= 2 and any("disk" in n for n in io.notes)
    assert io.trained == [100]


def test_an_unexpected_error_restarts_the_chain_after_a_pause_not_a_dead_chain(paths):
    io = FakeIo([chain.PASS])
    ch = make(paths, io, [STAGE])
    calls = {"n": 0}
    real = ch.run_stage

    def flaky(stage):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(stage)
    ch.run_stage = flaky
    ch.run_forever(idle_when_done=False)
    assert calls["n"] == 2 and io.gated == ["a"]
    assert any("boom" in line for line in paths[2].read_text().splitlines())
    assert any("crashed" in n for n in io.notes)
