"""The live viewer follows whatever the chain is training right now."""
import json

from humanoid_football import view_live as vl

STAGES = [
    {"name": "kick1", "steps": 80, "train_args": ["--kick"]},
    {"name": "getup2", "steps": 60, "train_args": ["--getup"], "init_from": "getup1"},
    {"name": "loco1", "steps": 50, "train_args": ["--loco"]},
    {"name": "walk11", "steps": 20, "train_args": ["--walk"]},
]
PS = [
    "/usr/bin/python scripts/chain.py",
    "/usr/bin/python scripts/train.py --getup --steps 60000000 --envs 8 --name getup2 --init runs/getup1",
    "/usr/bin/python scripts/train.py --getup --steps 60000000 --envs 8 --name getup2 --init runs/getup1",
]


def test_running_stage_is_read_from_the_process_list():
    assert vl.running_stage(PS) == "getup2"


def test_nothing_running_gives_none():
    assert vl.running_stage(["/usr/bin/python scripts/chain.py"]) is None


def test_smoke_runs_and_other_names_are_ignored_unless_in_stages():
    lines = ["python scripts/train.py --getup --name smoke_getup --steps 3000"]
    assert vl.running_stage(lines, known=[s["name"] for s in STAGES]) is None


def test_viewer_command_uses_the_stage_mode_run_folder_and_target():
    state = {"getup2": {"target": 90_000_000}}
    cmd = vl.viewer_command(STAGES[1], state, "mjpython")
    assert cmd[:2] == ["mjpython", "scripts/view.py"]
    assert "--getup" in cmd and cmd[cmd.index("--run") + 1] == "runs/getup2"
    assert cmd[cmd.index("--total") + 1] == "90000000"


def test_total_falls_back_to_the_stage_steps():
    cmd = vl.viewer_command(STAGES[2], {}, "mjpython")
    assert cmd[cmd.index("--total") + 1] == "50"


def test_unknown_mode_gives_a_plain_viewer():
    cmd = vl.viewer_command({"name": "x", "steps": 5, "train_args": []}, {}, "mjpython")
    assert not any(a in cmd for a in ("--kick", "--getup", "--loco", "--walk"))


def test_pick_keeps_the_current_viewer_between_stages():
    assert vl.next_target(current="getup2", running=None, last_done="getup2") == "getup2"
    assert vl.next_target(current="getup2", running="loco1", last_done=None) == "loco1"
    assert vl.next_target(current=None, running=None, last_done="kick1") == "kick1"
    assert vl.next_target(current=None, running=None, last_done=None) is None


def test_last_done_is_the_newest_stage_with_a_saved_run(tmp_path):
    for name in ("kick1", "getup1"):
        (tmp_path / "runs" / name).mkdir(parents=True)
        (tmp_path / "runs" / name / "progress.json").write_text(json.dumps({"num_timesteps": 5}))
    assert vl.last_trained(STAGES + [{"name": "getup1", "steps": 1, "train_args": ["--getup"]}], tmp_path) == "getup1"


def test_train_pid_is_read_from_a_ps_line_with_pid():
    lines = ["  101 /usr/bin/python scripts/chain.py",
             " 4242 /usr/bin/python scripts/train.py --getup --name getup2 --init runs/getup1"]
    assert vl.train_pid(lines, "getup2") == 4242
    assert vl.train_pid(lines, "kick1") is None


def test_code_stamp_changes_when_a_source_file_is_edited(tmp_path):
    package = tmp_path / "humanoid_football"
    package.mkdir()
    (tmp_path / "scripts").mkdir()
    source = package / "env.py"
    source.write_text("a = 1")
    first = vl.code_stamp(tmp_path)
    assert vl.code_stamp(tmp_path) == first
    import os
    os.utime(source, (first + 10, first + 10))
    assert vl.code_stamp(tmp_path) == first + 10


def test_code_stamp_of_an_empty_folder_is_zero(tmp_path):
    assert vl.code_stamp(tmp_path) == 0.0


def test_viewer_is_stale_when_stage_training_process_or_code_changed():
    base = ("getup2", 4242, 100.0)
    assert not vl.is_stale(base, ("getup2", 4242, 100.0))
    assert vl.is_stale(base, ("getup2", 4300, 100.0))      # training restarted (new code)
    assert vl.is_stale(base, ("getup2", 4242, 101.0))      # source edited
    assert vl.is_stale(base, ("loco1", 4242, 100.0))
    assert vl.is_stale(None, base)


def test_a_pause_between_trainings_does_not_make_the_viewer_stale():
    assert not vl.is_stale(("getup2", 4242, 100.0), ("getup2", None, 100.0))


def test_viewer_command_passes_the_track_flag_for_clip_following_getup():
    stage = {"name": "getup3", "steps": 60, "train_args": ["--getup", "--track"]}
    command = vl.viewer_command(stage, {}, "py")
    assert command[2:4] == ["--getup", "--track"] and "runs/getup3" in command


def test_run_is_saved_only_when_both_files_exist(tmp_path):
    assert not vl.run_is_saved(tmp_path)
    (tmp_path / "model.zip").write_text("x")
    assert not vl.run_is_saved(tmp_path)
    (tmp_path / "vecnorm.pkl").write_text("x")
    assert vl.run_is_saved(tmp_path)
