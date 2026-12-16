"""Pick what the live 3D window should show: the stage the chain is training right now."""
import json
import re
from pathlib import Path

MODES = ("--kick", "--getup", "--track", "--host", "--loco", "--walk")
NAME = re.compile(r"scripts/train\.py.*--name (\S+)")


def running_stage(process_lines, known=None):
    """Name of the stage a train.py process is running (None if none; known = allowed names)."""
    for line in process_lines:
        found = NAME.search(line)
        if found and (known is None or found.group(1) in known):
            return found.group(1)
    return None


def train_pid(process_lines, name):
    """Process id of the train.py running stage `name`, from `ps -eo pid,args` lines."""
    for line in process_lines:
        found = NAME.search(line)
        if found and found.group(1) == name:
            return int(line.split(None, 1)[0])
    return None


def code_stamp(root):
    """Newest edit time of the code a viewer runs (the package and the scripts)."""
    times = [path.stat().st_mtime for folder in ("humanoid_football", "scripts")
             for path in (Path(root) / folder).glob("*.py")]
    return max(times, default=0.0)


def is_stale(shown, now):
    """True when the open window no longer matches: other stage, training restarted, code edited.

    Both are (stage, training pid, code stamp); no pid now (between trainings) is not a change."""
    if shown is None or shown[0] != now[0] or shown[2] != now[2]:
        return True
    return now[1] is not None and shown[1] != now[1]


def last_trained(stages, root):
    """The stage whose run folder was saved most recently (None if none has one)."""
    best, newest = None, -1.0
    for stage in stages:
        saved = Path(root) / "runs" / stage["name"] / "progress.json"
        if saved.exists() and saved.stat().st_mtime > newest:
            best, newest = stage["name"], saved.stat().st_mtime
    return best


def next_target(current, running, last_done):
    """Show the running stage; between stages keep the current one; at start the newest."""
    return running or current or last_done


def viewer_command(stage, state, python):
    """Command line that opens the viewer for one stage (its mode, run folder, target steps)."""
    total = state.get(stage["name"], {}).get("target", stage["steps"])
    mode = [a for a in stage["train_args"] if a in MODES]
    return [python, "scripts/view.py", *mode, "--run", f"runs/{stage['name']}",
            "--total", str(int(total))]


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def run_is_saved(folder):
    """True once a training run has written the robot the viewer needs (first save comes after a while)."""
    return all((Path(folder) / name).exists() for name in ("model.zip", "vecnorm.pkl"))
