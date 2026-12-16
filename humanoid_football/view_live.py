"""Pick what the live 3D window should show: the stage the chain is training right now."""
import json
import re
from pathlib import Path

MODES = ("--kick", "--getup", "--loco", "--walk")
NAME = re.compile(r"scripts/train\.py.*--name (\S+)")


def running_stage(process_lines, known=None):
    """Name of the stage a train.py process is running (None if none; known = allowed names)."""
    for line in process_lines:
        found = NAME.search(line)
        if found and (known is None or found.group(1) in known):
            return found.group(1)
    return None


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
