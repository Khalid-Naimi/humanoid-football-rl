"""One 3D window that always shows the stage being trained, switching by itself.

  .venv/bin/python scripts/view_live.py

Every 20 s it looks at which stage the chain is training (stages in
chain/stages.json), and when that changes it closes the viewer and opens the
next stage's. Between stages the last window stays (close it and it stays closed
until the stage changes). Safe to leave running; it
only stops viewers it started itself.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from humanoid_football import view_live as vl

ROOT = Path(__file__).resolve().parent.parent
PERIOD = 20


def process_lines():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return out.splitlines()


def main():
    viewer, current = None, None
    mjpython = str(ROOT / ".venv" / "bin" / "mjpython")
    env_path = {"PYTHONPATH": "."}
    while True:
        stages = vl.read_json(ROOT / "chain" / "stages.json", [])
        by_name = {s["name"]: s for s in stages}
        state = vl.read_json(ROOT / "runs" / "chain_state.json", {})
        running = vl.running_stage(process_lines(), known=list(by_name))
        wanted = vl.next_target(current, running, vl.last_trained(stages, ROOT))
        if wanted and wanted != current:      # a window you closed stays closed until the next stage
            if viewer is not None and viewer.poll() is None:
                viewer.terminate()
                viewer.wait(timeout=10)
            command = vl.viewer_command(by_name[wanted], state, mjpython)
            print(time.strftime("%H:%M:%S"), "showing", wanted, flush=True)
            viewer = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **env_path})
            current = wanted
        time.sleep(PERIOD)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
