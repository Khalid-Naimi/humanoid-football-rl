"""Run all training stages one after another, unattended.

  caffeinate -i -s nohup .venv/bin/python scripts/chain.py &

Edit chain/stages.json to add stages while it runs. Restart-safe.
"""
from pathlib import Path

from humanoid_football.chain import Chain, RealIo

ROOT = Path(__file__).resolve().parent.parent


def main():
    (ROOT / "runs").mkdir(exist_ok=True)
    chain = Chain(RealIo(ROOT), ROOT / "chain" / "stages.json",
                  ROOT / "runs" / "chain_state.json", ROOT / "runs" / "chain.log")
    chain.log("chain started")
    chain.run()


if __name__ == "__main__":
    main()
