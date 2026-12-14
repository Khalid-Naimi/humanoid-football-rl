"""Download the MakeHuman body mesh, skeleton and skin weights (CC0 data).

Files are plain data (never executed) and checked against known SHA-256 hashes.
Source: https://github.com/makehumancommunity/makehuman  (assets are CC0 1.0)
"""
import hashlib
import urllib.request

from humanoid_football.human_load import ASSET_DIR

BASE = ("https://raw.githubusercontent.com/makehumancommunity/makehuman/"
        "master/makehuman/data/")
FILES = {
    "base.obj": ("3dobjs/base.obj",
                 "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"),
    "default.mhskel": ("rigs/default.mhskel",
                       "99f179bce0aa850b45d4191a1d0d234c5851f881c057439470ded3bddf729a24"),
    "default_weights.mhw": ("rigs/default_weights.mhw",
                            "0f3641d651ae3d00ad6b4ccee43142edb109d3bd909d27d9e4139ef1beed8625"),
    "targets/african-male-young.target": (
        "targets/macrodetails/african-male-young.target",
        "894abc1fbb3d28543a51fef16f89d5d4bdf9aa2e1534413339811a3d47818b7d"),
    "targets/asian-male-young.target": (
        "targets/macrodetails/asian-male-young.target",
        "ed2e8c191cb6b87b4a2d97c80486acb2604fa549316c7aa2a738a5d5a14334dc"),
    "targets/caucasian-male-young.target": (
        "targets/macrodetails/caucasian-male-young.target",
        "70e228ba7164737dae664454394536fc5935fa48d333c1a97d77e2dc6eacc5f5"),
}


def main():
    (ASSET_DIR / "targets").mkdir(parents=True, exist_ok=True)
    for name, (path, expected) in FILES.items():
        target = ASSET_DIR / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print("ok     ", name)
            continue
        data = urllib.request.urlopen(BASE + path, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"{name}: hash differs from the one we checked; not saved")
        target.write_bytes(data)
        print("fetched", name, len(data), "bytes")


if __name__ == "__main__":
    main()
