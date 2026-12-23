"""Write standalone MuJoCo XML files for scenarios.

    python -m visionaid.runners.export_xml                 # all scenarios
    python -m visionaid.runners.export_xml pole curb --out outputs_run/xml
"""
from __future__ import annotations

import argparse

from ..config.loader import load_config
from ..sim.scene_builder import SCENARIO_DIR, export_scene_xml, load_scenario


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*", help="scenario names (default: all)")
    ap.add_argument("--out", default="outputs_run/xml")
    args = ap.parse_args()
    cfg = load_config()
    names = args.scenarios or sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
    for n in names:
        print(export_scene_xml(load_scenario(n), cfg, f"{args.out}/{n}.xml"))


if __name__ == "__main__":
    main()
