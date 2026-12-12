"""Frozen inputs, keyed independently of the order of CSV rows."""
from pathlib import Path
import os
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
LOCAL = HERE.name == "src" and HERE.parent.name == "figures"
ROOT = Path(os.environ.get("SR_DCF_RELEASE", HERE.parents[3] / "release/sr-dcf-coalition-formation" if LOCAL else HERE.parent))
OUTPUT = Path(os.environ.get("SR_DCF_OUT", HERE.parents[1] if LOCAL else ROOT / "supplementary"))
A = ROOT / "data/tiers_1_5"
B = ROOT / "data/tiers_6_7"

def frame(path):
    return pd.read_csv(path, float_precision="round_trip")

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

a = frame(A / "summary.csv").set_index(["tier", "subset", "method"], verify_integrity=True)
b = frame(B / "summary.csv").set_index(["tier", "regime", "arm"], verify_integrity=True)
pa = frame(A / "paired.csv").set_index(["tier", "subset", "family", "metric", "left", "right"], verify_integrity=True)
pb = frame(B / "paired_statistics.csv").set_index(["tier", "regime", "family", "reference", "comparator", "metric"], verify_integrity=True)
missions = frame(B / "missions.csv")
replay = load(B / "seed211_replay.json")
assert len(missions) == 7400
assert len({p["scenario_sha256"] for p in replay["policies"].values()}) == 1
