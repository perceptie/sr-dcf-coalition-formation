"""Frozen inputs, keyed independently of the order of CSV rows."""
from pathlib import Path
import os
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
LOCAL = HERE.name == "src" and HERE.parent.name == "figures"
ROOT = Path(os.environ.get("SR_DCF_RELEASE", HERE.parents[3] / "release/sr-dcf-coalition-formation" if LOCAL else HERE.parent))
OUTPUT = Path(os.environ.get("SR_DCF_OUT", HERE.parents[1] if LOCAL else ROOT / "outputs/rebuilt"))
A = ROOT / "data/tiers_1_5"
B = ROOT / "data/tiers_6_7"

def frame(path):
    return pd.read_csv(path, float_precision="round_trip")

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def keyed(path, keys):
    data = frame(path).set_index(keys)
    if not data.index.is_unique:
        raise ValueError(f"Repeated keys in {path.name}")
    return data

a = keyed(A / "summary.csv", ["tier", "subset", "method"])
b = keyed(B / "summary.csv", ["tier", "regime", "arm"])
pa = keyed(A / "paired.csv", ["tier", "subset", "family", "metric", "left", "right"])
pb = keyed(B / "paired_statistics.csv", ["tier", "regime", "family", "reference", "comparator", "metric"])
missions = frame(B / "missions.csv")
replay = load(B / "seed211_replay.json")
def seed_statistics():
    return keyed(OUTPUT / "analysis/seed_comparisons.csv",
                 ["tier", "regime", "family", "reference", "comparator", "metric"])

assert len(missions) == 7400
assert len({p["scenario_sha256"] for p in replay["policies"].values()}) == 1
