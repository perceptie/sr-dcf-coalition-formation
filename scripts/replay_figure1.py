"""Execute the four policies in Figure 1 in PyBullet and compare with the archive.

Use Python 3.11, PyBullet 3.2.7 and a C++17 compiler. The published figure
always uses the original records. This independent run never changes them.
"""
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"src/sr_dcf_ras/eval")]
DATA = ROOT/"data/tiers_6_7"


def differences(raw, run):
    for metric in ("C", "TO", "contracts", "resolved", "truncated", "assembly", "interruptions"):
        if raw["metrics"][metric] != run["metrics"][metric]:
            yield metric
    if raw["physics_steps"] != run["physics_steps"]:
        yield "physics_steps"
    events = ("task", "team", "reason", "start", "end", "first_joint", "joint", "joint_segments", "arrivals")
    for field in events:
        if [e[field] for e in raw["contracts"]] != [e[field] for e in run["contracts"]]:
            yield "contract " + field
    for a, b in zip(raw["replay"]["frames"], run["replay"]["frames"], strict=True):
        if a["t"] != b["t"] or a["completed"] != b["completed"]:
            yield f"frame {a['t']}"
        for x, y in zip(a["robots"], b["robots"], strict=True):
            if any(x[k] != y[k] for k in ("id", "intention", "lock", "phase")):
                yield f"state of robot {x['id']} at {a['t']}"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    with TemporaryDirectory(prefix="sr-dcf-figure-") as tmp, ZipFile(DATA/"additional_runs.zip") as archive:
        os.environ.update(SR_DCF_CACHE=str(Path(tmp)/"cache"), T67_PROJECT=str(ROOT), SR_DCF_READ_ONLY_CACHE="0")
        import t67_common as design
        from t67_physics import simulate
        design.CODE = Path(tmp)
        example = design.read(DATA/"seed211_replay.json")
        scenarios = design.read(DATA/"scenarios.json.gz")
        assert len(example["policies"]) == 4
        different = []
        for arm, record in example["policies"].items():
            seed = record["actor_seed"] if arm in design.TRAINED else 0
            assert seed in design.actor_seeds(arm)
            cell = design.Cell("6a", example["layout"], example["seed"], arm, seed, W=example["W"])
            key = cell.file().relative_to(design.OUT).as_posix()
            content = (DATA/key).read_bytes() if (DATA/key).exists() else archive.read(key)
            raw = json.loads(gzip.decompress(content))
            h = raw["scenario_sha256"]
            assert h == record["scenario_sha256"]
            source = scenarios[h]["data"]
            assert sha256(design.packed(source).encode()).hexdigest() == h
            design.write(design.CODE/"inputs"/f"input_{cell.layout}_{cell.seed}.json", source)
            cfg, data = design.mission(cell)
            policy, digest = design.policy(arm, cell.actor_seed)
            assert digest == raw["actor_sha256"]
            run = json.loads(design.packed(simulate(cell, cfg, data, policy, None)))
            errors = list(differences(raw, run))
            d = abs(run["metrics"]["Dist"] - raw["metrics"]["Dist"])
            drift = max(math.hypot(x["x"]-y["x"], x["y"]-y["y"])
                        for a, b in zip(raw["replay"]["frames"], run["replay"]["frames"], strict=True)
                        for x, y in zip(a["robots"], b["robots"], strict=True))
            print(arm, run["metrics"], f"distance difference {d:.4g} m, max frame offset {drift:.4g} m",
                  f"{len(errors)} event or state differences", flush=True)
            if errors or not (d < 1.e-8 and drift < 1.e-8):
                different.append((arm, errors[:5], d, drift))
        if different:
            raise ValueError(f"Re-execution departed from archived trajectories: {different}")
        print("All four traces agree on events, robot states and positions at the sampled times.")


if __name__ == "__main__":
    main()
