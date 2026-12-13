"""Diagnostic replays of 40 archived PCFARev inputs with two observation schedules.

The second schedule postpones the first presence check of each new contract
to the next physics step. All other code and inputs remain fixed. This is a
sensitivity check, not a reconstruction of the missing pilot trajectories.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"src/sr_dcf_ras/eval")]
B = ROOT/"data/tiers_6_7"


def outcomes(x):
    m = x["metrics"]
    return (m["C"], m["TO"], m["Dist"],
            sum(len(c["team"])*(c["end"]-c["start"]) for c in x["contracts"]))


def compare(a, b):
    return a[:2] == b[:2] and all(isclose(x,y,abs_tol=1.e-8,rel_tol=0)
                                  for x,y in zip(a[2:],b[2:],strict=True))


def key_events(x):
    return [(c["task"], c["team"], c["start"], c["end"], c["reason"]) for c in x["contracts"]]


def check(selection):
    import t67_common as design
    import t67_physics as physics

    class NextStep(physics.PhysicalEnv):
        def observe(self,c,u,pos):
            if self.t != c["start"]:
                super().observe(c,u,pos)

    with (B/"preliminary_pcfarev.csv").open() as f:
        pilot = {(r["layout"],int(r["seed"]),int(r["W"])):
                 (int(r["completed"]),int(r["assembly_timeouts"]),float(r["fleet_distance"]),
                  float(r["reserved_robot_seconds"])) for r in csv.DictReader(f)}
    assert len(pilot)==40
    inputs = design.read(B/"scenarios.json.gz")
    different, errors = [], []
    maxima = {"on_binding": [0.,0.], "next_step": [0.,0.]}
    selected = [k for k in pilot if selection=="all" or k==("rooms",214,8)]
    with ZipFile(B/"additional_runs.zip") as archive:
        for i,key in enumerate(selected,1):
            layout,seed,window=key
            cell=design.Cell("6a",layout,seed,"PCFARev",W=window)
            name=cell.file().relative_to(design.OUT).as_posix()
            raw=json.loads(gzip.decompress(archive.read(name)))
            h=raw["scenario_sha256"]
            job=inputs[h]["data"]
            assert sha256(design.packed(job).encode()).hexdigest()==h
            design.write(design.CODE/"inputs"/f"input_{layout}_{seed}.json",job)
            def execute():
                cfg,data=design.mission(cell)
                actor,digest=design.policy(cell.arm,0)
                assert digest is None and raw["actor_sha256"] is None
                return json.loads(design.packed(physics.simulate(cell,cfg,data,actor,None)))
            current=execute()
            with patch.object(physics,"PhysicalEnv",NextStep):
                later=execute()
            for label,run,reference in (("on_binding",current,outcomes(raw)),("next_step",later,pilot[key])):
                for index in (2,3):
                    delta=abs(outcomes(run)[index]-reference[index])
                    maxima[label][index-2]=max(maxima[label][index-2],delta)
            if not compare(outcomes(current),outcomes(raw)) or key_events(current)!=key_events(raw):
                errors.append((key,"current",outcomes(current),outcomes(raw)))
            if not compare(outcomes(later),pilot[key]):
                errors.append((key,"delayed",outcomes(later),pilot[key]))
            if not compare(outcomes(current),outcomes(later)):
                different.append(key)
                print("Scene",key,flush=True)
                for name,x in (("on binding",current),("next step",later)):
                    print(name,outcomes(x))
                    for c in x["contracts"]:
                        if c["task"]==9 or c["start"]>=68:
                            print(" ",c["task"],c["team"],c["start"],c["first_joint"],c["end"],c["reason"])
                print("archived preliminary",pilot[key],flush=True)
            if i%5==0:
                print(i,"of",len(selected),"checked",flush=True)
    print("Outcomes sensitive to observation order:",different)
    print("Max absolute distance and occupancy errors:",maxima)
    if errors:
        raise ValueError(f"{len(errors)} comparisons differ from archives. First examples: {errors[:3]}")
    print(f"Paired cases matching all four recorded outcomes: {len(selected)}/{len(selected)}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all",action="store_true",help="Run all 40 pairs instead of the differing pair only")
    args=ap.parse_args()
    with TemporaryDirectory(prefix="sr-dcf-pilot-") as tmp:
        os.environ.update(SR_DCF_CACHE=str(Path(tmp)/"cache"),T67_PROJECT=str(ROOT),SR_DCF_READ_ONLY_CACHE="0")
        import t67_common
        t67_common.CODE=Path(tmp)
        check("all" if args.all else "case")
