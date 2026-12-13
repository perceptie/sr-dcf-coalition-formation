"""Re-aggregate released simulations in an isolated workspace, without rolling out policies.

Run from a repository checkout with Python 3.11 or 3.12. No published
file is overwritten. Use --keep to retain the comparison tables.
"""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SRC = ROOT / "src"
sys.path[:0] = [str(SRC), str(SRC / "sr_dcf_ras/eval")]
sys.dont_write_bytecode = True


def verify(root):
    lines = (root/"SHA256SUMS").read_text().splitlines()
    for line in lines:
        h, name = line.split(None, 1)
        if sha256((root/name).read_bytes()).hexdigest() != h:
            raise ValueError(f"SHA-256 mismatch for {name}")
    print(f"Verified {len(lines)} checksums in {root.name}", flush=True)


def compare(name, published, rebuilt):
    """Allow floating point summation differences across BLAS and NumPy builds."""
    if published.read_bytes() == rebuilt.read_bytes():
        print(name, "identical bytes", flush=True)
        return
    max_abs, changed = 0., 0
    with published.open(encoding="utf-8-sig", newline="") as f, rebuilt.open(encoding="utf-8-sig", newline="") as g:
        expected, actual = csv.reader(f), csv.reader(g)
        header = next(expected)
        if header != next(actual):
            raise ValueError(f"Column mismatch for {name}")
        for i, (left, right) in enumerate(zip(expected, actual, strict=True), start=2):
            for col, x, y in zip(header, left, right, strict=True):
                if x == y:
                    continue
                try:
                    a, b = float(x), float(y)
                except ValueError as exc:
                    raise ValueError((name, i, col, x, y)) from exc
                tol = 0. if "holm" in col or col.endswith("_p") else 1.e-11
                if not math.isclose(a,b,rel_tol=1.e-12,abs_tol=tol):
                    raise ValueError((name, i, col, x, y))
                max_abs = max(max_abs,abs(a-b))
                changed += 1
    print(name, f"{changed} numeric fields with different representations, largest absolute change {max_abs:.3g}", flush=True)


def check_tables(source, rebuilt, keep):
    for f in sorted(source.glob("*.csv")):
        if f.name in ("preliminary_pcfarev.csv","binding.csv"):
            continue
        compare(f.name, f, rebuilt / f.name)
        if keep:
            out = keep / source.name / f.name
            out.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(rebuilt/f.name, out)


def controls(source):
    cells=json.loads((source / "wireless_controls.json").read_bytes())["cells"]
    assert len(cells)==72
    measured=[Counter() for _ in cells]
    with gzip.open(source / "controlled_handshakes.csv.gz","rt",newline="") as src:
        for row in csv.DictReader(src):
            index=int(row["cell"])
            assert 0<=index<len(cells)
            c=cells[index]
            count=measured[index]
            assert index==c["cell"] and int(row["trial"])==count["trials"]
            mask=(1<<(c["k"]-1))-1
            heard,ack=int(row["propose_received"]),int(row["acks_received"])
            assert 0<=heard<=mask and ack>=0 and ack & ~heard == 0
            vote=ack==mask
            delivered=0
            for j in range(4):
                val=row[f"commit_{j}"]
                assert bool(val)==(j<=c["retries"])
                bits=int(val or 0)
                assert 0<=bits<=mask and (vote or not bits)
                delivered|=bits
            count.update(trials=1,decision=int(vote),full=int(delivered==mask),
                         partial=int(vote and delivered!=mask))
    assert sum(r["trials"] for r in measured)==240000
    for c,count in zip(cells,measured,strict=True):
        peers=c["k"]-1
        vote=(1-c["p"])**(2*peers)
        full=vote*(1-c["p"]**(1+c["retries"]))**peers
        limit=math.sqrt(math.log(2*3*len(cells)/.05)/(2*count["trials"]))
        assert c["trials"]==count["trials"] and c["tolerance"]==limit
        for name,truth in [("decision",vote),("full",full),("partial",vote-full)]:
            assert count[name]==c[name] and abs(truth-c[name+"_theory"])<1.e-14
            error=count[name]/count["trials"]-truth
            assert abs(error-c[name+"_error"])<1.e-14 and abs(error)<=limit
    latency=json.loads((source/"latency.json").read_bytes())
    assert [len(rec["trials"]) for rec in latency["graphs"]]==[200]*4
    print("240000 handshake masks | 216 probability checks | 800 archived timing pairs",flush=True)


def kinematic(keep):
    import t15_tables as impl
    source = DATA / "tiers_1_5"
    controls(source)
    # The released JSONL concatenates shards by the sorted key used in load_all.
    for tier in range(1,6):
        with gzip.open(source / f"raw/tier{tier}.jsonl.gz", "rb") as merged:
            for key, _, methods in sorted(impl.batches([tier]), key=lambda w:w[0]):
                path = impl.OUT / "shards" / (key+".jsonl.gz")
                path.parent.mkdir(exist_ok=True, parents=True)
                with gzip.open(path,"xb",compresslevel=1) as shard:
                    for method in methods:
                        line = next(merged)
                        shard.write(line)
            assert next(merged,None) is None
    for filename in ("wireless_controls.json","controlled_handshakes.csv.gz","latency.json","fenced_checks.json"):
        shutil.copyfile(source / filename, impl.OUT / filename)
    counts = impl.main(statistics_only=True)
    assert sum(group["rows"] for group in counts.values()) == 56010
    check_tables(source, impl.PACK, keep)


def compare_preliminary(records, raw_paths):
    with (records / "preliminary_pcfarev.csv").open() as f:
        pilot = {(r["layout"],int(r["seed"]),int(r["W"])):r for r in csv.DictReader(f)}
    assert len(pilot)==40
    differences={}
    for path in sorted(raw_paths):
        case=json.loads(gzip.decompress(path.read_bytes()))
        key=tuple(case["cell"][k] for k in ("layout","seed","W"))
        row=pilot.pop(key)
        assert int(row["completed"])==case["metrics"]["C"]
        assert int(row["assembly_timeouts"])==case["metrics"]["TO"]
        dist=case["metrics"]["Dist"]-float(row["fleet_distance"])
        reserved=sum(len(contract["team"])*(contract["end"]-contract["start"]) for contract in case["contracts"])
        duration=reserved-float(row["reserved_robot_seconds"])
        if max(abs(dist), abs(duration))>1.e-9:
            differences[key]=dict(distance_m=dist, reserved_robot_seconds=duration)
    assert not pilot
    print("Preliminary comparison, changes above 1e-9:",differences,flush=True)


def contact(keep):
    import t67_common as cfg
    import t67_analyze as impl
    source = DATA / "tiers_6_7"
    expected={cell.file().relative_to(cfg.OUT).as_posix() for sequence in cfg.matrix() for cell in sequence}
    assert len(expected)==7400
    # Extract only names computed from the prescribed simulation matrix.
    paths = {p.relative_to(source).as_posix():p for p in (source/"raw").glob("*/*.json.gz")}
    with ZipFile(source/"additional_runs.zip") as archive:
        rest = set(archive.namelist())
        assert len(rest)==len(archive.namelist())==6320
        assert len(paths)==1080 and not rest.intersection(paths) and rest.union(paths)==expected
        for key in sorted(expected):
            path = cfg.OUT / key
            path.parent.mkdir(parents=True,exist_ok=True)
            if key in paths:
                shutil.copyfile(paths[key],path)
            else:
                path.write_bytes(archive.read(key))
    stored=cfg.read(source/"scenarios.json.gz")
    inputs=cfg.CODE / "inputs"
    inputs.mkdir(exist_ok=True,parents=True)
    hashes={}
    with (source/"missions.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["tier"]=="6a":
                key=row["layout"],int(row["seed"])
                h=row["scenario_sha256"]
                assert hashes.setdefault(key,h)==h
    assert len(hashes)==20
    for (layout,seed),h in hashes.items():
        job=stored[h]["data"]
        assert sha256(cfg.packed(job).encode()).hexdigest()==h
        cfg.write(inputs / f"input_{layout}_{seed}.json", job)
    compare_preliminary(source,(cfg.OUT/"raw/6a").glob("*_PCFARev_*.json.gz"))
    impl.main()
    summary=cfg.read(cfg.OUT/"summary.json")
    original=cfg.read(source/"summary.json")
    assert summary.keys()==original.keys()
    for key in ("counts","checks"):
        assert summary[key]==original[key]
    for key in ("arms","correlations"):
        for x,y in zip(summary[key],original[key],strict=True):
            assert x.keys()==y.keys()
            for k,v in x.items():
                if v!=y[k]:
                    assert isinstance(v,float) and math.isclose(v,y[k],rel_tol=1.e-12,abs_tol=1.e-11),(key,k,v,y[k])
    assert cfg.read(cfg.OUT/"scenarios.json.gz")==stored
    assert cfg.read(cfg.OUT/"seed211_replay.json")==cfg.read(source/"seed211_replay.json")
    check_tables(source,cfg.OUT,keep)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the archived evaluation checks remain enabled.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part",choices=["all","kinematic","contact"],default="all")
    parser.add_argument("--keep",type=Path,help="A new directory to keep the recalculated CSVs")
    args=parser.parse_args()
    keep=args.keep.resolve() if args.keep else None
    if keep:
        keep.mkdir(parents=True,exist_ok=False)
    for folder in ("data","models"):
        verify(ROOT/folder)
    origin=Path.cwd()
    with TemporaryDirectory(prefix="sr-dcf-") as temp:
        base=Path(temp).resolve()
        try:
            os.chdir(base)
            os.environ["T67_PROJECT"]=str(base)
            os.environ["SR_DCF_CACHE"]=str(base/"cache")
            shutil.copytree(ROOT/"models",base/"models")
            if args.part in ("all","contact"):
                contact(keep)
            if args.part in ("all","kinematic"):
                kinematic(keep)
        finally:
            os.chdir(origin)
    print("Re-aggregation complete.", flush=True)


if __name__=="__main__":
    main()
