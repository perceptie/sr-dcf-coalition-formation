"""Independently verify delivery files, local trained inputs, core source, and replay sources."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def verify(evidence,code,inputs,remote_sum):
    manifest=evidence/"SHA256SUMS"
    assert digest(manifest)==remote_sum
    items={}
    for line in manifest.read_text().splitlines():
        value,name=line.split("  ",1)
        assert name not in items and not Path(name).is_absolute() and ".." not in Path(name).parts
        items[name]=value
    actual={p.relative_to(evidence).as_posix() for p in evidence.rglob("*") if p.is_file() and p!=manifest}
    assert set(items)==actual,(set(items)-actual,actual-set(items))
    for name,expected in items.items():
        assert expected==digest(evidence/name),name
    prov=json.loads((evidence/"provenance.json").read_text())
    source=prov["core_sha256"]
    actors=json.loads((evidence/"verified_inputs.json").read_text())["models"]
    for name,expected in source.items():
        assert digest(code/name)==expected,name
    for name,expected in actors.items():
        assert digest(evidence.parent/name)==expected,name
    for name,expected in prov["evaluation_sha256"].items():
        assert digest(code/"sr_dcf_ras/eval"/name)==digest(evidence/"source"/name)==expected,name
    for name,expected in prov["raw_input_sha256"].items():
        assert digest(inputs/name)==expected,name
    assert len(actors)==27 and len(prov["raw_input_sha256"])==20
    print(f"Verified {len(items)} delivered files, {len(source)} shared core sources, {len(actors)} models, "
          f"{len(prov['raw_input_sha256'])} archived inputs and {len(prov['evaluation_sha256'])} evaluator sources.")
    print(remote_sum+"  SHA256SUMS")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path)
    p.add_argument("code",type=Path)
    p.add_argument("inputs",type=Path)
    p.add_argument("remote_manifest_sha256")
    args=p.parse_args()
    verify(args.evidence,args.code,args.inputs,args.remote_manifest_sha256)

