"""Collect runtime, fixed model and routing receipts, then seal all delivered evidence."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from t67_common import CODE, OUT, ROOT, sha_file, write

KIN=os.environ.get("SR_DCF_KIN_PYTHON", sys.executable)
PHYS=os.environ.get("SR_DCF_PHYS_PYTHON", sys.executable)
MODULES=("env","models","baselines","wireless","risk","coupled","train","tests")


def probe(python,pkgs):
    code=("import json,sys,importlib.metadata as m; print(json.dumps(dict(executable=sys.executable,"
          "version=sys.version,packages={p:m.version(p) for p in "+repr(pkgs)+"})))")
    return json.loads(subprocess.check_output([python,"-B","-c",code],text=True))


def seal():
    assert (OUT/"tiers_6_7_report.md").is_file()
    srcs=sorted(p for name in MODULES for p in (ROOT/"sr_dcf_ras"/name).rglob("*") if p.suffix in (".cpp",".py"))
    cache=ROOT/"cache"
    tables={}
    for layout in ("rooms","aisles","warehouse","multi_room"):
        path,=cache.glob(layout+"-16-*")
        rows=(path/"ready").read_bytes()
        assert all(v==1 for v in rows)
        tables[layout]=dict(directory=path.name,ready=len(rows),
                            sha256={f:sha_file(path/f) for f in ("dist","first","ready")})
    scripts=sorted(CODE.glob("t67_*.py"))
    copies=OUT/"source"
    copies.mkdir(exist_ok=True)
    for s in scripts:
        shutil.copyfile(s,copies/s.name)
    cpuinfo=Path("/proc/cpuinfo").read_text()
    cpu=next(z.split(":",1)[1].strip() for z in cpuinfo.splitlines() if z.startswith("model name"))
    cbc=subprocess.check_output([KIN,"-B","-c","import pulp;print(pulp.PULP_CBC_CMD().path)"],text=True).strip()
    deps=dict(kinematic=probe(KIN,["numpy","pulp"]),physics=probe(PHYS,["numpy","pybullet"]),
              solver_executable=cbc,solver_sha256=sha_file(Path(cbc)),
              solver_version=subprocess.run([cbc,"-stop"],text=True,capture_output=True,check=True).stdout)
    write(OUT/"provenance.json",dict(
        host=platform.node(),kernel=platform.release(),cpu=cpu,logical_cpus=os.cpu_count(),
        sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dependencies=deps,
        project_root=str(ROOT),working_copy=str(CODE),shared_cache=str(cache),max_concurrent_cpu_workers=48,
        threads=dict(OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1),
        cuda_visible_devices="",SR_DCF_READ_ONLY_CACHE=1,dt_physics_s=1/60,
        wireless=dict(R_comm_m=8.,R_view_m=8.,p_coll=.15,Delta_clk_ms=50,guard_ms=100,h_s=.2),
        core_sha256={str(p.relative_to(ROOT)):sha_file(p) for p in srcs},
        evaluation_sha256={p.name:sha_file(p) for p in scripts},
        routing_tables=tables,table_library={p.name:sha_file(p) for p in cache.glob("tables-*.so")},
        raw_input_sha256={p.name:sha_file(p) for p in (CODE/"inputs").glob("*.json")},
        invocations=[
          ["kinematic","7a 7b --workers 12 --smoke --log kin_smoke"],
          ["kinematic","7a 7b --workers 14 --log kin"],
          ["physics","6a 6b risk sweep 7c --workers 32 --smoke --log physical"],
          ["physics","6a 6b risk sweep --workers 32 --log six"],
          ["physics","7c --workers 2 --seed-max 211 --log seven_c_211"],
          ["physics","7c --workers 2 --seed-min 212 --seed-max 212 --log seven_c_212"],
          ["physics","7c --workers 32 --seed-min 213 --log seven_c_rest"],
        ]))
    manifest=OUT/"SHA256SUMS"
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p!=manifest)
    assert not any(p.name.endswith(".partial") or p.name==".DS_Store" for p in files)
    manifest.write_text("".join(f"{sha_file(p)}  {p.relative_to(OUT)}\n" for p in files))
    result=subprocess.run(["sha256sum","--check","--quiet",manifest.name],cwd=OUT,check=True)
    print(len(files),sha_file(manifest),flush=True)


if __name__=="__main__":
    seal()

