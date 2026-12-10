"""Measure identical ten-update workloads before choosing worker concurrency."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .profile import sample


def launch(job, seed, root, workers, updates, logfile, microbatch):
    cmd=[sys.executable,"-m","sr_dcf_ras.train.fit",job,str(seed),"--out",str(root),
         "--workers",str(workers),"--updates",str(updates),"--microbatch",str(microbatch)]
    with logfile.open("a") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


def profile_set(root, jobs, workers):
    name=f"j{jobs}_w{workers}"
    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    stamp=folder/"complete.json"
    if stamp.exists():
        return json.loads(stamp.read_text())
    stop=folder/"stop"
    stop.unlink(missing_ok=True)
    tic=time.monotonic()
    with ThreadPoolExecutor(jobs+1) as pool:
        monitor=pool.submit(sample,folder/"resources.csv",stop)
        try:
            futures=[pool.submit(launch,"sr_dcf",730101,folder/f"replica{i}",workers,10,
                                 folder/f"run{i}.log",256) for i in range(jobs)]
            for future in futures:
                future.result()
        finally:
            stop.touch()
        monitor.result()
    wall=time.monotonic()-tic
    with (folder/"resources.csv").open() as stream:
        samples=list(csv.DictReader(stream))
    row=dict(jobs=jobs,workers=workers,microbatch=256,wall_s=wall,updates_per_hour=jobs*10*3600/wall,
             cpu_mean_pct=float(np.mean([float(r["cpu_pct"]) for r in samples])),
             gpu_mean_pct=float(np.mean([float(r["gpu_pct"]) for r in samples])),
             peak_gpu_mib=max(int(r["gpu_mib"]) for r in samples),
             min_available_gib=min(float(r["mem_available_gib"]) for r in samples))
    stamp.write_text(json.dumps(row,indent=2)+"\n")
    print(json.dumps(row),flush=True)
    return row


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    rows=[]
    for jobs,workers in ((1,24),(3,16),(4,16)):
        result=profile_set(root,jobs,workers)
        rows.append(result)
        if result["peak_gpu_mib"] >= 8192 or result["min_available_gib"] < 8:
            break
    feasible=[r for r in rows if r["peak_gpu_mib"]<8192 and r["min_available_gib"]>=8]
    selected=max(feasible,key=lambda r:r["updates_per_hour"])
    (root/"selection.json").write_text(json.dumps(dict(candidates=rows,selected=selected),indent=2)+"\n")
