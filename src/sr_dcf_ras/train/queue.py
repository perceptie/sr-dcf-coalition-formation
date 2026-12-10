"""Execute the registered 27 independent runs at measured GPU-0 concurrency."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import sys
import time
import threading

from .benchmark import launch
from .curriculum import FAMILIES, SEEDS
from .verify import verify
from .profile import sample


def run(work):
    work=work.resolve()
    lock=(work/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selected=json.loads((work/"pilot/final/selection.json").read_text())["selected"]
    if selected["peak_gpu_mib"]>=8192:
        raise RuntimeError("benchmark exceeded GPU allocation")
    logs=work/"logs"
    def one(family,seed):
        output=work/"models"
        folder=output/family/str(seed)
        if not (folder/"finished.json").exists():
            launch(family,seed,output,selected["workers"],180,
                   logs/f"{family}_{seed}.log",selected["microbatch"])
        result=verify(folder,family,seed,parity=True)
        print(json.dumps(result),flush=True)
    epoch=time.time_ns()
    stop=logs/f"train_resources_{epoch}.stop"
    monitor=threading.Thread(target=sample,args=(logs/f"train_resources_{epoch}.csv",stop),daemon=True)
    monitor.start()
    failed=[]
    with ThreadPoolExecutor(selected["jobs"]) as pool:
        jobs={pool.submit(one,f,s):(f,s) for f in FAMILIES for s in SEEDS}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as exc:
                failed.append((jobs[future],repr(exc)))
                print(json.dumps({"failed":failed[-1]}),file=sys.stderr,flush=True)
    stop.touch()
    monitor.join()
    if failed:
        raise RuntimeError(f"{len(failed)} runs require review: {failed}")


if __name__=="__main__":
    run(Path(sys.argv[1]))
