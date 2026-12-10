"""Sample whole-host CPU and the single authorized GPU during a finite benchmark."""
import argparse
import csv
from pathlib import Path
import subprocess
import time


def cpu():
    fields = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(fields), fields[3]+fields[4]


def sample(output, stop):
    total, idle = cpu()
    with output.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("unix_s","gpu_mib","gpu_pct","cpu_pct","mem_available_gib","load1"))
        while not stop.exists():
            gpu = subprocess.check_output(["nvidia-smi","-i","0",
                "--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
            memory, usage = map(int,gpu.strip().split(","))
            now, idle_now = cpu()
            busy = 100*(1-(idle_now-idle)/max(1,now-total))
            available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
            writer.writerow([time.time(),memory,usage,round(busy,3),int(available.split()[1])/2**20,
                             Path("/proc/loadavg").read_text().split()[0]])
            stream.flush()
            total,idle=now,idle_now
            time.sleep(3)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("stop",type=Path)
    args=p.parse_args()
    sample(args.output,args.stop)
