import json
import os
from pathlib import Path
import sys


def main():
    ranks, threads = map(int, sys.argv[1:3])
    cpus = list(map(int, sys.argv[3].split(",")))
    probe, command = sys.argv[4], sys.argv[5:]
    rank = int(os.environ.get("PMI_RANK", "0" if ranks == 1 else ""))
    if (
        not 0 <= rank < ranks
        or len(set(cpus)) != len(cpus)
        or len(cpus) != ranks * threads
    ):
        raise ValueError("invalid rank or CPU plan")
    mask = cpus[rank * threads : (rank + 1) * threads]
    if not set(mask) <= os.sched_getaffinity(0):
        raise RuntimeError("planned CPUs missing from inherited Slurm mask")
    os.sched_setaffinity(0, mask)
    if set(mask) != os.sched_getaffinity(0):
        raise RuntimeError("wrong rank affinity")
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OMP_PLACES"] = ",".join("{" + str(cpu) + "}" for cpu in mask)
    os.environ["OMP_PROC_BIND"] = "close"
    if probe != "-":
        with Path(probe + ".rank" + str(rank)).open("x") as out:
            json.dump(mask, out)
        if threads > 1:
            os.environ["OMP_DISPLAY_AFFINITY"] = "TRUE"
            os.environ["OMP_AFFINITY_FORMAT"] = (
                "rank={} worker=%n team=%N affinity=%A".format(rank)
            )
    os.execvp(command[0], command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, IndexError) as error:
        raise SystemExit("Binding failed: " + str(error))
