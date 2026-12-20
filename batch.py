"""Detached Linux batch. Lock the controller and archive incomplete runs on explicit relaunch."""
from pathlib import Path
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

from plan import manifest, write_json


def log(message):
    print(dt.datetime.now().astimezone().isoformat(timespec="seconds"), message, flush=True)


def status(root):
    jobs = json.loads((root/"manifest.json").read_text())
    state = json.loads((root/"state.json").read_text()) if (root/"state.json").exists() else {}
    active = state.get("running", {})
    done = failed = running = steps = 0
    for j in jobs:
        folder = root/"runs"/j["id"]
        last = folder/"latest.json"
        n = json.loads(last.read_text())["steps"] if last.exists() else 0
        if (folder/"done.json").exists():
            done += 1
            steps += j["steps"]
        elif j["id"] in active and Path(f"/proc/{active[j['id']]}").exists():
            running += 1
            steps += n
            print(f"{j['id']:34} {n:8,d} / {j['steps']:,}")
        elif (folder/"failed.json").exists():
            failed += 1
            print("FAILED:", j["id"])
    total = sum(j["steps"] for j in jobs)
    print(f"{done} completed | {running} running | {len(jobs)-done-running-failed} pending/paused | {failed} failed")
    print(f"Reported steps: {steps:,} / {total:,} ({steps/total:.1%}). Controller: {state.get('phase')}")


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/"controller.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Controller or workers already running")
    jobs = manifest(args.steps)
    path = root/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != jobs:
        raise SystemExit("Manifest mismatch. Choose a different --root.")
    write_json(path, jobs)
    signature = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in map(Path, ("train.py", "policies.py", "plan.py"))}
    signature["device"] = args.device
    identity = root/"identity.json"
    if identity.exists() and json.loads(identity.read_text()) != signature:
        raise SystemExit("Cannot mix runs with different code/device")
    write_json(identity, signature)
    todo = [j for j in jobs if not (root/"runs"/j["id"]/"done.json").exists()]
    failures, active = [], {}
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    py = sys.executable
    def state(phase):
        write_json(root/"state.json", dict(phase=phase, controller_pid=os.getpid(),
                   running={i: p.pid for i, p in active.items()},
                   pending=[j["id"] for j in todo], failed=failures, updated=time.time()))
    state("training")
    log(f"{len(todo)} jobs remaining; concurrency {args.workers}; {args.device}")
    while todo or active:
        while todo and len(active) < args.workers:
            j = todo.pop(0)
            rid = j["id"]
            folder = root/"runs"/rid
            if folder.exists():
                archive = root/"previous"
                archive.mkdir(exist_ok=True)
                folder.rename(archive/f"{rid}_{time.time_ns()}")
            folder.mkdir(parents=True)
            with (folder/"console.log").open("x") as out:
                p = subprocess.Popen([py, "-u", "train.py", "--root", str(root),
                                      "--id", rid, "--device", args.device],
                                     stdout=out, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            active[rid] = p
            log(f"started {rid} pid={p.pid}")
            state("training")
        time.sleep(3)
        for rid, p in list(active.items()):
            code = p.poll()
            if code is None:
                continue
            folder = root/"runs"/rid
            if code or not (folder/"done.json").is_file():
                failures.append(rid)
                write_json(folder/"failed.json", dict(exit_code=code, ended=time.time()))
                log(f"failed {rid} exit={code}")
            else:
                log(f"completed {rid}")
            del active[rid]
        state("training")
    state("summarizing")
    result = subprocess.run([py, "analyze.py", "--root", str(root)])
    if result.returncode:
        state("analysis_failed")
        return 1
    with (root/"analysis"/"missing.csv").open() as f:
        missing = list(csv.DictReader(f))
    state("incomplete" if missing or failures else "complete")
    log(f"finished; {len(missing)} missing or invalid")
    return int(bool(missing or failures))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.status:
        status(args.root)
    else:
        if args.steps <= 0 or args.steps % 2000 or not 1 <= args.workers <= 52:
            ap.error("invalid steps or worker count")
        raise SystemExit(run(args))
