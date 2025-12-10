#!/usr/bin/env python3
# run_ccx_variants.py
import argparse, json, os, sys, time, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
from datetime import datetime

# PATTERN = "var_*.inp"
# PATTERN = "clt_*.inp"
PATTERN = "*.inp"
CCX_BIN = "ccx_2.21_MT"
THREADS_PER_JOB = 8
TOTAL_THREADS = int(os.environ.get("TOTAL_THREADS", os.cpu_count() or 24))
MAX_PAR = max(1, TOTAL_THREADS // THREADS_PER_JOB)


def now_iso():
    return datetime.now().isoformat(timespec="seconds")

def load_manifest(p: Path):
    if p.exists():
        try:
            with p.open("r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_manifest_atomic(p: Path, data: dict):
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2)
    tmp.replace(p)

def discover_inputs(inp_dir: Path, pattern: str):
    return sorted(inp_dir.glob(pattern))

def should_skip(inp: Path, manifest: dict, force: bool):
    base = inp.stem
    rec = manifest.get(base)
    if force:
        return False
    # skip if manifest says success
    if rec and rec.get("status") == "success":
        return True
    # skip if .frd exists and newer than .inp
    frd = inp.with_suffix(".frd")
    if frd.exists() and frd.stat().st_mtime >= inp.stat().st_mtime:
        return True
    return False

def run_one(inp: Path, ccx: str, threads: int, logdir: Path, extra_args: str):
    base = inp.stem
    logdir.mkdir(parents=True, exist_ok=True)
    logfile = logdir / f"{base}.log"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")

    # run inside the input's directory so relative *INCLUDE works
    cwd = inp.parent
    cmd = [ccx, "-i", base]
    if extra_args:
        cmd.extend(extra_args.split())

    start = time.time()
    with logfile.open("w") as logf:
        logf.write(f"# start {now_iso()} cmd={' '.join(cmd)} cwd={cwd}\n")
        try:
            p = subprocess.Popen(
                cmd, cwd=str(cwd), env=env,
                stdout=logf, stderr=subprocess.STDOUT
            )
            rc = p.wait()
        except Exception as e:
            logf.write(f"# exception: {e}\n")
            rc = 9999
        dur = time.time() - start
        logf.write(f"# end {now_iso()} rc={rc} dur_s={dur:.1f}\n")
    return base, rc, dur, str(logfile)

def main():
    ap = argparse.ArgumentParser(description="Run CalculiX on generated .inp variants with concurrency.")
    ap.add_argument("--inp-dir", default="inp", help="directory with .inp files")
    ap.add_argument("--logdir", default="logs", help="directory for per-job logs")
    ap.add_argument("--manifest", default="run_log.json", help="status manifest (resume support)")
    ap.add_argument("--extra", default="", help="extra args to pass to ccx")
    ap.add_argument("--force", action="store_true", help="re-run even if previously successful")
    ap.add_argument("--dry-run", action="store_true", help="list jobs then exit")
    args = ap.parse_args()

    inp_dir   = Path(args.inp_dir)
    logdir    = Path(args.logdir)
    manifestp = Path(args.manifest)

    cases = discover_inputs(inp_dir, PATTERN)
    if not cases:
        print("no inputs found")
        return 0

    manifest = load_manifest(manifestp)
    todo = [c for c in cases if not should_skip(c, manifest, args.force)]

    print(f"found {len(cases)} inputs, scheduled {len(todo)}")
    if args.dry_run:
        for c in todo: print(c)
        return 0

    # pre-mark scheduled jobs
    for c in todo:
        base = c.stem
        rec = manifest.get(base, {})
        rec.update({"status": "running", "started": now_iso(), "inp": str(c)})
        manifest[base] = rec
    save_manifest_atomic(manifestp, manifest)

    fails = 0
    # use computed concurrency
    with ThreadPoolExecutor(max_workers=MAX_PAR) as ex:
        futs = {ex.submit(run_one, c, CCX_BIN, THREADS_PER_JOB, logdir, args.extra): c for c in todo}
        for fut in as_completed(futs):
            inp = futs[fut]
            base = inp.stem
            try:
                b, rc, dur, logf = fut.result()
            except Exception as e:
                rc = 9999
                logf = ""
            rec = manifest.get(base, {})
            rec.update({
                "ended": now_iso(),
                "rc": int(rc),
                "log": logf,
                "duration_s": rec.get("duration_s", 0)
            })
            if rc == 0:
                rec["status"] = "success"
            else:
                rec["status"] = "failed"
                fails += 1
            manifest[base] = rec
            save_manifest_atomic(manifestp, manifest)
            print(f"{base}: rc={rc} log={logf}")

    # mark skipped as success if they already have outputs and no record
    for c in cases:
        base = c.stem
        if base not in manifest:
            frd = c.with_suffix(".frd")
            manifest[base] = {
                "inp": str(c),
                "status": "skipped",
                "note": "no run record; likely pre-existing output",
            }
    save_manifest_atomic(manifestp, manifest)

    print(f"done. failures={fails}. manifest={manifestp}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
