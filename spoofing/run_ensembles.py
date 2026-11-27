#!/usr/bin/env python
"""Run every ensemble of Appendix F listed in ``results/clean_regions.json``.

One ``spoof_ensemble.py`` process per (run set, seed), ``--workers`` of them at a time, one
thread each.  Outputs go to ``--out-dir`` as ``ens_<run>_seed<seed>.json``; existing outputs are
skipped, so an interrupted campaign resumes.  The default output directory is separate from the
released ``results/ensembles`` so that a rerun can be compared with it:

    python spoofing/run_ensembles.py --workers 20
    python spoofing/pool_ensembles.py --ensembles spoofing/rerun/ensembles --out spoofing/rerun/appendix_f.json

Runtime: about 35 core-hours in total (6-9 minutes per 120-instance run on a 19-qubit region,
about 23 minutes on the 20-qubit one), i.e. about two hours on 20 cores.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, default=HERE / "results" / "clean_regions.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "rerun" / "ensembles")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--runs", default=None, help="comma-separated run-set names (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text())
    wanted = set(args.runs.split(",")) if args.runs else None
    jobs = []
    for run in spec["runs"]:
        if wanted and run["name"] not in wanted:
            continue
        region = json.dumps(spec["regions"][run["region"]]["qubits"])
        for seed in run["seeds"]:
            out = args.out_dir / f"ens_{run['name']}_seed{seed}.json"
            cmd = [sys.executable, str(HERE / "spoof_ensemble.py"), "--circuit", str(ROOT / spec["circuit"]),
                   "--region", region, "--arm", json.dumps(run["arm"]), "--instances", str(run["instances_per_seed"]),
                   "--depths", ",".join(str(d) for d in spec["depths"]), "--seed", str(seed), "--out", str(out)]
            jobs.append((out, cmd))
    todo = [(o, c) for o, c in jobs if not o.exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run with {args.workers} workers")
    if args.dry_run:
        for _, cmd in todo:
            print(" ".join(cmd))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def one(job):
        out, cmd = job
        with open(out.with_suffix(".log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        print(f"{'done' if rc == 0 else f'FAILED ({rc})'}: {out.name}", flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = sum(1 for rc in pool.map(one, todo) if rc)
    print("all runs finished" if not failed else f"{failed} run(s) failed, see the .log files")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
