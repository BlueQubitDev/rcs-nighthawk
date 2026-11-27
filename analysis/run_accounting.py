"""Step 4: shot and QPU-time accounting of the released data (Appendix D).

Counts the shots in ``data/counts`` and ``data/samples`` per execution and reports the QPU
execution time from ``data/qpu_usage.json``.

    python analysis/run_accounting.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcs.io import load_shots  # noqa: E402


def shot_totals():
    """Shots per execution: mirror, patched (with per-circuit range per depth) and samples."""
    mirror = json.loads((ROOT / "data" / "counts" / "mirror_survival.json").read_text())["executions"]
    out = {e: {"mirror": sum(int(np.sum(v["shots"])) for v in m.values())} for e, m in mirror.items()}
    per_instance = {int(d): int(np.sum(v["shots"][0])) for d, v in mirror["1"].items()}
    patched, per_circuit = defaultdict(int), {}
    for path in sorted((ROOT / "data" / "counts").glob("patched_K*_d*.npz")):
        for key, a in load_shots(path).items():
            e = re.search(r"_execution(\d+)$", key).group(1)
            patched[e] += len(a)
            per_circuit[int(path.stem.split("_d")[1])] = len(a)
    samples = load_shots(ROOT / "data" / "samples" / "full_d40.npz")
    for e in out:
        out[e]["patched"] = patched[e]
        out[e]["full_d40_sampling"] = len(samples[f"execution{e}"])
    return out, per_instance, per_circuit


def main() -> None:
    totals, per_instance, per_circuit = shot_totals()
    usage = json.loads((ROOT / "data" / "qpu_usage.json").read_text())
    dmin, dmax = min(per_instance), max(per_instance)
    pmin, pmax = min(per_circuit), max(per_circuit)
    for e, t in totals.items():
        secs = usage["seconds"][f"execution{e}"]
        exec_s = sum(sum(v.values()) if isinstance(v, dict) else v for v in secs.values())
        print(f"execution {e}: mirror {t['mirror']:,}, patched {t['patched']:,}, samples {t['full_d40_sampling']:,} shots; "
              f"QPU {exec_s} s, of which the 10^6-sample run took {secs['full_d40_sampling']} s")
    print(f"per mirror instance and execution: {per_instance[dmin]:,} ({dmin} cycles) to {per_instance[dmax]:,} ({dmax} cycles) shots")
    print(f"per patched circuit and execution: {per_circuit[pmin]:,} ({pmin} cycles) to {per_circuit[pmax]:,} ({pmax} cycles) shots")
    total = sum(sum(t.values()) for t in totals.values())
    print(f"total: {total:,} shots; QPU time {usage['total_seconds']} s = {usage['total_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
