"""Step 3: classical sampling cost versus depth (Table I and the headline estimate).

Combines the best-found single-amplitude contraction costs of
``contraction_cost/results/depth_sweep.json`` (at every depth the lowest cost of all
searches, the entry marked ``table_I``) with the fitted fidelity of
``data/results/fidelity_vs_depth.json`` in the cost model of Eq. (3),

    W = 8 * kappa * N_s * F * C_amp   machine FLOPs,      t = W / (eta * P),

with kappa = 10, N_s = 10^6 samples, Frontier peak P = 2.056e18 FLOPS and efficiency
eta = 0.20.  Both columns assume unlimited working memory.

    python analysis/sampling_cost_table.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcs.estimators import SECONDS_PER_YEAR, frontier_seconds, sampling_work  # noqa: E402


def human(seconds: float) -> str:
    """Format a duration with a readable unit."""
    for unit, size in (("yr", SECONDS_PER_YEAR), ("d", 86400.0), ("h", 3600.0), ("s", 1.0), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds:.3g} s"


def best_searches(sweep):
    """The lowest-cost search per depth; checks that it is the one marked ``table_I``."""
    by_depth = defaultdict(list)
    for s in sweep:
        if s.get("log10_camp") is not None:
            by_depth[s["depth"]].append(s)
    best = {d: min(ss, key=lambda s: s["log10_camp"]) for d, ss in by_depth.items()}
    marked = {s["depth"]: s for s in sweep if s.get("table_I")}
    if set(marked) != set(best) or any(abs(marked[d]["log10_camp"] - best[d]["log10_camp"]) > 1e-9 for d in best):
        raise SystemExit("depth_sweep.json: the entries marked table_I are not the lowest-cost searches")
    return best, by_depth


def main() -> None:
    sweep = json.loads((ROOT / "contraction_cost" / "results" / "depth_sweep.json").read_text())["searches"]
    fit = json.loads((ROOT / "data" / "results" / "fidelity_vs_depth.json").read_text())["fit"]
    sampled = json.loads((ROOT / "data" / "layout.json").read_text())["depths"]["full_sampled"][0]
    fidelity = lambda d: fit["prefactor"] * fit["fidelity_per_cycle"] ** d
    best, by_depth = best_searches(sweep)
    rows = []
    print(f"{'cycles':>6s} {'2q gates':>9s} {'width':>6s} {'log10 C_amp':>12s} {'fitted F':>10s} {'W (FLOPs)':>11s} "
          f"{'t_samp':>10s} {'searches':>9s} {'spread':>7s}")
    for d in sorted(best):
        s = best[d]
        costs = [x["log10_camp"] for x in by_depth[d]]
        trivial = s["log10_camp"] <= 0            # width-1 network: no contraction cost to speak of
        work = None if trivial else sampling_work(fidelity(d), s["log10_camp"])
        t = None if trivial else frontier_seconds(work)
        rows.append({"cycles": d, "two_qubit_gates": s["cz"], "width": s["width"],
                     "log10_camp": None if trivial else s["log10_camp"], "campaign": s.get("campaign"),
                     "searches": len(costs), "spread_decades": max(costs) - min(costs),
                     "fitted_fidelity": fidelity(d), "work_flops": work, "frontier_seconds": t})
        cost = "--" if trivial else f"{s['log10_camp']:.2f}"
        print(f"{d:6d} {s['cz']:9d} {s['width']:6.0f} {cost:>12s} {fidelity(d):10.2e} "
              f"{'--' if trivial else f'{work:.2e}':>11s} {'--' if trivial else human(t):>10s} {len(costs):9d} "
              f"{max(costs) - min(costs):7.2f}")
    anchor = next(r for r in rows if r["cycles"] == sampled)
    peak = max((r for r in rows if r["frontier_seconds"] is not None), key=lambda r: r["frontier_seconds"])
    print(f"{sampled}-cycle sampled circuit: one amplitude = "
          f"{frontier_seconds(8 * 10 ** anchor['log10_camp']) / SECONDS_PER_YEAR:.2g} years of the full machine; "
          f"10^6 samples = {anchor['work_flops']:.2e} FLOPs = {anchor['frontier_seconds'] / SECONDS_PER_YEAR:.2g} Frontier years")
    print(f"largest sampling cost of the sweep: {peak['cycles']} cycles, {peak['frontier_seconds'] / SECONDS_PER_YEAR:.2g} Frontier years")
    (ROOT / "data" / "results" / "sampling_cost_table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
