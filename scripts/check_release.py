"""Consistency check of the repository: circuits, data, estimator and reference results.

1. every circuit file equals a freshly generated circuit, gate for gate;
2. the shot totals of ``data/counts`` and ``data/samples`` equal ``data/qpu_usage.json``,
   per execution;
3. one patched circuit is re-simulated and its XEB record (summed counts and each
   execution) is compared with ``data/results/patch_xeb.json``;
4. the pooled fidelities and the fits recomputed from the records equal
   ``data/results/fidelity_vs_depth.json``;
5. Table I recomputed from ``contraction_cost/results/depth_sweep.json`` and the fit equals
   ``data/results/sampling_cost_table.json``.

    python scripts/check_release.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))

from qiskit import qpy  # noqa: E402

from build_circuits import all_circuits  # noqa: E402
from fidelity_vs_depth import mirror_fit, pooled_points  # noqa: E402
from run_accounting import shot_totals  # noqa: E402
from sampling_cost_table import best_searches  # noqa: E402
from rcs.circuits import gate_signature, split_patched_circuit  # noqa: E402
from rcs.estimators import frontier_seconds, patched_xeb, sampling_work  # noqa: E402
from rcs.io import load_shots, merge_shots  # noqa: E402
from rcs.layout import load_layout  # noqa: E402
from rcs.simulate import ideal_probabilities  # noqa: E402

CHECK_CIRCUIT = (3, 40, 0, 0)          # K, depth, partition, instance


def close(a, b, tol):
    return abs(a / b - 1) < tol


def main() -> None:
    layout = load_layout(ROOT / "data" / "layout.json")
    failures = 0

    bad = 0
    for rel, _, qc in all_circuits(layout):
        with open(ROOT / "data" / "circuits" / (rel + ".qpy"), "rb") as fh:
            bad += gate_signature(qpy.load(fh)[0]) != gate_signature(qc)
    print(f"[{'ok' if not bad else 'FAIL'}] circuits regenerated from layout.json: {bad} differences")
    failures += bad

    usage = json.loads((ROOT / "data" / "qpu_usage.json").read_text())["total_shots"]
    totals, _, _ = shot_totals()
    ok = all(totals[e] == usage[f"execution{e}"] for e in totals)
    print(f"[{'ok' if ok else 'FAIL'}] shots per execution: " +
          "; ".join(f"{e}: mirror {t['mirror']:,}, patched {t['patched']:,}, samples {t['full_d40_sampling']:,}" for e, t in totals.items()))
    failures += not ok

    k, d, j, i = CHECK_CIRCUIT
    records = json.loads((ROOT / "data" / "results" / "patch_xeb.json").read_text())
    ref = next(r for r in records if (r["K"], r["depth"], r["partition"], r["instance"]) == CHECK_CIRCUIT)
    with open(ROOT / "data" / "circuits" / "patched" / f"K{k}" / f"d{d}" / f"partition{j}_instance{i}.qpy", "rb") as fh:
        subs, index_map = split_patched_circuit(qpy.load(fh)[0], layout.partitions[k][j][1])
    probs = {p: ideal_probabilities(subs[p]) for p in subs}
    arrays = load_shots(ROOT / "data" / "counts" / f"patched_K{k}_d{d}.npz")
    per_exec = {e: arrays[f"partition{j}_instance{i}_execution{e}"] for e in ref["executions"]}
    new = patched_xeb(merge_shots(*per_exec.values()), probs, index_map)
    ok = close(new["fidelity"], ref["fidelity"], 1e-9) and close(new["se"], ref["se"], 1e-9) and all(
        close(patched_xeb(s, probs, index_map)["fidelity"], ref["executions"][e]["fidelity"], 1e-9) for e, s in per_exec.items())
    print(f"[{'ok' if ok else 'FAIL'}] re-simulated K={k}, {d} cycles, partition {j}, instance {i}: "
          f"F = {new['fidelity']:.4e} ± {new['se']:.1e} (summed counts) and each execution")
    failures += not ok

    stored = json.loads((ROOT / "data" / "results" / "fidelity_vs_depth.json").read_text())
    ok = True
    for e, target in [(None, stored)] + list(stored["executions"].items()):
        points, _ = pooled_points(e)
        prefactor, per_cycle = mirror_fit(points)
        ok &= close(per_cycle, target["fit"]["fidelity_per_cycle"], 1e-12) and all(
            close(points[name][int(dd)][0], v["fidelity"], 1e-12) for name in points for dd, v in target["points"][name].items())
    a, f = stored["fit"]["prefactor"], stored["fit"]["fidelity_per_cycle"]
    print(f"[{'ok' if ok else 'FAIL'}] pooled fidelities and fits: {a:.3f} x {f:.4f}^d, F(40) = {a * f ** 40:.2e} "
          f"(summed counts), and each execution")
    failures += not ok

    sweep = json.loads((ROOT / "contraction_cost" / "results" / "depth_sweep.json").read_text())["searches"]
    table = json.loads((ROOT / "data" / "results" / "sampling_cost_table.json").read_text())
    best, _ = best_searches(sweep)
    fid = lambda dd: a * f ** dd
    ok = [r["cycles"] for r in table] == sorted(best) and all(
        (r["log10_camp"] is None and best[r["cycles"]]["log10_camp"] <= 0) or (
            abs(r["log10_camp"] - best[r["cycles"]]["log10_camp"]) < 1e-12 and
            close(r["frontier_seconds"], frontier_seconds(sampling_work(fid(r["cycles"]), r["log10_camp"])), 1e-12))
        for r in table)
    print(f"[{'ok' if ok else 'FAIL'}] Table I: {len(table)} depths, lowest-cost search per depth, cost model of Eq. (3)")
    failures += not ok

    print("release is consistent" if not failures else f"{failures} check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
