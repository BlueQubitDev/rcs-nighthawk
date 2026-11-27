#!/usr/bin/env python
"""Pool the ensemble runs of Appendix F and derive its numbers (Table of severing branches).

Every run set of ``results/clean_regions.json`` (one region, one arm, many seeds of 120
instances) is pooled over its seeds: instance-weighted mean, and the standard error of the
pooled mean, ``sqrt(sum (sem_i n_i)^2) / sum n_i``.  The one-sided singleton and pair modes and
the collision ratio do not depend on the arm, so on the corner region they are pooled over all
of its run sets.  From the pooled means the script evaluates

* one-sided modes (free for the attacker): 2-sigma upper bounds at 40 cycles of the eight
  degree-2 singletons and of the adjacent pairs; the one-sided 3-qubit block, directly and from
  its fitted decay;
* two-sided modes (both severed parts sampled): the 3-qubit block, the 6-qubit block, the corner
  qubits 69 and 7, and the five 2-coupler cuts of the corner cluster ([77], [68], [76], [68, 77],
  [76, 77]); values at 32, 36 and 40 cycles and a weighted late-depth fit of ln chi;
* the boundary-local decay ``chi(d) = K c^((b/4) d)`` of the b = 2 modes (fit over the points with
  mean > 2 sem) and its extrapolation to the b = 5 blocks and the b = 8 balanced cut;
* the collision ratio ``2^m sum p^2 - 1`` per region, the collision-ratio excess of the corner
  region over its Porter-Thomas value and what a two-sided attack on a wide cut inherits from it;
* the rate-level comparison of the boundary bill with the noise saved, and the cost of exact
  samples of the 77-qubit remainder relative to the baseline of Eq. (3).

The target fidelity ``F(d) = A f^d`` is the mirror fit of the paper, recomputed from
``data/counts/mirror_survival.json`` with the estimators of ``rcs/`` (counts of the two
executions summed, inverse-variance mean over the three instances per depth, unweighted least
squares of log10 F over all mirror depths).

    python spoofing/pool_ensembles.py        # -> spoofing/results/appendix_f.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from rcs.estimators import fit_exponential_decay, inverse_variance_mean, mirror_survival  # noqa: E402

D0 = 40                                            # anchor depth


def pooled_files(files):
    """Pool per-seed summaries: key -> depth -> (mean, sem, n); plus region size and instances."""
    acc, m, n_inst = {}, None, 0
    for fn in files:
        E = json.loads(Path(fn).read_text())
        m = len(E["region"])
        n_inst += E["instances"]
        for key, row in E["summary"].items():
            for d, r in row.items():
                acc.setdefault(key, {}).setdefault(int(d), []).append((r["mean"], r["sem"], r["n"]))
    out = {}
    for key, row in acc.items():
        out[key] = {}
        for d, lst in row.items():
            n = sum(x[2] for x in lst)
            out[key][d] = (sum(x[0] * x[2] for x in lst) / n, math.sqrt(sum((x[1] * x[2]) ** 2 for x in lst)) / n, n)
    return out, m, n_inst


def fitmode(S, key, b, dmin=4):
    """Fit ln chi linear in depth over the significant points (mean > 2 sem): chi = K c^((b/4) d)."""
    pts = [(d, m) for d, (m, s, n) in sorted(S[key].items()) if d >= dmin and m > 2 * s]
    if len(pts) < 3:
        return None
    slope, c0 = np.polyfit([p[0] for p in pts], np.log([p[1] for p in pts]), 1)
    return dict(c=math.exp(slope / (b / 4)), K=math.exp(c0), per4=math.exp(4 * slope),
                depths=[p[0] for p in pts], at40=math.exp(c0 + 40 * slope))


def latefit(S, key, dmin=20):
    """Weighted fit of ln chi over the resolved deep points (mean > 3 sem, d >= dmin)."""
    pts = [(d, m, s) for d, (m, s, n) in sorted(S[key].items()) if d >= dmin and m > 3 * s]
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts], float)
    y = np.log([p[1] for p in pts])
    w = np.array([p[1] / p[2] for p in pts])
    (slope, c0), cov = np.polyfit(x, y, 1, w=w, cov="unscaled")
    v40 = math.exp(c0 + 40 * slope)
    sig = math.sqrt(cov[1, 1] + 2 * 40 * cov[0, 1] + 1600 * cov[0, 0])
    return dict(per4=math.exp(4 * slope), at40=v40, lo=v40 * math.exp(-sig), hi=v40 * math.exp(sig),
                depths=[p[0] for p in pts])


def latefit_any(v):
    """Deepest window (from 20, else 16, else 12 cycles) with three resolved points."""
    for dmin in (20, 16, 12):
        r = latefit({"x": v}, "x", dmin)
        if r:
            return r
    return None


def mirror_fit():
    """Prefactor and fidelity per cycle of the mirror fit (Fig. 2)."""
    mirror = json.loads((ROOT / "data" / "counts" / "mirror_survival.json").read_text())["depths"]
    points = {int(d): inverse_variance_mean(*mirror_survival(v["hits"], v["shots"]))[0] for d, v in mirror.items()}
    depths = sorted(points)
    return fit_exponential_decay(depths, [points[d] for d in depths])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, default=HERE / "results" / "clean_regions.json")
    ap.add_argument("--ensembles", type=Path, default=HERE / "results" / "ensembles")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "appendix_f.json")
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text())
    N = json.loads((ROOT / "data" / "layout.json").read_text())["num_qubits"]
    A, f = mirror_fit()
    F = lambda d: A * f ** d
    TGT = F(D0)

    files = lambda run: [args.ensembles / f"ens_{run['name']}_seed{s}.json" for s in run["seeds"]]
    runs = {r["name"]: r for r in spec["runs"]}
    main_run = {reg: next(r for r in spec["runs"] if r["region"] == reg and r["name"] == reg) for reg in spec["regions"]}
    MAIN = {reg: pooled_files(files(r)) for reg, r in main_run.items()}
    ARMS = {name[len("Q1_corner107_arm"):]: pooled_files(files(r)) for name, r in runs.items()
            if name.startswith("Q1_corner107_arm")}
    ONE = {reg: pooled_files([fn for r in spec["runs"] if r["region"] == reg for fn in files(r)]) for reg in spec["regions"]}
    NI = {reg: ONE[reg][2] for reg in spec["regions"]}
    corner = "Q1_corner107"

    ub = lambda S, key, d=D0: max(S[key][d][0], 0.0) + 2 * S[key][d][1]          # 2-sigma upper bound
    # ---- one-sided modes
    single = [(q, k) for q in spec["regions"] for k in ONE[q][0] if k.startswith("single_v") and k.endswith("_b2")]
    pairsm = [(q, k) for q in spec["regions"] for k in ONE[q][0] if k.startswith("pair_v")]
    deg2 = sorted({int(k.split("_")[1][1:]) for q, k in single})
    sb = max(ub(ONE[q][0], k) for q, k in single)
    pb = max(ub(ONE[q][0], k) for q, k in pairsm)
    pbs = sorted({int(k.split("_b")[1]) for q, k in pairsm})
    blk1 = MAIN[corner][0]["arm1_b2"][D0]
    six1 = MAIN["Q3_topleft"][0]["arm1_b5"][D0]
    one_sided_zero = all(abs(ONE[q][0][k][D0][0]) < 3.5 * ONE[q][0][k][D0][1] for q, k in single + pairsm)
    # ---- two-sided modes
    T2 = {"3-qubit block": MAIN[corner][0]["arm2_b2"], "6-qubit block": MAIN["Q3_topleft"][0]["arm2_b5"],
          "corner qubit 69": MAIN["Q4_bottomleft"][0]["arm2_b2"], "corner qubit 7": MAIN["Q5_topright"][0]["arm2_b2"]}
    N2 = {"3-qubit block": MAIN[corner][2], "6-qubit block": MAIN["Q3_topleft"][2],
          "corner qubit 69": MAIN["Q4_bottomleft"][2], "corner qubit 7": MAIN["Q5_topright"][2]}
    for a, (S, m, n) in ARMS.items():
        label = "[" + ", ".join(str(q) for q in runs[f"Q1_corner107_arm{a}"]["arm"]) + "]"
        T2[f"cluster cut {label}"] = S["arm2_b2"]
        N2[f"cluster cut {label}"] = n
    LATE = {k: latefit_any(v) for k, v in T2.items()}
    FITS = {k: fitmode({"x": v}, "x", 5 if k == "6-qubit block" else 2) for k, v in T2.items()}
    FIT1 = fitmode(MAIN[corner][0], "arm1_b2", 2)                                 # one-sided 3-qubit block
    q77, q68, q76 = T2["cluster cut [77]"], T2["cluster cut [68]"], T2["cluster cut [76]"]
    chi77 = q77[D0]
    BLK40 = LATE["3-qubit block"]["at40"]
    strongest = all(T2[k][D0][0] <= chi77[0] + 2 * math.hypot(T2[k][D0][1], chi77[1]) for k in T2)
    # ---- boundary-local band of the b = 2 modes and the wide-cut extrapolation
    band = {k: FITS[k] for k in T2 if k != "6-qubit block" and FITS[k]}
    band["3-qubit block, one-sided"] = FIT1
    band = {k: v for k, v in band.items() if v}
    cs, Ks = [v["c"] for v in band.values()], [v["K"] for v in band.values()]
    ext = lambda b: (min(Ks) * min(cs) ** (b / 4 * D0), max(Ks) * max(cs) ** (b / 4 * D0))
    e5, e8 = ext(5), ext(8)
    # ---- collision ratio, regional excess and what a wide cut inherits from it
    PTV = lambda m: (2 ** m - 1) / (2 ** m + 1)
    pt = {d: {q: ONE[q][0]["pt_ratio"][d][0] for q in spec["regions"]} for d in (24, 32, 36, 40)}
    EXQ1 = {d: (v[0] - PTV(ONE[corner][1]), v[1], v[2]) for d, v in ONE[corner][0]["pt_ratio"].items()}
    LEX = latefit({"x": EXQ1}, "x", 20)
    INH = 0.5 * LEX["at40"]
    EXQ3 = {d: v[0] - PTV(MAIN["Q3_topleft"][1]) for d, v in MAIN["Q3_topleft"][0]["pt_ratio"].items()}
    RATIO = ([T2["6-qubit block"][d][0] / EXQ3[d] for d in (12, 16, 20, 24, 28)]
             + [T2["3-qubit block"][d][0] / EXQ1[d][0] for d in (12, 16, 20, 24, 28)])
    # ---- rate level and cost of the strongest branch
    eps = -math.log(f) / N
    bill = lambda b, c: b / 4 * -math.log(c)
    r_single = (bill(2, max(cs)) / (eps * (N - 1)), bill(2, min(cs)) / (eps * (N - 1)))
    r_bal = (bill(8, max(cs)) / (eps * (N - 34)), bill(8, min(cs)) / (eps * (N - 34)))
    cost = 2 ** -1 / TGT
    r36 = (q77[36][0] / F(36), q77[36][1] / F(36))
    r40 = (chi77[0] / TGT, chi77[1] / TGT)

    table = [
        {"cut": "balanced 34+44", "b": 8, "chi40": list(e8), "margin": TGT / INH, "note": "extrapolated boundary term; margin set by the inherited slow modes"},
        {"cut": "6- to 14-qubit blocks", "b": 5, "chi40": list(e5), "margin": TGT / INH, "note": "extrapolated boundary term; margin set by the inherited slow modes"},
        {"cut": "block qubit (77, two-sided)", "b": 2, "chi40": list(chi77[:2]), "margin": TGT / chi77[0]},
        {"cut": "3-qubit block (two-sided)", "b": 2, "chi40": BLK40, "margin": TGT / BLK40, "note": "40-cycle value of the resolved decay"},
        {"cut": "adjacent pairs (one-sided)", "b": pbs, "chi40_upper": pb, "margin": TGT / pb},
        {"cut": "singletons (one-sided)", "b": 2, "chi40_upper": sb, "margin": TGT / sb},
    ]
    as_list = lambda S: {str(d): list(v) for d, v in sorted(S.items())}
    out = {
        "description": "Appendix F numbers derived by spoofing/pool_ensembles.py from results/ensembles.",
        "fit": {"prefactor": A, "fidelity_per_cycle": f, "log10": [math.log10(A), math.log10(f)],
                "F36": F(36), "F40": TGT, "fidelity_decay_per_4_cycles": f ** 4, "error_per_qubit_per_cycle": eps},
        "instances_per_region": NI, "instances_per_two_sided_mode": N2, "degree2_qubits": deg2,
        "one_sided": {"singleton_upper_40": sb, "pair_upper_40": pb, "pair_b": pbs,
                      "block3_40": list(blk1), "block3_fit": FIT1, "block6_40": list(six1),
                      "all_consistent_with_zero_at_40": one_sided_zero,
                      "modes_40": {f"{q}:{k}": list(ONE[q][0][k][D0]) for q, k in single + pairsm}},
        "two_sided": {k: {"by_depth": as_list(v), "late_fit": LATE[k], "boundary_fit": FITS[k]} for k, v in T2.items()},
        "strongest_branch": {"mode": "cluster cut [77]", "chi36": list(q77[36]), "chi40": list(chi77),
                             "over_F36": list(r36), "over_F40": list(r40), "is_strongest_at_40": strongest,
                             "late_fit": LATE["cluster cut [77]"],
                             "exact_remainder_cost_over_baseline": cost},
        "chi68_40": list(q68[D0]), "chi76_40": list(q76[D0]), "block3_two_sided_40_from_decay": BLK40,
        "boundary_band": band, "c_range": [min(cs), max(cs)], "K_range": [min(Ks), max(Ks)],
        "extrapolated_chi40": {"b5": list(e5), "b8": list(e8)},
        "collision_ratio": {str(d): v for d, v in pt.items()},
        "corner_region_excess": {"by_depth": as_list(EXQ1), "late_fit": LEX, "inherited_at40": INH,
                                 "two_sided_over_excess_range": [min(RATIO), max(RATIO)]},
        "rate_level": {"singleton": list(r_single), "balanced": list(r_bal)},
        "table": table,
    }
    args.out.write_text(json.dumps(out, indent=1))

    sci = lambda x: f"{x:.1e}"
    print(f"target: F(d) = {A:.3f} x {f:.4f}^d, F(36) = {F(36):.2e}, F(40) = {TGT:.2e}; "
          f"instances per region {NI}")
    print(f"{'cut':30s} {'b':>5s}  {'chi_spoof(40)':>22s}  margin")
    for r in table:
        if "chi40_upper" in r:
            v = f"< {sci(r['chi40_upper'])}"
        elif isinstance(r["chi40"], list) and r["b"] >= 5:
            v = f"{sci(r['chi40'][0])} - {sci(r['chi40'][1])}"
        elif isinstance(r["chi40"], list):
            v = f"{sci(r['chi40'][0])} +- {sci(r['chi40'][1])}"
        else:
            v = f"~ {sci(r['chi40'])}"
        b = r["b"] if isinstance(r["b"], int) else f"{min(r['b'])}-{max(r['b'])}"
        print(f"{r['cut']:30s} {b!s:>5s}  {v:>22s}  {r['margin']:.1f}")
    print(f"corner qubit 77, two-sided: {q77[36][0]:.1e} +- {q77[36][1]:.0e} at 36 = {r36[0]:.1f}({r36[1]:.1f}) x F(36); "
          f"{chi77[0]:.1e} +- {chi77[1]:.0e} at 40 = {r40[0]:.1f}({r40[1]:.1f}) x F(40); late decay "
          f"{LATE['cluster cut [77]']['per4']:.2f} per 4 cycles vs {f ** 4:.2f} for F")
    print(f"[68], [76] at 40: {q68[D0][0]:.1e} +- {q68[D0][1]:.0e}, {q76[D0][0]:.1e} +- {q76[D0][1]:.0e}; "
          f"3-qubit block two-sided at 40 (from decay) {BLK40:.1e}; one-sided block fit at 40 {FIT1['at40']:.1e} "
          f"(depths {FIT1['depths']})")
    print(f"boundary-local fits c = {min(cs):.2f}-{max(cs):.2f}, K = {min(Ks):.1f}-{max(Ks):.0f}; "
          f"rate level: singleton {r_single[0]:.1f}-{r_single[1]:.1f}x, balanced {r_bal[0]:.0f}-{r_bal[1]:.0f}x")
    print("collision ratio: " + "; ".join(f"d={d}: " + ", ".join(f"{v:.3f}" for v in pt[d].values()) for d in pt))
    print(f"corner-region excess at 40 (late fit) {LEX['at40']:.1e}, inherited by a wide cut <= {INH:.1e}; "
          f"two-sided / excess {min(RATIO):.2f}-{max(RATIO):.2f}; exact 77-qubit remainder = {cost:.1e} x baseline")
    print(f"one-sided modes consistent with zero at 40: {one_sided_zero}; [77] strongest at 40: {strongest}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
