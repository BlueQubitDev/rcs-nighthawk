"""Step 2: fidelity versus depth, exponential fit, anticoncentration check and Fig. 2.

Inputs
    data/counts/mirror_survival.json      mirror benchmark, 4-40 cycles
    data/results/patch_xeb.json           output of ``compute_patch_xeb.py``, 12-40 cycles

The counts of the two executions of every circuit are summed (the values of the paper);
each execution is also evaluated on its own.  For every depth the circuit instances of an
estimator are combined with an inverse-variance weighted mean (3 instances for the mirror
benchmark, 15 circuits for the 3- and 4-patch XEB).  The mirror points are fitted with a
single exponential ``F(d) = A * f**d`` by unweighted least squares on ``log10 F``.  Error
bars are shot noise only.  The script also tabulates the collision ratio
``2**m * sum p**2 - 1`` of the patches, which shows where the patch outputs anticoncentrate.

Outputs
    data/results/fidelity_vs_depth.json   points, fit, fitted fidelities, collision ratios,
                                          and the same points and fit for each execution
    figures/fig2_fidelity_vs_depth.pdf/.png

    python analysis/fidelity_vs_depth.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcs.estimators import fit_exponential_decay, inverse_variance_mean, mirror_survival  # noqa: E402

ERROR_BAR_SIGMAS = 5


def pooled_points(execution: str | None = None):
    """Inverse-variance combined fidelity per estimator and depth.

    ``execution=None`` uses the counts summed over the executions, ``"1"`` or ``"2"`` one
    execution.  Returns ``(points, records)``.
    """
    points = {"mirror": {}, "3-patch": {}, "4-patch": {}}
    mirror = json.loads((ROOT / "data" / "counts" / "mirror_survival.json").read_text())
    for depth, entry in (mirror["depths"] if execution is None else mirror["executions"][execution]).items():
        p, se = mirror_survival(entry["hits"], entry["shots"])
        points["mirror"][int(depth)] = inverse_variance_mean(p, se)
    records = json.loads((ROOT / "data" / "results" / "patch_xeb.json").read_text())
    groups = defaultdict(list)
    for r in records:
        groups[(r["K"], r["depth"])].append(r if execution is None else r["executions"][execution])
    for (k, depth), rs in sorted(groups.items()):
        points[f"{k}-patch"][depth] = inverse_variance_mean([r["fidelity"] for r in rs], [r["se"] for r in rs])
    return points, records


def mirror_fit(points):
    """``(A, f)`` of the exponential fit to the mirror points."""
    depths = sorted(points["mirror"])
    return fit_exponential_decay(depths, [points["mirror"][d][0] for d in depths])


def collision_ratios(records):
    """Mean collision ratio ``2**m * sum p**2 - 1`` (the ideal XEB) of the patches per K and depth."""
    acc = defaultdict(list)
    for r in records:
        acc[(r["K"], r["depth"])].extend(r["patch_ideal_xeb"].values())
    return {f"K{k}": {str(d): float(np.mean(v)) for (kk, d), v in sorted(acc.items()) if kk == k} for k in (3, 4)}


def sampled_circuit():
    """Depth and CZ count of the sampled full circuit."""
    layout = json.loads((ROOT / "data" / "layout.json").read_text())
    depth = layout["depths"]["full_sampled"][0]
    manifest = json.loads((ROOT / "data" / "circuits" / "manifest.json").read_text())["circuits"]
    cz = next(c["cz"] for c in manifest if c["file"] == f"full/d{depth:02d}_logical.qpy")
    return depth, cz, layout["num_qubits"]


def plot(points, prefactor, per_cycle, path_stem):
    """Draw Fig. 2: the three estimators with shot-noise error bars, the mirror fit and the sampled point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depth, cz, n = sampled_circuit()
    fit = lambda d: prefactor * per_cycle ** d
    dd = np.linspace(4, 40, 300)
    fig, ax = plt.subplots(figsize=(11.3, 7.4))
    h_fit, = ax.plot(dd, fit(dd), "-", color="black", lw=2, label=f"mirror fit ({per_cycle:.3f} per cycle)")
    handles = [h_fit]
    for name, fmt, colour, shift, label, kw in (("mirror", "o", "tab:blue", 0.0, "mirror benchmark", dict(ms=7)),
                                                 ("3-patch", "D", "tab:green", 0.25, "3 patch RCS", dict(ms=6)),
                                                 ("4-patch", "x", "tab:red", 0.5, "4 patch RCS", dict(ms=7, mew=2))):
        ds = sorted(points[name])
        handles.append(ax.errorbar(np.array(ds) + shift, [points[name][d][0] for d in ds],
                                   yerr=ERROR_BAR_SIGMAS * np.array([points[name][d][1] for d in ds]),
                                   fmt=fmt, color=colour, capsize=3, lw=1.5, label=label, **kw))
    h_star, = ax.plot([depth], [fit(depth)], marker="*", ms=22, color="gold", markeredgecolor="black", ls="none",
                      zorder=6, label=f"full circuit, 10^6 samples in each of two executions (d={depth}, {cz} CZ): "
                                      f"F≈{fit(depth):.1e}")
    handles.append(h_star)
    ax.set_yscale("log"); ax.set_ylim(1e-5, 1.05); ax.set_xlim(2.5, 42)
    ax.set_xlabel("Cycles", fontsize=14); ax.set_ylabel(f"Fidelity ± {ERROR_BAR_SIGMAS}σ", fontsize=14)
    ax.grid(True, which="both", color="0.85", lw=0.8); ax.tick_params(labelsize=13)
    legend = ax.legend(handles, [h.get_label() for h in handles], fontsize=11, loc="lower left")
    legend.legend_handles[-1].set_markersize(12)
    fig.suptitle(f"RCS on ibm_phoenix (Nighthawk r2), {n} qubits, counts of two executions summed", fontsize=15)
    fig.tight_layout()
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".pdf")); fig.savefig(path_stem.with_suffix(".png"), dpi=110)


def summary(points, num_qubits, depths):
    """Fit and fitted fidelities of one set of points."""
    prefactor, per_cycle = mirror_fit(points)
    fit = lambda d: prefactor * per_cycle ** d
    return {"points": {k: {str(d): {"fidelity": v[0], "se": v[1]} for d, v in sorted(p.items())} for k, p in points.items()},
            "fit": {"prefactor": prefactor, "fidelity_per_cycle": per_cycle,
                    "error_per_qubit_per_cycle": -math.log(per_cycle) / num_qubits,
                    "fitted_fidelity": {str(d): fit(d) for d in depths}}}


def main() -> None:
    depth, _, num_qubits = sampled_circuit()
    points, records = pooled_points()
    patched_depths = sorted(points["3-patch"])
    out = summary(points, num_qubits, patched_depths)
    out["collision_ratio"] = collision_ratios(records)
    out["executions"] = {e: summary(pooled_points(e)[0], num_qubits, patched_depths) for e in sorted(records[0]["executions"])}
    (ROOT / "data" / "results" / "fidelity_vs_depth.json").write_text(json.dumps(out, indent=1))
    prefactor, per_cycle = out["fit"]["prefactor"], out["fit"]["fidelity_per_cycle"]
    plot(points, prefactor, per_cycle, ROOT / "figures" / "fig2_fidelity_vs_depth")

    fit = lambda d: prefactor * per_cycle ** d
    print(f"mirror fit (summed counts): F(d) = {prefactor:.3f} x {per_cycle:.4f}^d; "
          f"error per qubit per cycle {out['fit']['error_per_qubit_per_cycle']:.2e}")
    print("fitted F at 32, 36, 40 cycles:", ", ".join(f"{fit(d):.2e}" for d in (32, 36, 40)))
    for e, s in out["executions"].items():
        a, f = s["fit"]["prefactor"], s["fit"]["fidelity_per_cycle"]
        print(f"execution {e}: F(d) = {a:.3f} x {f:.4f}^d, F({depth}) = {a * f ** depth:.2e}")
    print(f"{'depth':>5s} {'mirror':>22s} {'3-patch':>22s} {'4-patch':>22s}")
    for d in sorted(points["mirror"]):
        cells = [f"{points[k][d][0]:.3e} ± {points[k][d][1]:.1e}" if d in points[k] else "" for k in ("mirror", "3-patch", "4-patch")]
        print(f"{d:5d} " + " ".join(f"{c:>22s}" for c in cells))
    print("collision ratio 2^m sum p^2 - 1 (ideal XEB), mean over patches; 1 for an anticoncentrated patch:")
    for k, label in (("K3", "26-qubit patches"), ("K4", "19/20-qubit patches")):
        print(f"  {label}: " + ", ".join(f"d={d}: {v:.3f}" for d, v in out["collision_ratio"][k].items()))


if __name__ == "__main__":
    main()
