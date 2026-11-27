"""Single-amplitude contraction cost of the experimental circuits versus depth (Table I).

For every depth the full 78-qubit logical circuit ``data/circuits/full/dNN_logical.qpy`` is
converted to a tensor network (:func:`flops_estimator.qiskit_to_quimb`) and simplified for the
amplitude ``<1...1|U|0...0>`` (quimb ``Circuit.amplitude_rehearse``).  Its contraction order is
searched with cotengra's ``HyperOptimizer`` (methods kahypar + greedy, objective = FLOPs,
Bayesian hyperparameter search, unlimited memory, no slicing) for a depth-scaled wall-clock
budget, in chunks that checkpoint the best tree found so far; the optimizer, and with it the
hyperparameter search, is kept across chunks.  ``C_amp`` is the contraction cost of the best
tree and ``width`` is log2 of its largest intermediate tensor.

Protocol of Table I: every depth was searched twice independently, as separate processes, with
budgets of 15 / 30 / 45 / 90 minutes on 10 workers at 8 / 12 / 16 / 20 cycles, 2 hours at 24
cycles and 4 hours at 28-40 cycles on 16 workers; 36 and 40 cycles were searched a third time
for 2 hours.  Table I quotes, per depth, the lowest cost of all searches made for it, including
the shorter searches of the first campaign.  ``results/depth_sweep.json`` lists every search and
marks the quoted one.

The search is stochastic and every value is an upper bound on the optimal cost: independent
searches of the same network differ by up to 0.5 decades below the saturation knee and by
about 0.3 decades at 36 and 40 cycles.  This script appends to a separate file.

    python depth_sweep.py                                 # one search per depth, paper budgets (about 21 h)
    python depth_sweep.py --depths 36 40 --tag b          # an independent search, e.g. in a second process
    python depth_sweep.py --depths 8 12 --budget 120 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cotengra as ctg  # noqa: E402
from qiskit import qpy  # noqa: E402

from flops_estimator import qiskit_to_quimb  # noqa: E402

#: Search budget in seconds (per search) and parallel workers used for Table I.
PAPER_BUDGET_S = {8: 900, 12: 1800, 16: 2700, 20: 5400, 24: 7200, 28: 14400, 32: 14400, 36: 14400, 40: 14400}
PAPER_WORKERS = {8: 10, 12: 10, 16: 10, 20: 10, 24: 16, 28: 16, 32: 16, 36: 16, 40: 16}
CHUNK_S = 900.0


def amplitude_network(qc):
    """Simplified tensor network of ``<1...1|U|0...0>`` as ``(inputs, output, size_dict)``."""
    qcirc = qiskit_to_quimb(qc.remove_final_measurements(inplace=False))
    tn = qcirc.amplitude_rehearse(b="1" * qcirc.N, optimize="greedy")["tn"]
    return [tuple(t.inds) for t in tn], (), {ix: d for t in tn for ix, d in zip(t.inds, t.shape)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depths", type=int, nargs="*", default=sorted(PAPER_BUDGET_S))
    parser.add_argument("--budget", type=float, default=None, help="seconds per depth (default: budgets of the paper)")
    parser.add_argument("--workers", type=int, default=None, help="parallel search workers (default: as in the paper)")
    parser.add_argument("--chunk", type=float, default=CHUNK_S, help="checkpoint interval in seconds (900)")
    parser.add_argument("--tag", default="a", help="label of this search in the output file")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "depth_sweep_rerun.json")
    args = parser.parse_args()

    circuits = HERE.parent / "data" / "circuits" / "full"
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    for depth in args.depths:
        with open(circuits / f"d{depth:02d}_logical.qpy", "rb") as fh:
            qc = qpy.load(fh)[0]
        budget = args.budget if args.budget is not None else PAPER_BUDGET_S[depth]
        workers = args.workers if args.workers is not None else PAPER_WORKERS[depth]
        inputs, output, size_dict = amplitude_network(qc)
        opt = ctg.HyperOptimizer(methods=["kahypar", "greedy"], minimize="flops", max_time=args.chunk,
                                 max_repeats=10_000_000, parallel=workers, progbar=False)
        entry = {"campaign": f"rerun {args.tag}", "tool": "chunked", "depth": depth, "cz": int(qc.count_ops().get("cz", 0)),
                 "width": None, "log10_camp": None, "trials": 0, "workers": workers, "budget_s": budget, "wall_s": 0.0}
        results.append(entry)
        t0, best_cost = time.time(), math.inf
        while True:
            opt.max_time = max(1.0, min(args.chunk, budget - (time.time() - t0)))
            tree = opt.search(inputs, output, size_dict)
            cost = max(float(tree.contraction_cost()), 1.0)
            if cost < best_cost:
                best_cost = cost
                entry.update(width=float(tree.contraction_width()), log10_camp=math.log10(cost))
            entry.update(trials=len(opt.scores), wall_s=time.time() - t0)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1))
            if time.time() - t0 >= budget - 30:
                break
        print(f"depth {depth:2d}: log10 C_amp = {entry['log10_camp']:.2f}, width = {entry['width']:.0f}, "
              f"{entry['trials']} trials on {workers} workers ({entry['wall_s']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
