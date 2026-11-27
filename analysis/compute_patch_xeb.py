"""Step 1: patched XEB fidelity of every patched circuit.

For each of the 240 patched circuits (K = 3, 4; eight depths from 12 to 40 cycles; five
partitions; three instances) the script

1. loads the circuit from ``data/circuits/patched`` and splits it into its patches,
2. simulates every patch exactly (statevector; 26 qubits for K = 3, 19 or 20 for K = 4),
3. loads the measured bitstrings of both executions from ``data/counts`` and evaluates the
   ideal-XEB normalised product estimator of :func:`rcs.estimators.patched_xeb` on the
   counts summed over the two executions (the values of the paper) and on each execution.

One record per circuit is written to ``data/results/patch_xeb.json``; the file is rewritten
after every data point, so an interrupted run resumes where it stopped.  Runtime: about one
hour on 20 cores, dominated by the 26-qubit patches.

    python analysis/compute_patch_xeb.py [--threads 8] [--restart]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qiskit import qpy  # noqa: E402

from rcs.circuits import split_patched_circuit  # noqa: E402
from rcs.estimators import patched_xeb  # noqa: E402
from rcs.io import load_shots, merge_shots  # noqa: E402
from rcs.layout import load_layout  # noqa: E402
from rcs.simulate import ideal_probabilities  # noqa: E402

PER_EXECUTION_FIELDS = ("fidelity", "se", "shots", "patch_fidelity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=None, help="simulator threads (default: all cores)")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "results" / "patch_xeb.json")
    parser.add_argument("--restart", action="store_true", help="ignore an existing output file")
    args = parser.parse_args()

    layout = load_layout(ROOT / "data" / "layout.json")
    records = [] if args.restart or not args.out.exists() else json.loads(args.out.read_text())
    done = {(r["K"], r["depth"]) for r in records}
    t0 = time.time()
    for k in (3, 4):
        for depth in layout.depths["patched"]:
            if (k, depth) in done:
                continue
            shots = load_shots(ROOT / "data" / "counts" / f"patched_K{k}_d{depth}.npz")
            executions = sorted({m.group(1) for key in shots for m in [re.search(r"_execution(\d+)$", key)] if m})
            group = []
            for j, (_, patch_qubits) in enumerate(layout.partitions[k]):
                for i in range(layout.instances):
                    name = f"partition{j}_instance{i}"
                    with open(ROOT / "data" / "circuits" / "patched" / f"K{k}" / f"d{depth}" / f"{name}.qpy", "rb") as fh:
                        circuit = qpy.load(fh)[0]
                    subs, index_map = split_patched_circuit(circuit, patch_qubits)
                    probs = {p: ideal_probabilities(subs[p], threads=args.threads) for p in subs}
                    per_execution = {e: shots[f"{name}_execution{e}"] for e in executions}
                    summed = patched_xeb(merge_shots(*per_execution.values()), probs, index_map)
                    single = {e: {f: v for f, v in patched_xeb(s, probs, index_map).items() if f in PER_EXECUTION_FIELDS}
                              for e, s in per_execution.items()}
                    group.append({"K": k, "depth": depth, "partition": j, "instance": i, **summed, "executions": single})
            records = sorted(records + group, key=lambda r: (r["K"], r["depth"], r["partition"], r["instance"]))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(records, indent=1))
            mean = sum(r["fidelity"] for r in group) / len(group)
            print(f"K={k} depth={depth}: {len(group)} circuits, mean F = {mean:.3e} (summed over executions "
                  f"{', '.join(executions)}) [{time.time() - t0:.0f} s]", flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
