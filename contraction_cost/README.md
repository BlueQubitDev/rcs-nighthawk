# Contraction-cost estimator

Tensor-network estimate of the classical cost of random-circuit sampling, built on
[quimb](https://quimb.readthedocs.io) and [cotengra](https://cotengra.readthedocs.io).
It follows the cost methodology of Morvan et al., Nature 634, 328 (2024).

| quantity | meaning |
|---|---|
| `C_amp` | complex multiply-adds to contract one amplitude `<b|U|0>` with unlimited memory |
| width | log2 of the largest intermediate tensor of the best contraction tree |
| `W = 8 * kappa * N_s * F * C_amp` | machine FLOPs to draw `N_s` samples at fidelity `F` by frugal rejection sampling, `kappa = 10` |
| `t = W / (0.20 * 2.056e18)` | runtime on Frontier at 20 % of its theoretical peak (TOP500, since November 2024) |

## Files

| file | purpose |
|---|---|
| `sampling_cost.py` | library: `single_amplitude_cost`, `sparse_batched_cost`, `sampling_cost`, memory, fidelity and machine models |
| `flops_estimator.py` | Qiskit circuit -> quimb tensor network; quick amplitude-cost estimate |
| `load_rcs_tnsa_graph.py` | parser for Google's `.graph` tensor-network files |
| `depth_sweep.py` | **Table I**: `C_amp` and width of the 78-qubit circuits at 8-40 cycles |
| `estimate_sampling_cost.py` | command-line tool: one circuit -> cost report under several memory models |
| `run_rcs_tnsa_graphs.py` | **Appendix E**: the same search on the five published reference networks |
| `validation_table.py` | prints the Appendix E table from `results/validation` |
| `results/depth_sweep.json` | every search made for Table I; the value quoted per depth is marked `"table_I": true` |
| `results/memory_capped_d40.json` | 40 cycles within Frontier's memory: sliced single amplitude and batched contraction |
| `results/validation/*.json` | search results on the reference networks (5 h x 128 cores per contraction mode) |
| `data/google_rcs_tnsa/` | the reference networks, see `NOTICE.md` there |
| `docs/sampling_cost_notes.md` | technical note on the cost model |

## Usage

```bash
pip install quimb cotengra kahypar optuna qiskit        # versions in ../requirements.txt

python validation_table.py                                # Appendix E from the stored results
python depth_sweep.py --depths 8 12 --budget 120 --workers 4   # quick look; omit the options for the paper protocol
python depth_sweep.py --depths 36 40 --tag b              # an independent repeat search, e.g. in a second process
python estimate_sampling_cost.py --circuit ../data/circuits/full/d40_logical.qpy \
       --samples 1000000 --f-xeb 1.8e-4 --memory-preset ideal --opt-time 600 --depth 40
python run_rcs_tnsa_graphs.py --graphs all --opt-time 600 --parallel 8 --out results/rcs_tnsa_rerun.json
```

## Table I

Best-found single-amplitude cost of the 78-qubit circuits, unlimited memory, as stored in
`results/depth_sweep.json` (the entries with `"table_I": true`).  At 4 cycles the simplified
network contracts trivially.  `analysis/sampling_cost_table.py` combines these values with the
fitted fidelity into the sampling cost.

| cycles | 2q gates | width | log10 C_amp | quoted search |
|---:|---:|---:|---:|---|
| 8 | 266 | 12 | 5.59 | 2026-11-16, 15 min on 10 workers |
| 12 | 399 | 23 | 9.26 | 2026-11-16, 30 min on 10 workers |
| 16 | 532 | 34 | 12.70 | 2026-11-16, 45 min on 10 workers |
| 20 | 665 | 48 | 16.52 | 2026-11-13, 15 min on 8 workers |
| 24 | 798 | 57 | 19.69 | 2026-11-16, 2 h on 16 workers |
| 28 | 931 | 70 | 23.14 | 2026-11-16, 4 h on 16 workers |
| 32 | 1064 | 78 | 25.70 | 2026-11-14, 2.5 h on 6 workers |
| 36 | 1197 | 82 | 27.23 | 2026-11-16, 4 h on 16 workers |
| 40 | 1330 | 82 | 27.39 | 2026-11-14, 2.5 h on 6 workers |

## Search budget and reproducibility

Path quality, not the cost formula, dominates the error of such estimates.  Without
`kahypar` the search falls back to greedy and costs come out orders of magnitude too
high.  Every depth of Table I was searched twice independently, as separate processes, for
15 / 30 / 45 / 90 minutes on 10 workers at 8 / 12 / 16 / 20 cycles, 2 hours at 24 cycles and
4 hours at 28-40 cycles on 16 workers (up to 1.2 x 10^4 trials per search); 36 and 40 cycles
were searched a third time for 2 hours.  Table I quotes the lowest cost of all searches of a
depth, which includes the shorter searches of the first campaign (2026-11-10 to 11-14:
2 minutes to 2.5 hours on 4-12 workers); at 20, 32 and 40 cycles one of these gave the
quoted value.  The two independent searches of 2026-11-16 agree within 0.01-0.27 decades
except at 16 cycles (0.37) and 32 cycles (0.50); at 36 and 40 cycles the three searches agree
within 0.04 and 0.26 decades.  Since the depth-36 network contains the depth-32 network, the
optimal `C_amp(32)` is bounded above by the depth-36 entry.  The search is stochastic, so a
rerun reproduces the values only within this scatter, and every value is an upper bound on
the optimal contraction cost.  All numbers of Table I assume unlimited working memory.

All searches use the same network, the amplitude `<1...1|U|0...0>` of
`../data/circuits/full/dNN_logical.qpy` converted by `flops_estimator.qiskit_to_quimb` and
simplified by quimb's `Circuit.amplitude_rehearse`, and the same optimizer settings
(cotengra `HyperOptimizer`, methods kahypar + greedy, `minimize="flops"`, optuna
hyperparameter search, no slicing).  The first campaign ran one search call per depth
(`sampling_cost.single_amplitude_cost`); the 40-cycle search of 2026-11-10 and the
2026-11-16 searches kept one optimizer across 15-minute checkpoints, as `depth_sweep.py`
does.  Library versions: cotengra 0.7.4, quimb 1.11.0, kahypar 1.3.7, optuna 5.0.0,
qiskit 1.4.2.

## Within Frontier's memory (40 cycles)

`results/memory_capped_d40.json` holds two 4-hour searches on 16 workers at 40 cycles in
which every intermediate tensor was limited to 2^49 elements:

| contraction | best found | work at F = 1.79e-4 | Frontier time |
|---|---|---|---|
| single amplitude, sliced (`minimize="combo"`, slicing and sliced reconfiguration) | log10 C_amp = 32.51 over 2^43 slices | 4.6e36 FLOPs | 3.6e11 years |
| batched sparse output, scored by `W(K) = 8 F (kappa N_s / K) C_sparse(K)` | K = 1, log10 C_sparse = 33.25 | 2.5e37 FLOPs | 2.0e12 years |

These are the searches behind the sentence of the paper that memory-capped contraction, for
single amplitudes and for batched amplitudes, "did not come below 3 x 10^11 Frontier years".
The sliced search corresponds to `single_amplitude_cost(qc, MemoryModel.width(49), ...)`.
The batched search optimized `W(K)` directly with a tool that is not part of this release;
`sampling_cost.sparse_batched_cost` evaluates the same cost formula on a tree found for the
open state.

The runtime fields stored in `results/validation/*.json` were computed with the 2022 Frontier
peak of 1.685e18 FLOPS; the Appendix E table of the paper uses 2.056e18.
