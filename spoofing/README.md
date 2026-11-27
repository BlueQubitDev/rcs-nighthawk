# Severing-attack analysis (Appendix F)

Measures what a severing (patch-product) spoofer can actually score against
the experimental circuits, and where the experiment sits relative to the
noise-induced transition.

The attack: partition the qubits into `(A, Ā)`, delete the CZ gates crossing
the cut, sample the two sides independently, submit the product samples. The
score such samples obtain against the *uncut* circuit is computed here
exactly — as an inner product of the target probability vector with the
severed product distribution, with no sampling noise — on sub-regions small
enough to simulate, and transferred to full size using the measured
boundary-locality of the decay.

## Scripts

| script | what it does | runtime |
|---|---|---|
| `min_cut.py` | randomized min-cut search over the coupler graph: best cut vs. side size, severed CZ per cycle, degree-2 modes | ~20 s |
| `spoof_attack.py` | exact attack score of single circuit instances on an m-qubit region, for balanced / min-cut / pendant cuts; fits the per-severed-CZ retained fraction `c` | minutes |
| `spoof_ensemble.py` | the same scores averaged over many independently drawn ensemble instances, on an explicit region (`--region`) or a BFS ball, which is what the deep-circuit means require | 6–23 min per 120 instances |
| `run_ensembles.py` | every ensemble run of Appendix F (`results/clean_regions.json`), in parallel, resumable | ~35 core-hours |
| `pool_ensembles.py` | pools the runs over their seeds and derives the numbers of Appendix F and its table | seconds |

Single-instance scores of a small-`|A|` mode fluctuate by `~2^{-(m-|A|)/2}`,
which buries the mean at large depth; the ensemble means of
`spoof_ensemble.py` are what the paper quotes. The reference circuit must
keep its per-cycle barriers (the colour classes are read from its DAG
layers); `data/circuits/full/d40_logical.qpy` does.

## Reproducing Appendix F

```bash
python spoofing/min_cut.py --circuit data/circuits/full/d40_logical.qpy \
    --out spoofing/results/min_cuts.json

# one run: the corner region with the 3-qubit block as the arm, 120 instances
python spoofing/spoof_ensemble.py --circuit data/circuits/full/d40_logical.qpy \
    --region "[39,40,41,42,48,49,50,51,57,58,59,60,66,67,68,74,75,76,77]" \
    --arm "[68,76,77]" --instances 120 --seed 11 \
    --out spoofing/rerun/ensembles/ens_Q1_corner107_seed11.json

# all 235 runs (regions, arms and seeds from results/clean_regions.json), then the pooled numbers
python spoofing/run_ensembles.py --workers 20
python spoofing/pool_ensembles.py --ensembles spoofing/rerun/ensembles --out spoofing/rerun/appendix_f.json

# the released runs
python spoofing/pool_ensembles.py
```

`pool_ensembles.py` takes the target `F_XEB(d)` from the mirror fit of
`data/counts/mirror_survival.json` (the fit of Fig. 2). The
`spoof_slope_per_cycle` columns of `min_cuts.json` use the script's assumed
damage rate (`--gamma 0.29`) and reference slope (`--exp-slope 0.1875`);
Appendix F uses only the cut inventory from it.

## Results (78 qubits, 133 couplers, 40 cycles)

The graph admits a balanced `34+44` cut through 8 couplers, blocks of 6 to
14 qubits through 5, a 4-qubit block through 3, a 3-qubit block (qubits 68,
76, 77, around the dropped physical qubit 107) through only 2, and eight
degree-2 qubits (0, 3, 4, 7, 68, 69, 76, 77). The ensembles run on four
rectangular regions of 19–20 qubits centred on these motifs and chosen so
that no qubit is attached by a single coupler (such pieces relax slowly,
keep the collision ratio of the region above its Porter–Thomas value and
inflate every two-sided score); 1,680–20,040 instances per region. Against
the 40-cycle target `F_XEB = 1.8e-4`:

| branch | b | χ(40) | margin |
|---|---|---|---|
| balanced 34+44 | 8 | 1e-29 – 1e-20 (extrapolated) | 6‡ |
| 6- to 14-qubit blocks | 5 | 1e-18 – 1e-12 (extrapolated) | 6‡ |
| block qubit 77, two-sided† | 2 | 1.1(0.3)e-4 | 1.6 |
| 3-qubit block, two-sided | 2 | ≈2e-5 | 10 |
| adjacent pairs, one-sided | 2–4 | <6.8e-5 (2σ) | 2.6 |
| singletons, one-sided | 2 | <4.7e-5 (2σ) | 3.8 |

‡ The margin of a wide cut is set not by its boundary term but by the slow
modes of the low-degree qubits inside its sides, which a two-sided attack
reproduces: at most half the collision-ratio excess of the surrounding
region, `≲3e-5` at 40 cycles.

The one-sided modes, essentially free for the attacker, are all consistent
with zero at 40 cycles; the one-sided mode of the whole 3-qubit block,
resolved up to 24 cycles, extrapolates to `7e-6`. The two-sided modes inside
the 3-qubit block are not score-dead: severing one of its qubits alone (two
couplers) leaves its neighbours hanging on a single coupler in the severed
remainder, and the score of the two severed parts then decays by a factor
0.34 per four cycles (qubit 77), against 0.45 for the fidelity. † For the
corner qubit 77 severed alone the score is
`4.8(0.4)e-4` at 36 cycles and `1.1(0.3)e-4` at 40 cycles, 1.2(1) and 0.6(2)
times the experimental fidelity; for qubits 68 and 76 it is `0.5(0.3)e-4`
and `0.9(0.3)e-4` at 40 cycles. No branch reaches the experimental score.
The strongest comes within a factor of two, but it needs exact samples of
the 77-qubit remainder, at `2^-1 / F_XEB(40) ≈ 3e3` times the cost of the
baseline of Eq. (3).

The measured retained fraction is `c = 0.44–0.55` per severed CZ with
prefactors `K = 1.2–38`; at the rate level the boundary bill exceeds the
noise saved by 1.5–2.0× for a degree-2 singleton and by 11–14× for the
balanced cut. The Porter–Thomas collision ratio reaches ≈1.01 by 24 cycles
and 1.00 by 32 cycles in every region (anticoncentration).

## Files in `results/`

| file | content |
|---|---|
| `min_cuts.json` | output of `min_cut.py` on the 40-cycle circuit: best cut per side size |
| `clean_regions.json` | the four regions, and every run set (region, arm, seeds) of Appendix F |
| `ensembles/ens_<run>_seed<s>.json` | one 120-instance run of `spoof_ensemble.py` each (235 runs) |
| `appendix_f.json` | output of `pool_ensembles.py`: pooled modes, fits, bounds, extrapolations and the table above |
