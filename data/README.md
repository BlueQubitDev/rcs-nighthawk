# Data

| path | content |
|---|---|
| `layout.json` | the 78 logical qubits and their physical qubits, the 133 couplers with their colour A-D, the schedule, base seed, the five patch partitions for K = 3 and K = 4, the ten mirror input strings, placement thresholds and execution options |
| `calibration.json` | calibration data of `ibm_phoenix` as reported by Qiskit Runtime: the snapshot used for the placement and the snapshots at the start and end of each execution (per qubit: readout error, `p10`, `p01`, SX error, T1, T2; per coupler: CZ error) |
| `circuits/` | all 293 circuits as QPY (Qiskit 1.4, format 13) and OpenQASM 3, with `manifest.json` (gate counts, SHA-256) |
| `counts/patched_K{K}_d{depth}.npz` | measured bitstrings of the 15 patched circuits of one data point in each execution, arrays `partition{j}_instance{i}_execution{e}` |
| `counts/mirror_survival.json` | mirror benchmark: `hits[i][s]` of `shots[i][s]` executions of instance `i` prepared in input string `s` returned that string; `depths` is summed over the two executions, `executions` gives each one |
| `samples/full_d40.npz` | arrays `execution1` and `execution2`: the 10^6 samples of the full 40-cycle circuit from each execution |
| `qpu_usage.json` | QPU execution seconds per circuit family and depth for each execution, and shot totals |
| `results/` | reference outputs of the analysis scripts |

## Conventions

* **Qubits.**  Physical qubit `p` of the device sits at row `p // 10`, column `p % 10` of
  the 12 x 10 lattice.  The experiment uses rows 3-11 and columns 0-8; physical qubits 34,
  62 and 107 were dropped by the calibration filters.  Logical qubits `0 .. 77` number the
  retained qubits in row-major order.
* **Executions.**  Every circuit was executed twice, with identical circuits on the same
  qubits.  The paper sums the counts of the two executions per circuit; the analysis
  scripts also evaluate each execution on its own.
* **Bitstrings.**  One row of 10 bytes per shot: bit `q` of the row, little-endian within
  and across bytes (`numpy.packbits(bits, bitorder="little")`), is the outcome of logical
  qubit `q`.  The row is the little-endian byte representation of `x = sum_q bit_q * 2**q`,
  i.e. of `int(key, 2)` for a Qiskit counts key.  `rcs.io.shots_to_counts` converts back,
  `rcs.io.shots_to_bits` unpacks.  Arrays are sorted by `x`; the shot order was not
  retained.
* **Mirror circuits.**  `circuits/mirror/dNN_instanceI` contains a preparation layer
  `RX(theta[q])`; bind `theta[q] = pi` where character `q` of the input string is `1`.
  `NN` is the depth of the sequence `U U^dagger` (forward circuit of `NN / 2` cycles).
* **Patched circuits.**  `circuits/patched/K{K}/d{depth}/partition{j}_instance{i}` is the
  random circuit of instance `i` with the boundary couplers of partition `j` removed.
* **Full circuits.**  `circuits/full/dNN_logical` for 4-40 cycles (used for the contraction
  costs and Appendix F) and `circuits/full/d40_executed`, the sampled circuit compiled to
  the native gates `rz, sx, cz` on the 120-qubit register; it is gate for gate the circuit
  of both hardware jobs.
