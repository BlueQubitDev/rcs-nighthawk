"""Compact storage of measured bitstrings.

A measured bitstring of the ``n`` logical qubits (``n = 78``) is stored as one row of
``ceil(n / 8)`` bytes: bit ``q`` of the row, counted little-endian within and across
bytes (``numpy.packbits(bits, bitorder="little")``), is the outcome of logical qubit ``q``.
The row is the little-endian byte representation of ``x = sum_q bit_q * 2**q``, i.e. of
``int(key, 2)`` for a Qiskit counts key (rightmost character = qubit 0).  All shots of one
circuit form a ``uint8`` array of shape ``(shots, ceil(n / 8))`` sorted by ``x``; shot order
carries no information because the hardware results were retrieved as counts.

Files
-----
``data/counts/patched_K{K}_d{depth}.npz``
    arrays ``partition{j}_instance{i}_execution{e}`` with the shots of that patched circuit
    in execution ``e`` (1 or 2).
``data/samples/full_d40.npz``
    arrays ``execution1`` and ``execution2``, the 10^6 samples of the full 40-cycle circuit
    from each execution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np


def num_bytes(num_qubits: int) -> int:
    """Bytes per stored shot."""
    return (int(num_qubits) + 7) // 8


def keys_to_rows(keys: Iterable[str]) -> np.ndarray:
    """Qiskit counts keys (all of equal length) -> packed rows, one per key."""
    keys = list(keys)
    if not keys:
        return np.zeros((0, 0), dtype=np.uint8)
    n = len(keys[0])
    chars = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8).reshape(len(keys), n)
    bits = (chars[:, ::-1] - ord("0")).astype(np.uint8)          # column q = qubit q
    return np.packbits(bits, axis=1, bitorder="little")


def rows_to_keys(rows: np.ndarray, num_qubits: int) -> list:
    """Inverse of :func:`keys_to_rows`."""
    bits = shots_to_bits(rows, num_qubits)[:, ::-1] + ord("0")
    return [r.tobytes().decode("ascii") for r in bits.astype(np.uint8)]


def sort_shots(rows: np.ndarray) -> np.ndarray:
    """Sort packed rows by their integer value (most significant byte last)."""
    rows = np.asarray(rows, dtype=np.uint8)
    return rows[np.lexsort(rows.T)] if len(rows) else rows


def counts_to_shots(counts: Mapping[str, int]) -> np.ndarray:
    """Expand a counts dictionary into a sorted array with one packed row per shot."""
    rows = keys_to_rows(counts.keys())
    reps = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
    return sort_shots(np.repeat(rows, reps, axis=0))


def shots_to_counts(shots: np.ndarray, num_qubits: int) -> Dict[str, int]:
    """Inverse of :func:`counts_to_shots`."""
    values, reps = np.unique(np.asarray(shots, dtype=np.uint8), axis=0, return_counts=True)
    return {k: int(r) for k, r in zip(rows_to_keys(values, num_qubits), reps)}


def merge_shots(*arrays: np.ndarray) -> np.ndarray:
    """Shots of several executions of the same circuit, summed (sorted concatenation)."""
    return sort_shots(np.concatenate([np.asarray(a, dtype=np.uint8) for a in arrays], axis=0))


def shots_to_bits(shots: np.ndarray, num_qubits: int) -> np.ndarray:
    """``(shots, num_qubits)`` array of 0/1 outcomes; column ``q`` is logical qubit ``q``."""
    return np.unpackbits(np.asarray(shots, dtype=np.uint8), axis=1, count=int(num_qubits), bitorder="little")


def save_shots(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write named shot arrays to a compressed ``.npz`` file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.uint8) for k, v in arrays.items()})


def load_shots(path: str | Path) -> Dict[str, np.ndarray]:
    """Read every shot array of a ``.npz`` file."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def extract_bits(shots: np.ndarray, qubits) -> np.ndarray:
    """Sub-bitstring integers: bit ``j`` of the result is bit ``qubits[j]`` of each shot."""
    qubits = list(qubits)
    bits = np.unpackbits(np.asarray(shots, dtype=np.uint8), axis=1, bitorder="little")[:, qubits]
    return bits.astype(np.int64) @ (np.int64(1) << np.arange(len(qubits), dtype=np.int64))
