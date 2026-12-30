#!/usr/bin/env python3
"""Remap seed pairs from OpenAlex IDs to a graph's compact index space.

The canonical ``seed-pairs-compact.csv`` carries both the Graph-1 compact
indices (``seed_a``/``seed_b``) AND the original OpenAlex work IDs
(``oa_id_a``/``oa_id_b``). To run any at-scale phase on Graph 2 or Graph 3,
the seeds must be re-expressed in THAT graph's compact index space.

Each graph's CSR ships an ``id_map.npy`` (sorted ``uint64`` OpenAlex numbers) and a parallel ``node_types.npy`` (type codes).
Numbers are unique only within one type, so the reverse map is a binary search on the number followed by a match on the work type.

Usage:
    python3 -m sync.remap_seeds \\
        --seed-csv .../seed-pairs-compact.csv \\
        --id-map   .../csr/combined_work_authors.id_map.npy \\
        --output   .../seeds/seed-pairs-graph2.csv
"""

from __future__ import annotations

from pathlib import Path

import sys

import argparse
import csv

import numpy as np

# Wrappers run this file by path, which puts sync/ rather than the repository root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sync.ids import TYPE_CODES  # noqa: E402


def remap(seed_csv: str, id_map_path: str, output_csv: str) -> None:
    # mmap: the id_map is multi-GB; searchsorted only needs sequential reads.
    id_map = np.load(id_map_path, mmap_mode="r")
    n = len(id_map)
    types_path = Path(id_map_path.removesuffix(".id_map.npy") + ".node_types.npy")
    if not types_path.exists():
        raise FileNotFoundError(f"{types_path} not found; rebuild the graph with sync.build_csr and sync.merge_csrs")
    types = np.load(types_path, mmap_mode="r")
    if len(types) != n:
        raise ValueError(f"{types_path} has {len(types)} entries but {id_map_path} has {n}; rebuild the graph")

    def work_index(number: int) -> int | None:
        """Seeds are works; other entity types may carry the same number."""
        i = int(np.searchsorted(id_map, number))
        while i < n and int(id_map[i]) == number:
            if int(types[i]) == TYPE_CODES["work"]:
                return i
            i += 1
        return None

    with open(seed_csv, newline="") as f:
        rows_in = list(csv.DictReader(f))

    # Preserve column order; overwrite seed_a/seed_b with the new compact ids.
    fieldnames = list(rows_in[0].keys()) if rows_in else []
    out_rows: list[dict] = []
    missing = 0
    for r in rows_in:
        try:
            oa_a = int(r["oa_id_a"])
            oa_b = int(r["oa_id_b"])
        except (KeyError, ValueError):
            missing += 1
            continue
        ca = work_index(oa_a)
        cb = work_index(oa_b)
        if ca is None or cb is None:
            missing += 1
            continue
        r["seed_a"] = str(ca)
        r["seed_b"] = str(cb)
        out_rows.append(r)

    with open(output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(
        f"remapped {len(out_rows)}/{len(rows_in)} pairs "
        f"({missing} dropped — a node absent from this graph's id_map); "
        f"wrote {output_csv}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed-csv", required=True, help="seed-pairs-compact.csv (with oa_id_a/oa_id_b)")
    p.add_argument("--id-map", required=True, help="graph <name>.id_map.npy (sorted uint64); <name>.node_types.npy must sit beside it")
    p.add_argument("--output", required=True, help="output seed-pairs-<graph>.csv")
    a = p.parse_args()
    remap(a.seed_csv, a.id_map, a.output)


if __name__ == "__main__":
    main()
