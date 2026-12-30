"""Entity types must stay distinct through the CSR build and merge.

OpenAlex numeric suffixes are unique only within one entity type, so a work and a topic, author or institution can share a number.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
sparse = pytest.importorskip("scipy.sparse")
pytest.importorskip("duckdb")

from sync import build_combined_csr, build_csr, merge_csrs, remap_seeds  # noqa: E402
from sync.common import rt_dir  # noqa: E402
from sync.ids import TEST_VECTORS, TYPE_CODES, tag  # noqa: E402


def _shard(parquet_dir, rel, columns):
    shard_dir = rt_dir(parquet_dir, rel)
    shard_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), shard_dir / "part_0000.parquet")


def _build(tmp_path, shards):
    csr_dir = tmp_path / "csr"
    for rel, columns in shards.items():
        _shard(tmp_path / "data", rel, columns)
        build_csr.build_csr(rel, parquet_dir=tmp_path / "data", output_dir=csr_dir)
    out = csr_dir / "combined.npz"
    merge_csrs.merge_csrs(list(shards), csr_dir, out)
    ids = np.load(out.with_suffix(".id_map.npy"))
    types = np.load(out.with_suffix(".node_types.npy"))
    rows, cols = sparse.load_npz(out).nonzero()
    nodes = list(zip(types.tolist(), ids.tolist()))
    return nodes, {(nodes[r], nodes[c]) for r, c in zip(rows, cols)}


def test_tag_matches_the_shared_vectors():
    for entity_type, numeric_id, expected in TEST_VECTORS:
        assert tag(entity_type, numeric_id) == expected


def test_shared_numbers_stay_separate_nodes(tmp_path):
    work, author, topic, institution = (TYPE_CODES[t] for t in ("work", "author", "topic", "institution"))
    nodes, edges = _build(tmp_path, {
        "work_referenced_works": {"work_id": [7, 5], "referenced_work_id": [5, 9]},
        "work_authorships": {"work_id": [7], "authorship_id": [5]},
        "work_topics": {"work_id": [7], "topic_id": [9]},
        "institution_roles": {"institution_id": [5], "role_entity_id": [5], "role_prefix": ["I"]},
    })
    assert nodes == [(work, 5), (author, 5), (institution, 5), (work, 7), (work, 9), (topic, 9)]
    assert edges == {
        ((work, 7), (work, 5)),
        ((work, 5), (work, 9)),
        ((work, 7), (author, 5)),
        ((work, 7), (topic, 9)),
        ((institution, 5), (institution, 5)),
    }


def test_without_shared_numbers_the_node_order_is_by_number(tmp_path):
    nodes, _ = _build(tmp_path, {
        "work_referenced_works": {"work_id": [30], "referenced_work_id": [10]},
        "work_authorships": {"work_id": [30], "authorship_id": [20]},
    })
    assert [numeric_id for _, numeric_id in nodes] == [10, 20, 30]


def test_merge_refuses_a_per_relationship_csr_without_node_types(tmp_path):
    _shard(tmp_path / "data", "work_referenced_works", {"work_id": [1], "referenced_work_id": [2]})
    build_csr.build_csr("work_referenced_works", parquet_dir=tmp_path / "data", output_dir=tmp_path)
    (tmp_path / "work_referenced_works.node_types.npy").unlink()
    with pytest.raises(FileNotFoundError, match="node_types"):
        merge_csrs.merge_csrs(["work_referenced_works"], tmp_path, tmp_path / "combined.npz")


def test_remap_seeds_picks_the_work_among_shared_numbers(tmp_path):
    source, work, author = (TYPE_CODES[t] for t in ("source", "work", "author"))
    assert source < work < author
    np.save(tmp_path / "g.id_map.npy", np.array([5, 5, 5, 6, 8], dtype=np.uint64))
    np.save(tmp_path / "g.node_types.npy", np.array([source, work, author, author, work], dtype=np.uint8))
    seeds = tmp_path / "seeds.csv"
    seeds.write_text("seed_a,seed_b,oa_id_a,oa_id_b\n0,0,5,8\n0,0,6,8\n")
    remap_seeds.remap(str(seeds), str(tmp_path / "g.id_map.npy"), str(tmp_path / "out.csv"))
    assert (tmp_path / "out.csv").read_text().splitlines()[1:] == ["1,4,5,8"]


def test_combined_build_writes_numbers_and_types_beside_the_csr(tmp_path):
    work, author = TYPE_CODES["work"], TYPE_CODES["author"]
    _shard(tmp_path / "data", "work_referenced_works", {"work_id": [7], "referenced_work_id": [5]})
    _shard(tmp_path / "data", "work_authorships", {"work_id": [7], "authorship_id": [5]})
    out = tmp_path / "combined.npz"
    build_combined_csr.build_combined_csr(["work_referenced_works", "work_authorships"], tmp_path / "data", out, memory_limit="1G", temp_dir=tmp_path / "tmp")
    ids = np.load(out.with_suffix(".id_map.npy")).tolist()
    types = np.load(out.with_suffix(".node_types.npy")).tolist()
    nodes = list(zip(types, ids))
    rows, cols = sparse.load_npz(out).nonzero()
    assert nodes == [(work, 5), (author, 5), (work, 7)]
    assert {(nodes[r], nodes[c]) for r, c in zip(rows, cols)} == {((work, 7), (work, 5)), ((work, 7), (author, 5))}


@pytest.mark.parametrize("script", ["merge_csrs", "build_combined_csr", "remap_seeds"])
def test_script_runs_by_path(script, tmp_path):
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, str(root / "sync" / f"{script}.py"), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
