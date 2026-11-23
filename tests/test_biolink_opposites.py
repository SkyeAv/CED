from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ced.model.evaluation import _full_message_details, _full_messages
from ced.model.inference import _messages
from ced.model.message_opposites import augment_biolink_opposites
from ced.model.topology import biolink_opposite_relation_ids, load_topology_config
from ced.model.training import config_hash


def test_opposite_topology_enters_configuration_hash_only_when_enabled() -> None:
    document = {"dataset_id": "d" * 64, "snapshot_id": "s" * 64, "relations": 3}
    default = config_hash(document, learning_rate=0.001, seed=7, auxiliary_weight=0.0)
    assert (
        config_hash(document, learning_rate=0.001, seed=7, auxiliary_weight=0.0, biolink_opposites_sha256=None)
        == default
    )
    assert (
        config_hash(
            document,
            learning_rate=0.001,
            seed=7,
            auxiliary_weight=0.0,
            biolink_opposites_sha256=load_topology_config().config_sha256,
        )
        != default
    )


def test_empty_and_invalid_opposite_inputs_fail_safely() -> None:
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    empty = torch.empty((0,), dtype=torch.long)
    opposite = torch.tensor([-1])
    edges, relations, types, statements = augment_biolink_opposites(empty_edges, empty, empty, empty, opposite)
    assert torch.equal(edges, empty_edges)
    assert torch.equal(relations, empty)
    assert torch.equal(types, empty)
    assert torch.equal(statements, empty)
    with pytest.raises(ValueError, match="not aligned"):
        augment_biolink_opposites(torch.tensor([[0], [1]]), empty, empty, empty, opposite)
    with pytest.raises(ValueError, match="int64"):
        augment_biolink_opposites(
            torch.tensor([[0], [1]]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="relation range"):
        augment_biolink_opposites(
            torch.tensor([[0], [1]]),
            torch.tensor([4]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([-1, -1]),
        )
    with pytest.raises(ValueError, match="int64 message-index range"):
        augment_biolink_opposites(
            torch.tensor([[9_999_999], [9_999_999]]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.full((100_000,), -1, dtype=torch.long),
        )


def test_prepared_generic_reverse_ids_remain_valid_without_double_reverse() -> None:
    edges, relations, types, statements = augment_biolink_opposites(
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([0, 1]),
        torch.tensor([0, 0]),
        torch.tensor([0, 0]),
        torch.tensor([-1]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [0, 1]
    assert types.tolist() == [0, 0]
    assert statements.tolist() == [0, 0]


def test_missing_symmetric_opposite_uses_same_predicate_and_source_statement() -> None:
    edges, relations, types, statements = augment_biolink_opposites(
        torch.tensor([[0], [1]]),
        torch.tensor([2]),
        torch.tensor([5]),
        torch.tensor([9]),
        torch.tensor([-1, -1, 2]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [2, 2]
    assert types.tolist() == [5, 5]
    assert statements.tolist() == [9, 9]


def test_forbidden_raw_opposite_is_not_rederived() -> None:
    edges, relations, types, statements = augment_biolink_opposites(
        torch.tensor([[0], [1]]),
        torch.tensor([0]),
        torch.tensor([5]),
        torch.tensor([9]),
        torch.tensor([0]),
        forbidden_edge_index=torch.tensor([[1], [0]]),
        forbidden_relations=torch.tensor([0]),
    )
    assert edges.tolist() == [[0], [1]]
    assert relations.tolist() == [0]
    assert types.tolist() == [5]
    assert statements.tolist() == [9]
    with pytest.raises(ValueError, match="supplied together"):
        augment_biolink_opposites(
            torch.tensor([[0], [1]]),
            torch.tensor([0]),
            torch.tensor([5]),
            torch.tensor([9]),
            torch.tensor([0]),
            forbidden_edge_index=torch.tensor([[1], [0]]),
        )
    with pytest.raises(ValueError, match="message relation range"):
        augment_biolink_opposites(
            torch.tensor([[0], [1]]),
            torch.tensor([0]),
            torch.tensor([5]),
            torch.tensor([9]),
            torch.tensor([0]),
            forbidden_edge_index=torch.tensor([[1], [0]]),
            forbidden_relations=torch.tensor([2]),
        )


def test_present_symmetric_opposite_is_not_duplicated() -> None:
    edges, relations, _, statements = augment_biolink_opposites(
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([2, 2]),
        torch.tensor([5, 5]),
        torch.tensor([9, 10]),
        torch.tensor([-1, -1, 2]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [2, 2]
    assert statements.tolist() == [9, 10]


def test_missing_inverse_uses_actual_inverse_predicate() -> None:
    edges, relations, _, statements = augment_biolink_opposites(
        torch.tensor([[0], [1]]),
        torch.tensor([2]),
        torch.tensor([5]),
        torch.tensor([9]),
        torch.tensor([-1, -1, 3, 2]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [2, 3]
    assert statements.tolist() == [9, 9]


def test_present_inverse_pair_keeps_both_raw_directions_without_derived_edges() -> None:
    edges, relations, _, statements = augment_biolink_opposites(
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([2, 3]),
        torch.tensor([5, 5]),
        torch.tensor([9, 10]),
        torch.tensor([-1, -1, 3, 2]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [2, 3]
    assert statements.tolist() == [9, 10]


def test_unmapped_predicate_retains_generic_reverse_channel() -> None:
    edges, relations, types, statements = augment_biolink_opposites(
        torch.tensor([[0], [1]]),
        torch.tensor([1]),
        torch.tensor([5]),
        torch.tensor([9]),
        torch.tensor([-1, -1, 0]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [1, 4]
    assert types.tolist() == [5, 5]
    assert statements.tolist() == [9, 9]


def test_default_full_messages_remain_byte_identical_to_legacy_reverse_behavior() -> None:
    edge_index = torch.tensor([[0, 1], [1, 2]])
    relations = torch.tensor([1, 4])
    splits = torch.tensor([0, 0])
    types = torch.tensor([3, 4])
    edges, message_relations, message_types, count = _full_messages(edge_index, relations, splits, types)
    assert edges.tolist() == [[0, 1, 1, 2], [1, 2, 0, 1]]
    assert message_relations.tolist() == [1, 4, 6, 9]
    assert message_types.tolist() == [3, 4, 3, 4]
    assert count == 5


def test_full_evaluation_opposites_keep_derived_statement_ids_aligned() -> None:
    edges, relations, types, statements, count = _full_message_details(
        torch.tensor([[0, 1], [1, 2]]),
        torch.tensor([0, 1]),
        torch.tensor([0, 2]),
        torch.tensor([3, 4]),
        torch.tensor([0, -1]),
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert relations.tolist() == [0, 0]
    assert types.tolist() == [3, 3]
    assert statements.tolist() == [0, 0]
    assert count == 4


def test_excluded_statement_cannot_generate_an_opposite_message() -> None:
    arrays = {
        "split": np.asarray([0, 0], dtype=np.int64),
        "edge_type_id": np.asarray([0, 0], dtype=np.int64),
        "head": np.asarray([0, 2], dtype=np.int64),
        "tail": np.asarray([1, 3], dtype=np.int64),
        "relation_id": np.asarray([0, 0], dtype=np.int64),
        "type_set_id": np.asarray([0, 0], dtype=np.int64),
    }
    edges, statements, relations, _, _ = _messages(arrays, "train", [0], torch.tensor([0], dtype=torch.long))
    assert edges.tolist() == [[2, 3], [3, 2]]
    assert statements.tolist() == [1, 1]
    assert relations.tolist() == [0, 0]


def test_excluded_raw_opposite_is_not_reconstructed_by_inference() -> None:
    arrays = {
        "split": np.asarray([0, 0], dtype=np.int64),
        "edge_type_id": np.asarray([0, 0], dtype=np.int64),
        "head": np.asarray([0, 1], dtype=np.int64),
        "tail": np.asarray([1, 0], dtype=np.int64),
        "relation_id": np.asarray([0, 0], dtype=np.int64),
        "type_set_id": np.asarray([0, 0], dtype=np.int64),
    }
    edges, statements, relations, _, _ = _messages(arrays, "train", [1], torch.tensor([0]))
    assert edges.tolist() == [[0], [1]]
    assert statements.tolist() == [0]
    assert relations.tolist() == [0]


def test_present_opposites_keep_statement_ids_aligned_without_duplicate_messages() -> None:
    arrays = {
        "split": np.asarray([0, 0], dtype=np.int64),
        "edge_type_id": np.asarray([0, 0], dtype=np.int64),
        "head": np.asarray([0, 1], dtype=np.int64),
        "tail": np.asarray([1, 0], dtype=np.int64),
        "relation_id": np.asarray([0, 1], dtype=np.int64),
        "type_set_id": np.asarray([0, 0], dtype=np.int64),
    }
    edges, statements, relations, _, _ = _messages(arrays, "train", None, torch.tensor([1, 0], dtype=torch.long))
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert statements.tolist() == [0, 1]
    assert relations.tolist() == [0, 1]


def test_relation_vocabulary_mapping_uses_pinned_symmetric_and_inverse_rules(tmp_path) -> None:
    config = load_topology_config()
    symmetric = sorted(config.symmetric_predicates)[0]
    left, right = config.swap_pairs()[0]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": symmetric, "idx": 0},
                {"id": left, "idx": 1},
                {"id": right, "idx": 2},
                {"id": "CED:local", "idx": 3},
            ]
        ),
        tmp_path / "relations.parquet",
    )
    mapping = biolink_opposite_relation_ids(tmp_path)
    assert mapping.tolist() == [0, 2, 1, -1]
    pq.write_table(pa.Table.from_pylist([{"id": left, "idx": 0}]), tmp_path / "relations.parquet")
    assert biolink_opposite_relation_ids(tmp_path).tolist() == [-1]
