"""Directed message augmentation for missing Biolink symmetric and inverse opposites."""

from __future__ import annotations

import torch


def augment_biolink_opposites(
    edge_index: torch.Tensor,
    relations: torch.Tensor,
    edge_types: torch.Tensor,
    statement_ids: torch.Tensor,
    opposite_relations: torch.Tensor,
    forbidden_edge_index: torch.Tensor | None = None,
    forbidden_relations: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append reverse messages without changing any raw edge, predicate, or statement identity.

    The pinned map is required: symmetric and available inverse predicates use their actual
    opposite relation ID. Callers without a map keep their own frozen legacy reverse paths, so
    this function never infers a generic-reverse offset from the observed relation maximum.
    A derived opposite is emitted only when its directed triple is absent from the supplied raw
    edges. Forbidden directed triples, such as clinically excluded target rows, also suppress
    derivation without becoming messages themselves; their relation IDs may be raw or prepared
    generic-reverse IDs. Unmapped predicates and unavailable inverse vocabulary entries retain
    generic reverse messages. Statement IDs stay attached to the source statement; no evidence
    row is fabricated.
    """
    if (forbidden_edge_index is None) != (forbidden_relations is None):
        raise ValueError("forbidden opposite edges and relations must be supplied together")
    if forbidden_edge_index is not None and forbidden_relations is not None:
        forbidden_count = forbidden_edge_index.shape[1] if forbidden_edge_index.ndim == 2 else -1
        if forbidden_edge_index.shape != (2, forbidden_count) or forbidden_relations.shape != (forbidden_count,):
            raise ValueError("forbidden opposite inputs are not aligned")
        if forbidden_edge_index.device != edge_index.device or forbidden_relations.device != edge_index.device:
            raise ValueError("forbidden opposite inputs must be on the message device")
    count = edge_index.shape[1]
    if relations.shape != (count,) or edge_types.shape != (count,) or statement_ids.shape != (count,):
        raise ValueError("message opposite inputs are not aligned")
    if edge_index.shape != (2, count):
        raise ValueError("message opposite edge index must have shape [2, edges]")
    if count == 0:
        return edge_index, relations, edge_types, statement_ids
    if opposite_relations.device != edge_index.device or opposite_relations.dtype != torch.long:
        raise ValueError("opposite relation map must be an int64 tensor on the message device")
    if opposite_relations.ndim != 1 or opposite_relations.numel() < 1:
        raise ValueError("opposite relation map must be a nonempty vector")
    relation_vocabulary = opposite_relations.numel()
    if bool((relations < 0).any()) or int(relations.max()) >= 2 * relation_vocabulary:
        raise ValueError("relation ID exceeds the raw and generic-reverse relation range")
    if bool((opposite_relations < -1).any()) or bool((opposite_relations >= relation_vocabulary).any()):
        raise ValueError("opposite relation map contains an invalid relation ID")
    # Prepared training batches can already contain generic reverse IDs outside the raw Biolink
    # vocabulary. Preserve those rows, but derive only from raw predicates and never reverse a
    # generic reverse again. The key space covers both raw IDs and their generic opposites.
    relation_count = 2 * relation_vocabulary
    if (
        forbidden_relations is not None
        and forbidden_relations.numel()
        and (
            forbidden_relations.dtype != torch.long
            or bool((forbidden_relations < 0).any())
            or int(forbidden_relations.max()) >= relation_count
        )
    ):
        raise ValueError("forbidden opposite relations must be int64 IDs in the message relation range")
    raw_relation = relations < relation_vocabulary
    expected = opposite_relations[relations.clamp_max(relation_vocabulary - 1)]
    mapped = raw_relation & (expected >= 0)
    expected = torch.where(mapped, expected, relations + relation_vocabulary)
    present_expected = torch.where(raw_relation, expected, torch.zeros_like(expected))
    maximum_node = int(edge_index.max())
    if forbidden_edge_index is not None and forbidden_edge_index.numel():
        maximum_node = max(maximum_node, int(forbidden_edge_index.max()))
    node_count = maximum_node + 1
    if relation_count * node_count * node_count - 1 > torch.iinfo(torch.int64).max:
        raise ValueError("directed triple keys exceed the int64 message-index range")
    forward_keys = (edge_index[0] * relation_count + relations) * node_count + edge_index[1]
    if forbidden_edge_index is not None and forbidden_relations is not None:
        forbidden_keys = (
            forbidden_edge_index[0] * relation_count + forbidden_relations
        ) * node_count + forbidden_edge_index[1]
        forward_keys = torch.cat((forward_keys, forbidden_keys))
    opposite_keys = (edge_index[1] * relation_count + present_expected) * node_count + edge_index[0]
    sorted_forward = torch.sort(forward_keys).values
    positions = torch.searchsorted(sorted_forward, opposite_keys)
    available = sorted_forward.numel()
    present = (positions < available) & (sorted_forward[positions.clamp_max(available - 1)] == opposite_keys)
    keep = raw_relation & ~present
    reverse_relations = expected
    return (
        torch.cat((edge_index, edge_index[[1, 0]][:, keep]), dim=1),
        torch.cat((relations, reverse_relations[keep])),
        torch.cat((edge_types, edge_types[keep])),
        torch.cat((statement_ids, statement_ids[keep])),
    )


__all__ = ["augment_biolink_opposites"]
