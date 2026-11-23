from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch  # pyright: ignore[reportMissingImports]

from ced.acquisition.base import atomic_write_json
from ced.model.message_opposites import augment_biolink_opposites
from ced.model.negatives import TypedPools, typed_pools
from ced.model.schemas import TensorRef
from ced.model.scoring import load_scoring_state
from ced.model.topology import biolink_opposite_relation_ids, load_topology_config
from ced.model.training import Device, RelationalAutoencoder, build_model, persisted_edge_type_count, resolve_device

Ranking = Literal["exact", "sampled"]
_TARGET_BATCH_SIZE = 32


def _group_pairs(pairs: np.ndarray, values: np.ndarray) -> dict[tuple[int, int], set[int]]:
    """Group values by two-column keys with vectorized sorting, not row loops."""
    if not values.size:
        return {}
    order = np.lexsort((values, pairs[:, 1], pairs[:, 0]))
    sorted_pairs = pairs[order]
    sorted_values = values[order]
    starts = np.concatenate(
        (np.array([0], dtype=np.int64), np.flatnonzero(np.any(sorted_pairs[1:] != sorted_pairs[:-1], axis=1)) + 1)
    )
    ends = np.append(starts[1:], values.size)
    return {
        (int(sorted_pairs[start, 0]), int(sorted_pairs[start, 1])): set(sorted_values[start:end].tolist())
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True)
    }


def _build_positives(edge_index: torch.Tensor, relations: torch.Tensor) -> dict[tuple[int, int], set[int]]:
    """Build the bidirectional (node, relation) positive index in bulk."""
    heads = edge_index[0].detach().cpu().numpy()
    tails = edge_index[1].detach().cpu().numpy()
    relation_values = relations.detach().cpu().numpy()
    pairs = np.concatenate((np.column_stack((heads, relation_values)), np.column_stack((tails, relation_values))))
    return _group_pairs(pairs, np.concatenate((tails, heads)))


def _full_message_details(
    edge_index: torch.Tensor,
    relations: torch.Tensor,
    splits: torch.Tensor,
    edge_types: torch.Tensor,
    opposite_relations: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    train = torch.nonzero(splits == 0).flatten()
    if not train.numel():
        raise ValueError("evaluation requires at least one training statement for topology")
    train_relations = relations[train]
    train_types = edge_types[train]
    count = int(train_types.max()) + 1
    if opposite_relations is None:
        # Preserve the frozen evaluation contract: its generic reverse offset uses the global
        # relation maximum, including relations that occur only in validation/test splits.
        return (
            torch.cat((edge_index[:, train], edge_index[[1, 0]][:, train]), dim=1),
            torch.cat((train_relations, train_relations + int(relations.max()) + 1)),
            torch.cat((train_types, train_types)),
            torch.cat((train, train)),
            count,
        )
    edges, message_relations, message_types, message_statements = augment_biolink_opposites(
        edge_index[:, train], train_relations, train_types, train, opposite_relations
    )
    return edges, message_relations, message_types, message_statements, count


def _full_messages(
    edge_index: torch.Tensor,
    relations: torch.Tensor,
    splits: torch.Tensor,
    edge_types: torch.Tensor,
    opposite_relations: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    edges, message_relations, message_types, _, count = _full_message_details(
        edge_index, relations, splits, edge_types, opposite_relations
    )
    return edges, message_relations, message_types, count


def filtered_rank(scores: torch.Tensor, target: int, filtered: set[int]) -> int:
    mask = torch.ones(scores.shape, dtype=torch.bool, device=scores.device)
    excluded = [index for index in filtered if index != target]
    if excluded:
        mask[torch.as_tensor(excluded, dtype=torch.long, device=scores.device)] = False
    mask[target] = True
    return int((scores[mask] > scores[target]).sum().item()) + 1


def _sampled_selection(
    target: int,
    filtered: set[int],
    candidates: np.ndarray | None,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    """Select from a nonempty declared pool, retaining the held-out target."""
    if candidates is None or candidates.size == 0:
        raise ValueError("ranking candidate pool must not be empty")
    pool = candidates
    if pool.size > count:
        pool = rng.choice(pool, size=count, replace=False)
    chosen = np.union1d(pool, np.array([target], dtype=np.int64))
    if filtered:
        excluded = np.array(sorted(index for index in filtered if index != target), dtype=np.int64)
        chosen = chosen[~np.isin(chosen, excluded)]
    if target not in chosen:
        chosen = np.append(chosen, target)
    return chosen


def _selection_rank(scores: torch.Tensor, target: int, chosen: np.ndarray) -> int:
    selected = torch.as_tensor(chosen, dtype=torch.long, device=scores.device)
    return int((scores[selected] > scores[target]).sum().item()) + 1


def sampled_rank(
    scores: torch.Tensor,
    target: int,
    filtered: set[int],
    candidates: np.ndarray | None,
    rng: np.random.Generator,
    count: int,
) -> int:
    chosen = _sampled_selection(target, filtered, candidates, rng, count)
    return _selection_rank(scores, target, chosen)


def _score_relation_batch(
    model: RelationalAutoencoder,
    state: torch.Tensor,
    heads: list[int],
    tails: list[int],
    relation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score same-relation targets together with bounded batched decoder calls."""
    head_ids = torch.tensor(heads, dtype=torch.long, device=state.device)
    tail_ids = torch.tensor(tails, dtype=torch.long, device=state.device)
    relation_ids = torch.full((len(heads),), relation, dtype=torch.long, device=state.device)
    node_real, node_imaginary = model.decoder.complex_states(state)
    head_real, head_imaginary = model.decoder.complex_states(state[head_ids])
    tail_real, tail_imaginary = model.decoder.complex_states(state[tail_ids])
    relation_real, relation_imaginary = model.decoder.relations(relation_ids).chunk(2, dim=-1)
    # Project each distinct target and the graph once, instead of projecting an
    # expanded (targets x entities) matrix. Broadcasting only repeats the same
    # elementwise ComplEx products and reduction order as decoder.score().
    tail_scores = (
        head_real.unsqueeze(1) * relation_real.unsqueeze(1)
        - head_imaginary.unsqueeze(1) * relation_imaginary.unsqueeze(1)
    ).mul(node_real).sum(-1) + (
        head_real.unsqueeze(1) * relation_imaginary.unsqueeze(1)
        + head_imaginary.unsqueeze(1) * relation_real.unsqueeze(1)
    ).mul(node_imaginary).sum(-1)
    head_scores = (node_real * relation_real.unsqueeze(1) - node_imaginary * relation_imaginary.unsqueeze(1)).mul(
        tail_real.unsqueeze(1)
    ).sum(-1) + (node_real * relation_imaginary.unsqueeze(1) + node_imaginary * relation_real.unsqueeze(1)).mul(
        tail_imaginary.unsqueeze(1)
    ).sum(-1)
    return tail_scores, head_scores


def evaluate_dataset(
    root: Path,
    *,
    split: str = "test",
    checkpoint: Path | None = None,
    seed: int = 20261110,
    family_prefix: str = "CED:Family_",
    hits: tuple[int, ...] = (1, 3, 10),
    device: Device = "auto",
    ranking: Ranking = "exact",
    sampled_candidates: int = 1000,
    rank_export_path: Path | None = None,
    biolink_opposites: bool = False,
) -> dict[str, object]:
    if split not in {"validation", "test"}:
        raise ValueError("evaluation split must be validation or test")
    if ranking not in {"exact", "sampled"}:
        raise ValueError("ranking must be exact or sampled")
    if sampled_candidates < 1:
        raise ValueError("sampled candidate count must be positive")
    resolved = resolve_device(device)
    document = json.loads((root / "manifest.json").read_text())
    references = {name: TensorRef.model_validate(item) for name, item in document["tensors"].items()}
    arrays = {name: reference.load(root) for name, reference in references.items()}
    pools: TypedPools = typed_pools(
        np.stack((arrays["head"], arrays["tail"])), arrays["relation_id"], arrays["split"], arrays["type_set_id"]
    )

    def tensor(name: str) -> torch.Tensor:
        return torch.from_numpy(arrays[name]).to(resolved)

    checkpoint_payload: dict[str, Any] | None = None
    if checkpoint is not None:
        loaded_checkpoint: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=True)
        checkpoint_payload = loaded_checkpoint
        checkpoint_metrics = loaded_checkpoint.get("metrics", {})
        if bool(checkpoint_metrics.get("biolink_opposites", False)) != biolink_opposites:
            raise ValueError("evaluation Biolink opposite toggle does not match the training checkpoint")
        if (
            biolink_opposites
            and checkpoint_metrics.get("biolink_opposites_sha256") != load_topology_config().config_sha256
        ):
            raise ValueError("evaluation Biolink opposite topology does not match the training checkpoint")
    opposite = biolink_opposite_relation_ids(root) if biolink_opposites else None
    opposite_tensor = torch.from_numpy(opposite).to(resolved) if opposite is not None else None
    edge_type_count = persisted_edge_type_count(document, root, arrays=arrays)
    edge_index = torch.from_numpy(np.stack((arrays["head"], arrays["tail"]))).to(resolved)
    relations, splits, edge_types = tensor("relation_id"), tensor("split"), tensor("edge_type_id")
    messages, message_relations, message_types, message_statements, message_count = _full_message_details(
        edge_index, relations, splits, edge_types, opposite_tensor
    )
    if message_count != edge_type_count:
        raise ValueError("edge type count differs between full evaluation messages and the manifest")
    model = build_model(document, root, edge_type_count, seed).to(resolved)
    if checkpoint_payload is not None:
        restored = checkpoint_payload["state"]
        load_scoring_state(model, restored)
        del restored
    model.eval()
    entity_ids = torch.arange(int(document["entities"]), device=resolved)
    with torch.no_grad():
        state = model.encoder(
            model.features.node_features(entity_ids),
            messages,
            message_types,
            model.features.statement_features(message_relations, message_statements),
        )
    positives = _build_positives(edge_index, relations)
    split_id = 1 if split == "validation" else 2
    targets = torch.nonzero(splits == split_id).flatten()
    if not targets.numel():
        raise ValueError(f"no target statements in {split} split")
    entities = pq.read_table(root / "entities.parquet", columns=["id"])["id"].to_pylist()
    predicates = pq.read_table(root / "relations.parquet", columns=["id"])["id"].to_pylist()
    ranks: list[int] = []
    groups: dict[str, list[int]] = {}
    random = np.random.default_rng(seed)
    # Bulk host fetches preserve target order; sampled candidates are selected
    # in that same order before relation grouping, so the RNG stream is unchanged.
    head_list = edge_index[0, targets].tolist()
    relation_list = relations[targets].tolist()
    tail_list = edge_index[1, targets].tolist()
    target_rows = list(zip(head_list, relation_list, tail_list, strict=True))
    for relation in set(relation_list):
        for side, candidates in (("subject", pools.subjects.get(relation)), ("object", pools.objects.get(relation))):
            if candidates is None or candidates.size == 0:
                raise ValueError(f"relation {relation} has no {side} ranking candidates")
    candidate_count = sampled_candidates if ranking == "sampled" else int(document["entities"])
    selections = [
        (
            _sampled_selection(
                tail,
                positives.get((head, relation), set()),
                pools.objects.get(relation),
                random,
                candidate_count,
            ),
            _sampled_selection(
                head,
                positives.get((tail, relation), set()),
                pools.subjects.get(relation),
                random,
                candidate_count,
            ),
        )
        for head, relation, tail in target_rows
    ]
    relation_positions: dict[int, list[int]] = {}
    for position, relation in enumerate(relation_list):
        relation_positions.setdefault(relation, []).append(position)
    rank_pairs: list[tuple[int, int] | None] = [None] * len(target_rows)
    with torch.no_grad():
        for relation, positions in relation_positions.items():
            for start in range(0, len(positions), _TARGET_BATCH_SIZE):
                batch_positions = positions[start : start + _TARGET_BATCH_SIZE]
                tail_scores, head_scores = _score_relation_batch(
                    model,
                    state,
                    [head_list[position] for position in batch_positions],
                    [tail_list[position] for position in batch_positions],
                    relation,
                )
                for row, position in enumerate(batch_positions):
                    head, _, tail = target_rows[position]
                    tail_selection, head_selection = selections[position]
                    tail_rank = _selection_rank(tail_scores[row], tail, tail_selection)
                    head_rank = _selection_rank(head_scores[row], head, head_selection)
                    rank_pairs[position] = (tail_rank, head_rank)
    # Restore statement order before aggregating so floating-point reduction
    # order, group insertion order, and the final report match the reference.
    for (head, relation, tail), rank_pair in zip(target_rows, rank_pairs, strict=True):
        assert rank_pair is not None
        for rank, endpoint in zip(rank_pair, (tail, head), strict=True):
            ranks.append(rank)
            groups.setdefault(f"predicate:{predicates[relation]}", []).append(rank)
            identifier = entities[endpoint]
            if identifier.startswith(family_prefix):
                groups.setdefault("ced_family", []).append(rank)
    tensor_ranks = torch.tensor(ranks, dtype=torch.float64)
    report: dict[str, object] = {
        "split": split,
        "ranking": ranking,
        "device": str(resolved),
        "support": len(ranks),
        "mrr": float((1 / tensor_ranks).mean()),
        "hits": {f"hits@{k}": float((tensor_ranks <= k).float().mean()) for k in hits},
    }
    if ranking == "sampled":
        report["sampled_candidates"] = sampled_candidates
    if biolink_opposites:
        report["biolink_opposites"] = True
        report["biolink_opposites_sha256"] = load_topology_config().config_sha256
    if rank_export_path is not None:
        # One row per evaluated statement, written as a typed sidecar instead of embedded in the
        # report. Positions index the dataset's statement order, the same order the derived
        # clinical group index uses, so every later grouping - per clinical group, per family,
        # family-size-weighted means, sensitivity analyses - becomes a CPU recomputation instead
        # of another paid GPU evaluation. Imported lazily because this runs inside the GPU image.
        from ced.model.clinical_metrics import write_statement_ranks

        write_statement_ranks(
            rank_export_path,
            {
                "positions": targets.tolist(),
                "tail_ranks": [pair[0] for pair in rank_pairs if pair is not None],
                "head_ranks": [pair[1] for pair in rank_pairs if pair is not None],
            },
        )
    for name, values in sorted(groups.items()):
        values_tensor = torch.tensor(values, dtype=torch.float64)
        report[name] = {
            "support": len(values),
            "mrr": float((1 / values_tensor).mean()),
            "hits": {f"hits@{k}": float((values_tensor <= k).float().mean()) for k in hits},
        }
    return report


def preserve_training_metrics(run_root: Path) -> dict[str, object] | None:
    """Snapshot the training-owned ``metrics.json`` before an evaluation overwrites it.

    Why: the transfer plan always downloads a container's metrics into ``metrics.json``, so
    running an evaluation silently replaces the training record. Candidate selection needs
    validation metrics to survive a later test run, and the final report needs both splits per
    run, so the training document is captured first and restored afterwards.
    """
    path = run_root / "metrics.json"
    return json.loads(path.read_text()) if path.is_file() else None


def write_evaluation_report(
    run_root: Path,
    report: Mapping[str, object],
    *,
    split: str,
    ranking: str,
    training_metrics: Mapping[str, object] | None = None,
) -> Path:
    """Persist one evaluation as ``evaluation-<split>-<ranking>.json``.

    Split-scoped names keep a validation and a test evaluation side by side instead of clobbering
    each other, and restoring ``metrics.json`` keeps that file meaning exactly one thing: this
    run's training record.
    """
    document = dict(report)
    document.update({"split": split, "ranking": ranking})
    path = run_root / f"evaluation-{split}-{ranking}.json"
    atomic_write_json(path, document)
    if training_metrics is not None:
        atomic_write_json(run_root / "metrics.json", dict(training_metrics))
    return path
