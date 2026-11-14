from __future__ import annotations

import torch  # pyright: ignore[reportMissingImports]
from torch import nn  # pyright: ignore[reportMissingImports]


class ComplexDecoder(nn.Module):
    """Directed ComplEx scoring over encoder states and arbitrary relation IDs."""

    def __init__(self, dimension: int, relations: int) -> None:
        super().__init__()
        if dimension < 2 or relations < 1:
            raise ValueError("decoder dimensions/relations must be positive")
        self.projection = nn.Linear(dimension, 2 * dimension)
        self.relations = nn.Embedding(2 * relations, 2 * dimension)
        self.context_projection = nn.Linear(dimension, dimension, bias=False)
        nn.init.xavier_uniform_(self.relations.weight)
        nn.init.zeros_(self.context_projection.weight)

    def complex_states(self, nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(nodes)
        return projected[..., : projected.shape[-1] // 2], projected[..., projected.shape[-1] // 2 :]

    def score(
        self,
        subjects: torch.Tensor,
        relations: torch.Tensor,
        objects: torch.Tensor,
        contexts: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score global triples or triples conditioned on shared family hidden states.

        The zero-initialized context projection preserves the global model at initialization.
        Only qualifier-bearing positives and their matched negatives update it during training.
        """
        if relations.dtype != torch.long:
            raise ValueError("relation IDs must be int64 tensors")
        if (contexts is None) != (context_mask is None):
            raise ValueError("context states and context mask must be supplied together")
        if contexts is not None:
            assert context_mask is not None
            if contexts.shape != objects.shape or context_mask.shape != relations.shape:
                raise ValueError("family context states and mask must align with scored triples")
            if context_mask.dtype != torch.bool:
                raise ValueError("family context mask must be boolean")
            objects = objects + self.context_projection(contexts) * context_mask.unsqueeze(-1).to(objects.dtype)
        subject_real, subject_imaginary = self.complex_states(subjects)
        object_real, object_imaginary = self.complex_states(objects)
        relation_real, relation_imaginary = self.relations(relations).chunk(2, dim=-1)
        return (subject_real * relation_real - subject_imaginary * relation_imaginary).mul(object_real).sum(-1) + (
            subject_real * relation_imaginary + subject_imaginary * relation_real
        ).mul(object_imaginary).sum(-1)
