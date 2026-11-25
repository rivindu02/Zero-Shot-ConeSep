"""Deterministic retrieval metrics; callers provide the official gallery/subsets."""
from __future__ import annotations
import numpy as np


def recall(scores, gallery_ids, target_ids, reference_ids=None, ks=(1, 5, 10, 50)):
    scores = np.asarray(scores, dtype=float).copy()
    if scores.shape != (len(target_ids), len(gallery_ids)) or not target_ids:
        raise ValueError("Scores must be [nonempty queries, gallery]")
    if len(set(gallery_ids)) != len(gallery_ids) or not np.isfinite(scores).all():
        raise ValueError("Gallery IDs must be unique; scores finite")
    index = {name: i for i, name in enumerate(gallery_ids)}
    if any(t not in index for t in target_ids):
        raise ValueError("A ground-truth target is absent from the gallery")
    if reference_ids is not None:
        if len(reference_ids) != len(target_ids):
            raise ValueError("Reference/query length mismatch")
        for i, ref in enumerate(reference_ids):
            if ref == target_ids[i]:
                raise ValueError("Reference cannot be the annotated target")
            if ref in index:
                scores[i, index[ref]] = -np.inf
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.array([np.flatnonzero(order[i] == index[t])[0] + 1 for i, t in enumerate(target_ids)])
    if any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("Recall cutoffs must be positive integers")
    return {f"R@{k}": float(100 * np.mean(ranks <= k)) for k in ks}


def subset_recall(scores, gallery_ids, target_ids, reference_ids, subsets):
    if len(subsets) != len(target_ids):
        raise ValueError("Missing query subsets")
    values = []
    scores = np.asarray(scores)
    index = {name: i for i, name in enumerate(gallery_ids)}
    for i, subset in enumerate(subsets):
        if any(name not in index for name in subset) or target_ids[i] not in subset:
            raise ValueError("Subset must contain the annotated target and valid gallery IDs")
        values.append(recall(scores[i:i+1, [index[name] for name in subset]], subset,
                             [target_ids[i]], [reference_ids[i]], ks=(1, 2, 3)))
    if not values:
        raise ValueError("No subset queries")
    return {f"Rsub@{k}": float(np.mean([v[f"R@{k}"] for v in values])) for k in (1, 2, 3)}


def retrieval_similarity(queries, targets):
    """Upstream max-over-32-target-query-tokens; no mean pooling substitution."""
    queries, targets = np.asarray(queries), np.asarray(targets)
    if queries.ndim != 2 or targets.ndim != 3 or queries.shape[1] != targets.shape[1]:
        raise ValueError("Expected query [B,D] and target [G,D,Q]")
    return np.einsum("bd,gdq->bgq", queries, targets).max(axis=-1)
