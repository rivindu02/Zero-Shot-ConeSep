"""NumPy diagnostics only. These routines are NOT replacements for ConeSep losses."""
from __future__ import annotations
import numpy as np


def paper_fidelity(similarity, boundary):
    a = np.maximum(np.asarray(similarity) - boundary, 0)
    return a ** 2 * (a - 1)


def upstream_fidelity(diagonal, boundary):
    a = np.maximum(np.asarray(diagonal, dtype=float) - boundary, 0)
    # Preserve the observed division-by-zero behavior for diagnosis.
    with np.errstate(invalid="ignore", divide="ignore"):
        a = a / a.max()
    return -(a ** 2) * (a - 1) * (a + 1)


def upstream_mask(batch: int, noisy: list[int]) -> np.ndarray:
    mask = np.ones((batch, 2 * batch), dtype=bool)
    mask[:, -1] = False
    mask[noisy, noisy] = False
    mask[noisy, -1] = True
    return mask


def paper_mask(batch: int, noisy: list[int]) -> np.ndarray:
    mask = np.ones((batch, 2 * batch), dtype=bool)
    for i in range(batch):
        mask[i, i if i in noisy else i + batch] = False
    return mask


def transport_feasible(mask: np.ndarray, u: np.ndarray, v: np.ndarray, tol=1e-10) -> bool:
    """Exact max-flow test for small diagnostic masks (not a training hot path)."""
    rows, cols = mask.shape
    if u.shape != (rows,) or v.shape != (cols,) or np.any(u < 0) or np.any(v < 0):
        raise ValueError("Invalid marginal dimensions/mass")
    if not np.isclose(u.sum(), v.sum()):
        return False
    n, source, sink = rows + cols + 2, rows + cols, rows + cols + 1
    cap = np.zeros((n, n))
    cap[source, :rows] = u
    cap[rows:rows+cols, sink] = v
    cap[:rows, rows:rows+cols] = mask * u.sum()
    total = 0.
    while True:
        parent = {source: None}
        queue = [source]
        for node in queue:
            for neighbor in np.flatnonzero(cap[node] > tol):
                neighbor = int(neighbor)
                if neighbor not in parent:
                    parent[neighbor] = node
                    queue.append(neighbor)
            if sink in parent:
                break
        if sink not in parent:
            return bool(total >= u.sum() - tol)
        path, node = [], sink
        while node != source:
            previous = parent[node]
            path.append((previous, node))
            node = previous
        delta = min(cap[a, b] for a, b in path)
        for a, b in path:
            cap[a, b] -= delta
            cap[b, a] += delta
        total += delta


def diagnostic_sinkhorn(cost, mask, epsilon=.03, iterations=2000, tol=1e-6):
    """FP32 log-domain reference with convergence/feasibility checks; audit only."""
    cost = np.asarray(cost, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if cost.ndim != 2 or mask.shape != cost.shape or not np.isfinite(cost).all() or epsilon <= 0:
        raise ValueError("Expected finite matrix, matching mask and epsilon > 0")
    rows, cols = cost.shape
    u, v = np.full(rows, 1/rows, dtype=np.float32), np.full(cols, 1/cols, dtype=np.float32)
    if not transport_feasible(mask, u, v, tol=1e-6):
        raise ValueError("Masked transport is infeasible under the requested marginals")
    # Row-constant shifts leave fixed-marginal OT unchanged and avoid losing
    # FP32 resolution on large common cost offsets. This is diagnostic code.
    cost = cost - np.min(np.where(mask, cost, np.inf), axis=1, keepdims=True)
    kernel = np.where(mask, -cost / epsilon, -np.inf)
    def lse(x, axis):
        maximum = np.max(x, axis=axis, keepdims=True)
        return np.squeeze(maximum + np.log(np.exp(x-maximum).sum(axis=axis, keepdims=True)), axis=axis)
    a, b = np.zeros(rows, dtype=np.float32), np.zeros(cols, dtype=np.float32)
    for _ in range(iterations):
        a = np.log(u) - lse(kernel + b[None, :], axis=1)
        b = np.log(v) - lse(kernel + a[:, None], axis=0)
        plan = np.exp(kernel + a[:, None] + b[None, :])
        if max(np.abs(plan.sum(1)-u).max(), np.abs(plan.sum(0)-v).max()) < tol:
            return plan
    raise RuntimeError("Diagnostic Sinkhorn did not converge; no unverified plan returned")


def mixed_labels(plan, hard, gamma=.7):
    """Row-normalized interpretation of Eq. 11 for diagnosis, not upstream mode."""
    plan, hard = np.asarray(plan), np.asarray(hard)
    if plan.shape != hard.shape or not 0 <= gamma <= 1 or not np.isfinite(plan).all() or not np.isfinite(hard).all():
        raise ValueError("Invalid label inputs")
    if np.any(plan < 0) or np.any(hard < 0) or np.any(plan.sum(1) <= 0) or np.any(hard.sum(1) <= 0):
        raise ValueError("Rows must have positive nonnegative mass")
    return gamma * plan / plan.sum(1, keepdims=True) + (1-gamma) * hard / hard.sum(1, keepdims=True)
