"""Reproduce paper/code pathologies using synthetic arrays, not benchmark data."""
import json
import numpy as np
from _bootstrap import ROOT
from zsconesep.audit_math import (paper_fidelity, upstream_fidelity, upstream_mask,
                                  paper_mask, transport_feasible, diagnostic_sinkhorn)
from zsconesep.io import write_json

batch = 4
u, v = np.full(batch, 1/batch), np.full(2*batch, 1/(2*batch))
mask = paper_mask(batch, [1, 3])
plan = diagnostic_sinkhorn(np.zeros(mask.shape), mask)
report = {"synthetic_diagnostic_only": True,
          "paper_fidelity_at_half": float(paper_fidelity(.5, 0)),
          "upstream_fidelity_at_normalized_max": float(upstream_fidelity([.5, 1.], 0)[1]),
          "upstream_fidelity_all_below_boundary_is_finite": bool(np.isfinite(upstream_fidelity([.1, .2], .3)).all()),
          "upstream_fidelity_upper_bound": .25,
          "upstream_zero_selected_noisy_mask_feasible": transport_feasible(upstream_mask(batch, []), u, v),
          "paper_mask_example_feasible": transport_feasible(mask, u, v),
          "diagnostic_sinkhorn_row_residual": float(np.abs(plan.sum(1)-u).max()),
          "broadcast_query_loss_shape": list(np.broadcast_shapes((batch,1,1,256), (batch,256))),
          "corrected_training_implementation": False}
write_json(ROOT / "results/math_audit.json", report)
print(json.dumps(report, indent=2))
