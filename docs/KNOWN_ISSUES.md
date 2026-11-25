# Known issues and execution gates

| ID | Finding / consequence | Resolution or next verification |
|---|---|---|
| ENV1 | Terminal cannot resolve GitHub; no complete upstream clone | Run fetch script in Colab; preserve returned commit/notice files |
| ENV2 | Local Python3.14 lacks torch; historical upstream stack incompatible | CPU NumPy tests now; inspect real Colab runtime before dependency resolution |
| INIT1 | ConeSep pretrain YAML/base loader not retrieved | Inspect cloned YAML, every loader and all checkpoint URLs before initialization |
| INIT2 | General pretrained key differences unknown | Smoke hook records/fails incompatibilities; inspect keys before any allowlist |
| INIT3 | Official ConeSep weights are target-trained | Use only supervised reference, never zero-shot initialization |
| LIC1 | Full root license/dataset terms not downloaded | Preserve fetched licenses; verify terms before redistribution |
| DATA1 | Real LAION annotation/image archives unavailable locally | Inspect actual count/schema and integrity on user-provided download |
| DATA2 | Large/connected source components may prevent useful split | Report sizes; do not silently switch to leaky row-level splitting |
| DATA3 | Near-duplicate screen is heuristic and not yet run on real images | Review dHash candidates, record confirmed exclusions, regenerate split |
| M1 | Eq3 vs code polynomial and fraction/threshold disagree | See paper analysis; preserve upstream, propose separate corrected variant only after review |
| M2 | All boundary-clamped fidelities zero -> NaN division | Add separate diagnostic, not silent nan_to_num replacement |
| M3 | Query-oriented tensor broadcast isn't a paired cosine | Real tensor audit required before port/correction |
| M4 | Target sigmoid input/normalization differs from Eq6 | Separate faithful upstream and paper-intended experiments |
| M5 | BTU cost semantics/mask differ from Eq9 and own-anchor design | Explicit discrepancy report; do not change mask under same experiment ID |
| M6 | No noisy-selected rows makes final negative column infeasible | Detect feasibility; report failure rather than return invalid OT |
| M7 | Mixed labels receive extra softmax, reintroducing blocked mass | Preserve in reference; corrected supervision requires separate name |
| M8 | FP16 OT/dual stopping may not satisfy marginals | FP32 diagnostic and residual tests; real accelerator validation pending |
| M9 | Bare squeeze can break B=1 | Use B>=2 for reference smoke, test shape behavior |
| TRAIN1 | Upstream CLI weights untyped, epochs/defaults differ from paper | Config records actual defaults; do not pass numeric overrides as strings |
| TRAIN2 | Target validation is intertwined with upstream trainer/datasets | Never call upstream train.py for zero-shot; build source-only loop in Phase3 |
| TRAIN3 | Model-object pickles cannot resume optimizer/RNG | New helper supports CPU/CUDA epoch-boundary states; tests skip if torch absent |
| TPU1 | Hardcoded CUDA + CUDA AMP + fp16 EVA | Device-only port remains pending; arithmetic probe is not ConeSep compatibility |
| TPU2 | Current native backend differs from legacy XLA | Detect actual torch_tpu/torch_xla/runtime; don't blindly install mismatched packages |
| TPU3 | Per-core HBM/throughput unknown; multi-core batches differ | Measure actual allocation and physical batch; no full-run promise |
| TPU4 | TPU RNG/optimizer resume not verified | Current helper rejects TPU saves instead of omitting RNG silently |
| EVAL1 | Full benchmark loaders/cache/submission exporter not implemented here | Reuse audited retrieval, independently test official gallery/subset metadata in Phase4 |

No experimental score, real-model throughput, TPU compatibility or installation
success has been claimed. See `docs/PHASE_STATUS.md` for actual test results.

## Current workflow update

TRAIN2/EVAL1 now have implemented candidates: `train_source.py`,
`evaluate_model.py`, `zsconesep.runtime` and `zsconesep.benchmarks`.
TPU1 has the explicit FP32/device compatibility port from notebook03;
TPU4 now has native RNG capture and runtime replay/AdamW reload probes.
These changes do not establish model execution, CUDA parity or real-model resume.
The older tables describe original audit findings, not current implementation
absence. Contamination review and the real-model TPU smoke still gate training.
No original mathematical pathology has been corrected under the same run ID.

## ENTC CUDA path

Explicit `cuda_*` configurations route source training, validation, inference,
RNG replay and epoch checkpoints through CUDA on the reference torch2.1.2 /
Transformers4.25.1 environment. CUDA smoke reports are separate from TPU smoke
reports; neither can authorize the other backend. Original CUDA loss methods
remain unchanged (including the original robust mask dtype). FP32 vision and
disabled retrieval autocast are explicitly recorded, not claimed AMP parity.
Contamination review still gates training; benchmark images are not yet staged.

## Matched E3/E4 comparison

The prior E3 implementation gap is addressed by `zsconesep.baseline` and the
separate `train_comparison.py`/`evaluate_comparison.py` path. Real E3 CUDA
backward and positive-path parity passed. The supplied FashionIQ validation
data passed the pinned-official metadata and strict-decode audit. Source near
candidates were conservatively excluded and both methods share the frozen
LAION split. This is an explicit FashionIQ-val scope; it does not resolve CIRR
screening or foundation-pretraining contamination. Target results/full-data
performance are still pending. Active legacy pilot code/provenance is retained.
