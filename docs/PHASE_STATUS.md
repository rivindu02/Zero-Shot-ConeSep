# Phase report — 2026-11-25

This report distinguishes implemented local utilities from accelerator/model
verification. No expensive training or large dataset/weight download occurred.

## Phase 0 — substantial audit delivered; external verification gates remain

Files: `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE` (license
status, not a newly assigned license), `.gitignore`, project/dependency metadata;
`docs/PAPER_ANALYSIS.md`, `CODEBASE_ANALYSIS.md`, `IMPLEMENTATION_PLAN.md`,
`EXPERIMENT_PROTOCOL.md`, `KNOWN_ISSUES.md`, `TPU_COLAB.md`, `upstream_lock.json`;
six source snapshots; `scripts/fetch_upstream.py`, `audit_upstream.py`,
`environment.py`, `math_audit.py`; notebook00 and initial directory structure.

Verified: supplied PDF read, official repository redirect and observed commit,
complete core/root-pipeline browser snapshots, observed LAION loader schemas,
official supervised-weight provenance, current official TPU platform guidance,
and several mathematical discrepancies. Static snapshot parsing passed.

Decisions: preserve algorithms/source; use explicit mathematical diagnostics,
pin and later compare snapshots; detect native TorchTPU before legacy XLA; do
not use target-trained checkpoint initialization or unverified dependency locks.

Open: full clone/license retrieval, ConeSep-specific pretrain YAML/base loader
and complete initialization assets, other upstream hashes, live dependency
resolution. Terminal failed DNS; browser allowed source inspection only.

Next commands in a network-enabled Colab/server:

```bash
python scripts/fetch_upstream.py --name ConeSep
python scripts/fetch_upstream.py --name ZS-CIR
python scripts/fetch_upstream.py --name LAVIS
python scripts/audit_upstream.py
```

## Phase 1 — reproduction preparation delivered, model execution blocked

Files: `configs/reproduction/{fashioniq,cirr}.json`,
`requirements-upstream-reference.txt`, `scripts/upstream_model_smoke.py`,
`scripts/reproduce.py`, `src/zsconesep/io.py`, notebooks02/03, torch-dependent
tests and source/TPU audit documentation.

Decisions: separate unchanged CUDA reference from TPU port; strict checkpoint
key/shape audit; actual frozen/trainable inventory emitted on real initialization;
test both warm-up/BTU; no automatic downloads; CPU/CUDA state dictionaries with
atomic epoch-boundary resume; explicitly reject unsupported TPU checkpointing.

Verified locally: atomic previous-file preservation under simulated write
interruption; source snapshot syntax; notebook code syntax. **Not verified**:
dependency installation, real model initialization, actual model forward/loss/
backward, real checkpoint loading, evaluator parity, TPU fit/parity or model
resumption. Three torch-specific unit tests skipped because torch is absent.

Next: run notebook00 TPU arithmetic probe; resolve live compatibility and all
initialization provenance; use notebook02's opt-in real model smoke on a validated
CUDA reference. A passing native arithmetic probe is not real ConeSep TPU support.

## Phase 2 — external data utilities delivered, real data audit blocked

Files: `src/zsconesep/data.py`, `contamination.py`, `scripts/data.py`,
`screen_contamination.py`, notebook01 and data tests. Schema-specific image
adapter returns upstream-compatible sample names without importing target data.

Decisions: strict schema/path/decode validation, seven-digit PNG paths, exact
pixel identities tied into image components, fail on giant component or
missing/corrupt images, optional corruption after splitting with donor/mask
records, image-only contamination review, explicit optional letterbox transform.

Verified: three schemas, image conversion/decode failures, unsafe paths,
duplicate fingerprints, image-disjoint deterministic components, alias grouping,
reproducible corruption, role/provenance guard, and full prepare CLI using
explicitly synthetic unit-test images. **Not verified**: real archive access,
sample counts, real completeness/contamination, actual data licenses.

Next commands after manually acquiring and reviewing real asset sizes/terms:

```bash
python scripts/data.py inspect --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined
python scripts/data.py prepare --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined --images /path/images --output results/source --seed 42
```

## Initial later-phase preparation (superseded below)

Proposed small/medium/full and experiment-matrix configs are labelled unimplemented
plans. No source-only training loop exists yet. Notebook04 documents readiness
and pending work; it does not run fake training. CPU similarity/Recall/subset
metrics and precomputed-score JSON/CSV CLI are implemented and tested, but full
target inference/caching/submission loaders remain pending. Notebook05 explicitly
documents this distinction.

## Initial local validation result

```text
PYTHONPATH=src python3 -m unittest discover -s tests -v
Ran 29 tests: 26 passed, 3 skipped (PyTorch not installed), 0 failures.
```

Tests include numerical fidelity range/pathologies, infeasible masks, FP32
log-domain transport constraints and large-offset stability, soft-label row
normalization, tensor shape contracts via NumPy, retrieval/reference exclusion,
subset ranks, actual JSON/CSV CLI export, atomic-write failure preservation,
source guards and notebook Python syntax. Tensor/prompt autograd and checkpoint
resume tests are defined but not executed on this host. Real BLIP-2 feature
dimensions/gradients are still a separate model acceptance gate.

`python3 -m compileall -q src scripts tests` passed.
`environment.py`, `audit_upstream.py` and `math_audit.py` produce actual local
JSON reports under ignored `results/`. A JSON NumPy-bool serialization failure
found in the first CLI check was fixed and covered by a CLI regression test.
The suite was rerun successfully after the change.

Original PDF SHA256:
`93a10b1ae848cddb495227acec056d21f6b0f130d1686fee16a205e2d55f040a`.
File remains `paper.pdf`, 11,254,791 bytes. No datasets, checkpoints or secrets
were committed; no Git commit/push or publication was performed.


## Notebook04/05 implementation update — 2026-11-25

Implemented source-only E4 training/preflight, full source-val retrieval,
AdamW/constant LR, native RNG replay and small optimizer reload probes,
epoch-boundary latest/periodic resume and immutable source-best generations.
Notebook05 implements frozen source-checkpoint inference, official FashionIQ
and CIRR metadata adapters, content-keyed gallery caches, metric JSON/CSV and
CIRR test1 submission export. Notebook01 gained image-only screening/review and
exclusion/re-split stages. Notebook03's audited initializer is shared by these
workflows; upstream source and loss equations remain untouched.

Notebooks embed maintained helper code/configs with hash checks for remote
Drive synchronization. Earlier successful notebook01/03 outputs were preserved.
No model/dataset was downloaded, trained or evaluated on this local host.

Validation actually executed locally:

```
PYTHONPATH=src python3 -m unittest discover -s tests
Ran 51 tests: 47 passed, 4 skipped (torch unavailable), 0 failures.
python3 -m compileall -q src scripts tests
# passed, along with all three new CLI --help entrypoints
```

Fixtures test full gallery inclusion, caption correction/concatenation,
CIRR split isolation/subsets/query IDs, path traversal, frozen-checkpoint guards,
source-only training preflight, explicit contamination review/re-splitting,
reference exclusion/stable ranking, aggregation, server JSON schema and notebook
embedded-code parity. The end-to-end evaluator metadata preflight runs without
any model/checkpoint/torch. CPU checkpoint replay is defined but skipped here.
No fixture metric is a research result.

Still pending: live real-model TPU smoke, CUDA numerical parity, model memory/
throughput, real ConeSep optimizer/checkpoint replay, actual contamination review,
complete benchmark assets and official evaluator parity. E3 baseline and full
experimental comparisons remain separate work. Notebook04/05 are implemented
candidates, not proof that those acceptance gates have passed.

Next runnable action while waiting for TPU: updated notebook04 cells 2–4 with
`STAGE = "preflight"`. Training remains gated on notebook03 real-model smoke
and notebook01's reviewed image-only screening. See `TRAINING_EVALUATION.md`.


## entc CUDA environment verification — 2026-11-25

Connected to elgin as ravindu through `ssh entc`. Created a dedicated Python3.10
environment and project copy on the larger secondary volume, exposed through
`~/ZeroShotConeSep`; existing environments/jobs were left alone. Installed the
PyTorch2.1.2 CUDA12.1 reference-family stack and vendored the pinned ConeSep source.
Physical GPU2 was used for a small arithmetic/autograd/AdamW diagnostic.

Actual server results: CUDA probe passed, original ConeSep import passed with
Transformers4.25.1, upstream train CLI help passed, all **51 project tests passed
with zero skips**, and pip check reported no broken requirements. The Decord
publisher wheel had inconsistent metadata; a documented metadata-only rebuild
verified publisher archive SHA and unchanged code/binary bytes. Video decoding
also passed. No model/data weights were downloaded or training started.

The current source-only model runner is still a native-TPU candidate; a CUDA
execution path and transfer of the Drive assets are the next tasks. Environment
checks do not establish model initialization, NBL/BTU gradients or benchmark
results. Full details and exact environment paths: `docs/SERVER_ENTC.md`.


## Shared Drive assets transferred — 2026-11-25

Transferred the public project root's selected metadata, general BLIP-2/EVA
checkpoints and dataset archive to entc, resolving its dataset shortcut to the
public original. Both checkpoint hashes match saved Colab provenance. Extracted
54,693 PNGs and verified SHA256 for all 54,656 unique retained source images
against the original strict-decode integrity audit; 24 corrupt archive images
remain excluded by the saved manifests.

Recovered an overwritten cleaned annotation file from the corruption audit,
matching the exact frozen annotation hash and all canonical split entries.
There are 31,974 retained triplets, split 28,777/3,197; original manifest bytes
and raw Drive metadata are preserved. The missing general BERT assets were
fetched at the previously audited immutable publisher revision (420.73 MiB).

All transfer/extraction/BERT stages exited zero. Added recovery/checksum
regressions: **all 54 tests passed on entc**, zero skips. Locally: 50 passed,
4 torch-dependent skips. Source contamination screening, a CUDA runner path
and actual real-model NBL/BTU smoke remain pending. Full paths and hash records
are documented in `docs/SERVER_ENTC.md`. No training was launched.


## TPU EVA checkpoint-audit correction — 2026-11-25

The live Colab smoke failed before TPU model execution: the audit rejected
17 checkpoint-only EVA tensors. The saved report shows 511 matched tensors,
zero missing tensors and zero shared-key shape mismatches. Pinned upstream
constructs 39 EVA blocks with no final norm/head; its checkpoint includes
`blocks.39.*` (13 tensors), `norm.*` and `head.*` (four tensors).

The original loader already uses strict=False for this exact difference.
`approved_eva_unused_keys` now recognizes only the observed 39-block/1408-wide
layout, all 511 required shapes and exactly those 17 extra shapes. The checkpoint
and upstream architecture remain unchanged. Unknown keys, missing parameters,
changed shapes or another model class are rejected. Every approval is recorded
in checkpoint_loads; error messages now include the first failing key names.

Added an actual layout fixture from the Colab report and five regression tests.
Local suite: **59 tests, 55 passed, four torch-dependent skips**. Regenerated
embedded notebook03 and dependent workflow bundles. Notebook03's final cell
now defaults to smoke for the user's already-fetched BERT assets.
Next action: reopen updated notebook03 and rerun its final smoke cell only.
Real initialization/NBL/BTU execution remains pending on the user's TPU.
