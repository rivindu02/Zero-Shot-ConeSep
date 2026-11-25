# Implementation plan and acceptance criteria

## Phase 0: source audit (substantial audit complete; checkout/config gates open)

Deliverables: this plan, paper/code analysis, protocol, issues, AGENTS.md,
provenance lock and audit snapshots. Core model and root pipelines inspected.
Remaining: full clone, full license and general initialization chain verification,
dependency resolution in the actual Colab runtime, real archive inspection.

```bash
python scripts/fetch_upstream.py --name ConeSep
python scripts/audit_upstream.py
python scripts/environment.py
python scripts/math_audit.py
```

Do not call the snapshot a complete upstream checkout. Never report unknown
commits or counts as verified. The fetch tool pins ConeSep and records all others.

## Phase 1: faithful reference (prepared, not reproduced)

Keep upstream unchanged. In isolated CUDA reference environment, resolve the
historical dependency stack, inspect YAML/base loader/EVA/BERT asset provenance
and sizes, run strict-key model smoke and both warm-up/BTU backward passes.
Check actual frozen parameters and tensor shapes, checkpoint keys and evaluator
output. Preserve failures in results. A full training run is unnecessary now.

```bash
python scripts/upstream_model_smoke.py --help
# After reviewing multi-GB downloads and all initialization sources:
python scripts/upstream_model_smoke.py --allow-large-downloads
python scripts/reproduce.py --config configs/reproduction/fashioniq.json --dataset-root /path/to/FashionIQ
```

The first smoke run may reject negative_tokens/temp key differences. Inspect the
report; allow only demonstrated intentional differences, with provenance. It
must not silently ignore arbitrary missing/unexpected parameters. CPU utility
tests do not establish model reproduction.

For the user's primary free-TPU route, first run notebook00's native arithmetic
probe. Next inspect all CUDA assumptions in the full clone. Create a distinct,
reviewable device-compatibility patch, preserve source and mathematical behavior,
then compare warm-up/BTU losses/gradients on the same seeded tensors and supported
precision. Resolve old transformers/timm APIs minimally. Do not replace BLIP-2
with a newer backbone to obtain TPU compatibility. Where behavior is undefined
(NaN/infeasible transport), stop and document a corrected experiment proposal.

## Phase 2: external data (implemented utilities; real-data validation blocked)

Download annotations and image archive manually from verified upstream links
after inspecting sizes/terms. Record file hashes and actual counts. Run:

```bash
python scripts/data.py inspect --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined
python scripts/data.py prepare --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined --images /path/images --output results/source --seed 42
python scripts/data.py visualize --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined --images /path/images
```

Prepare fails on missing/corrupt images; no silent skipping. Exact decoded pixel
duplicates are tied in components. Use `screen_contamination.py --help` for
image-only target screening; confirmed exclusions must precede frozen splits.
The letterbox transform is an explicit optional alternative; faithful reproduction
uses upstream targetpad. Compare preprocessing fairly across E3/E4.

## Phase 3: source-only training (candidate implemented; real TPU validation pending)

After real-model gates pass, reuse the model without importing upstream training
datasets/evaluation. Build a separate source-only loop: assert manifest roles,
set epoch warm-up, process external captions, compute unchanged upstream losses,
FP32 numeric checks, source-only validation, atomic latest/periodic/best state
dicts and epoch-boundary resume. Implement native TPU RNG state and reload parity
before resuming experiments. Add one-core smoke before distributed support.
Use physical batches >=2. Introduce optional controlled corruption from the
recorded source manifest. Small/medium/full JSON files are **plans, not working
training configs** until this loop exists. No no-op training script is supplied.

## Phase 4: independent target evaluation (candidate implemented; real benchmark validation pending)

Implement official FashionIQ/CIRR validation and CIRR test1 adapters, batch frozen
inference, cache gallery features keyed by model/preprocessing/gallery hashes,
and independently verify max-token retrieval/reference exclusion/subset ranks.
Export per-category/overall FIQ metrics, CIRR global/subset/combined metrics,
JSON/CSV and test-server submissions. Load the same source-selected checkpoint.
`evaluate_scores.py` only evaluates already-generated scores; it is not an
end-to-end benchmark evaluator.

## Phase 5: experiments (planned)

E1/E2 supervised references, E3 matched BLIP-2 CIR baseline, E4 full ConeSep.
Define and review E3 objective and corrected variants explicitly. Initially
source natural noise only and 20% controlled injection. Expand to 50/80% and
multiple seeds if resources permit. Log real runtime/HBM/trainable counts and
all source/target metrics. Never optimize on target performance.

## Test progression

`PYTHONPATH=src python -m unittest discover -s tests -v` runs CPU data, mathematical,
metric, atomic-write, source/protocol and notebook tests. Torch-dependent tests
skip explicitly if unavailable; rerun those on a compatible CPU/Colab host.
Next add actual model feature shape/loss/backprop and checkpoint key tests,
TPU parity/RNG resume tests, then official evaluator fixtures. Synthetic tests
never substitute for dataset or model results.

## Workflow implementation update

The Phase3/4 paragraphs above record the original acceptance plan. The loop,
source validation, native RNG/save-reload probes, benchmark metadata adapters,
feature cache and submission exporter are now implemented; see
`docs/TRAINING_EVALUATION.md`. Notebooks04/05 use staged preflight/execute
controls and embed maintained code to prevent stale Drive helper copies.
Only the E4 FP32 single-device candidate is implemented; E3 matched-baseline
objective and full experimental comparisons remain future work.
Hardware model/optimizer/checkpoint and official benchmark parity remain gates.
