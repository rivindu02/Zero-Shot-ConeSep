# Preregistered experiment protocol

Status: proposed protocol; no experiments or benchmark results yet.

## Separation

Source: LAION-CIR-Combined primary; Template and LLM secondary. No extra injected
noise initially. Keep all image-connected triplets and exact pixel duplicates
within the same source split. Persist seed, annotation hashes, original IDs,
component allocation, realized counts and train/val manifests. Fail rather than
silently fall back when only one giant component exists. Assess split imbalance
without target metrics. Freeze the split before training.

Source validation alone selects hyperparameters, thresholds, epochs/checkpoints
and early stopping. Use deterministic source retrieval R@10 on the source-val
gallery as the proposed selection metric; construct a unique gallery from its
images and exclude the reference. The source validation runner is implemented in `zsconesep.runtime`; real-model
validation is pending. Training never calls a target evaluator.

FashionIQ/CIRR are downstream evaluation only, with no gradients, threshold
calibration, target-driven generation, tuning or checkpoint choice. Freeze one
source-selected checkpoint and record its SHA256 before either target evaluation.
Reusing the same source checkpoint for both is mandatory. Category overlap is
permitted: this is benchmark-level zero-shot, not class-disjoint learning.
Manifest guards detect named target datasets/roles; they cannot prove that a
mislabelled dataset is clean. Verify content provenance separately.

## Contamination

Before training, screen source images against benchmark images using byte and
decoded RGB hashes, then dHash candidates and manual confirmation. Exclude
confirmed contaminated source examples, regenerate components/splits and freeze
the exclusion report. This is image-only screening; target captions/relevance
labels must not inform training. dHash misses crops and semantic duplicates and
has false positives; record threshold and all review decisions. No claim can be
made about inaccessible foundation-model pretraining sets.

## Experimental matrix

| ID | Initialization | Training | Selection | Evaluation |
|---|---|---|---|---|
| E1 | General BLIP-2 | Supervised FashionIQ | FashionIQ validation | FashionIQ official protocol |
| E2 | General BLIP-2 | Supervised CIRR | CIRR validation | CIRR val and separately official test submission |
| E3 | General BLIP-2, same hash as E4 | LAION, matched plain contrastive CIR | Source validation | Both targets with same source checkpoint |
| E4 | General BLIP-2 | LAION, full ConeSep | Source validation | Both targets with same source checkpoint |

E1/E2 are supervised references and can use target validation. Their paths,
metadata and results must remain separate from E3/E4. E3 requires an explicitly
defined baseline objective and the same trainable backbone/projections as E4;
it is not implemented by zeroing weights while leaving arbitrary loss branches
active. No architecture replacement or TransAgg component is permitted.

Injected noise grid 0/.2/.5/.8, prioritize 0/.2. Report natural pseudo-triplet
noise separately. The preparation utility records nominal selected rows and
actually changed rows because a shuffle can be identity. Neither measures the
unknown true semantic noise rate. Match data, seeds, physical batch size,
initialization and training budget for E3/E4. Accumulation changes optimizer
frequency but does not expand contrastive/OT candidate sets. Three seeds are
proposed for final comparisons when feasible; initial smoke seed42.

## Target metrics

FashionIQ validation: dress/shirt/toptee R@10 and R@50, mean across the three
categories for each cutoff, then mean of those two averages. Preserve the full
official category gallery, both relative captions and reference exclusion.
CIRR validation: R@1/5/10/50; subset R@1/2/3 using official group membership;
combined `(R@5+Rsub@1)/2`. Test1 must export official rank-list JSON and use the
evaluation server; do not compute labelled validation metrics on test1. Independent metadata adapters, inference/cache and submission export are now
implemented. Fixture checks pass; real benchmark/model parity remains pending.

## Required artifacts

Record upstream commit; config; dependency freeze; GPU/TPU model and per-core
memory; package versions; checkpoint source/hash/provenance; missing/unexpected
keys and shapes; frozen/trainable parameter inventory; exact source manifests;
noise masks; physical/per-device batch; accumulation; precision; steps; epochs;
wall time; peak VRAM/HBM; source selection trajectory; selected checkpoint hash;
target JSON/CSV. Report failures and seeds, not just the best target score.

## Persistence

Use Drive for immutable archives, manifests, logs, periodic/latest and
source-best checkpoints. Stage verified datasets once to `/content` to reduce
Drive I/O; check hashes or a completion marker before reusing. Keep original
archives. Atomic checkpoint writes protect the previous checkpoint until rename;
Drive FUSE offers weaker durability than a local filesystem, so keep multiple
generations and validate loads after copying. Current CPU/CUDA resume helper
supports **completed-epoch** boundaries, not exact mid-epoch replay. Interrupted
epochs restart from the previous completed epoch. The native candidate captures backend RNG and exercises a device replay/AdamW
reload probe before training. Real ConeSep resume still needs hardware validation.

## FashionIQ-validation matched comparison, scope v1

The user requested two LAION-only models and use of the validated existing
FashionIQ evaluation copy on ENTC. The separately named protocol
`external_source_zero_shot_fashioniq_val_v1` implements E3 plain symmetric
contrastive BLIP-2 CIR versus unchanged E4 ConeSep. It retains general-only
initialization, source-only model selection and matched data/budget/precision.
It does not claim that the original two-target screening protocol is complete.

All radius4 image-hash near candidates are conservatively excluded before
source splitting, without asserting that candidates are confirmed duplicates.
No target captions or relevance labels form source training data. Scope is
FashionIQ val only; CIRR and foundation pretraining contamination remain
unverified. Each model freezes one source-selected checkpoint before target
evaluation. See `COMPARISON_ZERO_SHOT.md` for objective, counts, tests, commands
and limitations. The prior unscreened development checkpoint cannot enter this
paired comparison. The user selected128 rows/four epochs per model first.
