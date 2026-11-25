# Matched LAION-only ConeSep comparison on ENTC

The user requested two zero-shot models and evaluation using the existing
FashionIQ copy in `/home/ravindu/rashmika/ConeSep_Server/data/fashioniq`.
This implementation is separate from the prior unscreened development pilot.
No FashionIQ/CIRR supervised checkpoint initializes either comparison model.

## Dataset verification

The local `external/fashion-iq` reference has origin
`https://github.com/XiaoxiaoGuo/fashion-iq.git`, pinned at
`f71b16c3b09ef03b02c0fed160fa072fb3b8aa16`. The six validation caption/split
JSONs are semantically equal to that checkout. Every validation gallery image
strictly decoded and was fingerprinted: 15,415 unique images.

| Category | Full validation gallery | Validation queries |
|---|---:|---:|
| dress | 3,817 | 2,017 |
| shirt | 6,346 | 2,038 |
| toptee | 5,373 | 1,961 |

The copy has 40,151 image files in its flat image directory. Only complete
validation galleries were audited; these counts do not establish full official
train/test image coverage. The three caption-correction dictionaries are hashed,
used identically for evaluation only, and are not represented as official
FashionIQ labels. All six uncorrected val caption/split files match the official
reference. The official repository README identifies CDLA licensing without a
specific agreement/version in that statement; a full image-rights/license audit
is not established by the local decode/hash checks.

Audit artifacts on the server:
`environment_audit/fashioniq/fashioniq-audit.json` and
`environment_audit/fashioniq/fashioniq-image-fingerprints.json`.
The latter contains image fingerprints without target captions/relevance labels.

## Zero-shot scope and image-only screening

Both new comparison models train and select checkpoints using LAION-CIR-Combined
only. FashionIQ captions/labels never enter training, source validation, stopping,
hyperparameter selection or checkpoint selection. Evaluation is explicitly
**FashionIQ validation zero-shot**, not an official test score, CIRR result, or
certification that foundation pretraining excluded benchmark images.

The screen reverified every retained LAION image against its cached strict-decode
SHA256 before reusing pixel/dHash fingerprints. It found zero exact-byte or
exact-RGB matches and 14,549 radius-4 near-candidate pairs involving 1,127 source
images. All candidates were conservatively excluded, removing 1,232 triplets.
Near candidates are not asserted to be confirmed semantic duplicates. This fixed
policy was applied before either target score. Source image-connected/pixel-alias
components were then split again with seed 42:

- Source training: 27,668 triplets.
- Source validation: 3,074 triplets.
- Original manifests and archive corruption exclusions remain preserved.
- Shared frozen split: `manifests/fashioniq-val-screened-seed 42`.

Only the supplied FashionIQ validation galleries were screened. dHash can miss
crops and semantic duplicates and can flag unrelated images. CIRR/full-FashionIQ
screening and foundation-pretraining contamination remain unverified. This is
recorded as a separate scope-v1 protocol, not a claim that the original two-target
protocol's screening gates have been completed.

Three of the original unscreened pilot's first 128 rows were conservative near
candidates. Its checkpoint is a development artifact and cannot enter this paired
evaluation. Both comparison models start fresh from the audited general weights.

## Models and objective

Both use the original pinned BLIP-2/EVA/Q-Former construction, general BLIP-2 and
EVA checkpoint bytes, publisher-pinned general BERT, query tokens and projection
heads. Both freeze EVA, use FP32, upstream TargetPad1.25/224 and caption eval
preprocessing, and retrieve by max similarity over 32 gallery query tokens.
No alternative backbone or new neural module is introduced. Upstream is unchanged.

**E3 baseline:** differentiable positive composed-query and target-image paths
from BLIP-2, with `logits[b,g] = max_q dot(query[b], target[g,q]) / 0.07` and
`(CE(logits, diagonal) + CE(logits.T, diagonal))/2`. It uses ordinary physical
in-batch negatives. There is no GFQ, Gaussian detection, learned-negative prompt
forward, NBL objective, robust InfoNCE, OT or BTU. The upstream negative-token
parameter remains only for a shared checkpoint format, is frozen, and is not
used by the baseline forward/optimizer. No ConeSep forward is called by E3.

**E4 ConeSep:** unchanged upstream full losses and selection, including GFQ,
negative prompts, original robust objective, two NBL warm-up epochs and BTU.
All paper/code discrepancies in PAPER_ANALYSIS remain explicit and uncorrected.

Parameters marked trainable: E3 186,705,469; E4 186,730,045. The difference is
24,576 negative-prompt parameters. The positive backbone/projections are matched.
The original unused ITM head remains in both upstream model state layouts.

Controls shared by the two models: initialization bytes, source manifests and
image hashes, seed 42, physical/per-device batch 2, contrastive candidates 2,
accumulation 1, workers 0, AdamW lr1e-5/betas(.9,.98)/eps1e-7/decay.05, constant LR,
number of examples/updates/epochs, deterministic preprocessing, full source
validation and best source R@10 selection. E3 uses plain CE from epoch 0; E4's
first two epochs use its original NBL warm-up. Training loss values from different
objectives should not be compared as retrieval accuracy.

## Execution and storage

The user selected **pilot first**: 128 source-training triplets x 4 epochs per model,
64 updates/epoch,256 planned updates/model; all 3,074 source-val triplets are used.
This is an engineering comparison, not a reliable estimate of full-data research
performance. Budget roughly 2–4 hours for sequential training plus evaluation,
subject to measured runtime/shared GPU load, and 16–20 GiB for checkpoints/caches.
No asset downloads are needed. The full preset is explicitly separate: 27,668
training triplets x 20 epochs per model and 276,680 updates/model, likely multiple
days for the pair. No full run is automatically launched.

```bash
source ~/ZeroShotConeSep/project/scripts/activate_entc.sh
# These download nothing and start no training:
bash scripts/run_entc_comparison.sh preflight baseline 1 pilot
bash scripts/run_entc_comparison.sh preflight conesep 1 pilot
bash scripts/run_entc_comparison.sh eval-preflight pair 1 pilot

# In tmux, sequentially train/resume both pilot models, then evaluate:
bash scripts/run_comparison_pilot_pair.sh 1
```

Each method writes to `checkpoints/comparison/{baseline,conesep}_pilot`. Each has
its own optimizer/scheduler/RNG/loader state and atomic epoch checkpoints. The
supervisor resumes incomplete source runs. A per-output lock prevents duplicate
metadata/checkpoint writers; a per-GPU comparison lock prevents the two methods
racing on one GPU. Execution requires 9 GiB currently free before allocating the
model; GPU selection/locks do not reserve resources against unrelated projects.
The older development launcher is separate and must finish/stop before starting
a comparison model on the same GPU.

Tmux session for this task: `conesep-comparison`. To attach:

```bash
tmux attach -t conesep-comparison
```

Status: `logs/comparison-pilot-status.json`. Per-stage logs:
`logs/comparison-baseline-pilot.log`, `logs/comparison-conesep-pilot.log`,
`logs/comparison-evaluation-pilot.log`.

## Paired evaluation and verification

The evaluator requires both source runs to complete their fixed budgets. It checks
that their configurations, manifests, image hashes, initialization and code agree,
then freezes both selected checkpoint hashes before either target score. It
rechecks the audited image/metadata hashes, uses full category galleries and both
captions, excludes each reference image, disables gradients, and writes R@10/R@50
for each category plus means and ConeSep-minus-baseline percentage-point changes.
No target score can replace a source-selected checkpoint in an existing frozen
pair. Unscreened development or mismatched-budget checkpoints are rejected.

Final output: `results/comparison/pilot/comparison.json`, with per-model/category
JSON/CSV and rank lists alongside it. Results are unavailable until the real
training/evaluation pipeline completes; no score is invented or inferred from
synthetic tests.

Verified before launch:

- FashionIQ metadata equality, all 15,415 strict decodes and fingerprints passed.
- Immutable source-byte checks, conservative screening and disjoint split passed.
- Real E3 CUDA forward/backward passed with finite gradients, no negative-token
  or frozen-vision gradients. E3 positive features matched shared retrieval
  exactly (maximum error 0 for query and target). No model optimizer update in
  this smoke. Peak allocation 5,716,896,768 bytes on physical GPU0.
- Real original E4 CUDA NBL/BTU forward/backward and retrieval smoke passed earlier.
- 77 server tests passed, zero skipped, including analytic baseline-loss/gradient
  tests, positive-only path tests, data/provenance guards and tiny CUDA source-only
  E3/E4 trainer/checkpoint/resume tests. Synthetic fixtures are not experiments.
- Local run: 67 passed, 10 skipped because PyTorch/CUDA are unavailable locally.
- Real two-model comparison training, full-data quality and target scores remain
  pending until the scheduled pipeline completes.
