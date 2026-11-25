# Real-model native-TPU smoke candidate

Status: implemented candidate, not yet executed on real model hardware. Local
tests cover source transformations, asset preflight and embedded notebook parity.
The user's previous native arithmetic probe and general ConeSep import passed;
that does not establish a model forward/backward pass.

The latest notebook03 adds one staged cell, embedding the maintained
`scripts/tpu_model_smoke.py` so only the notebook needs updating in VS Code.
Keep previous successful cells; rerun only this final staged cell:

1. `STAGE = "audit"`: inspect pinned ConeSep initialization methods, resolve its
   BERT source (including the observed `/root/bert-base-uncased` path), resolve
   the public model alias, record the publisher revision/file sizes and
   initialization source. No additional weights are downloaded.
2. `STAGE = "fetch-bert"`: fetch only the audited BERT config/tokenizer/
   safetensors files to Drive, with exact publisher revision, sizes and local
   checksums. Reject plans above 600 MiB. Official BERT metadata indicates a
   440 MB safetensors file, plus small tokenizer/config files; the live audit
   computes the actual total before this stage is run.
3. `STAGE = "smoke"`: load general-purpose checkpoints, construct original
   ConeSep and attempt NBL and BTU forward/backward and retrieval-shape checks on
   one native TPU device. Use two prepared source-training samples, original
   targetpad preprocessing and caption processor. There are no optimizer updates,
   artificial noise injection, target benchmark reads or experimental metrics.

Reports/logs persist under `PERSIST/environment_audit/`. Reports include original
initialization function sources, raw backbone checkpoint tensor shapes/dtypes,
BERT checkpoint tensor shapes, checkpoint key/shape differences, runtime patches,
frozen/trainable parameter inventory, sample IDs, actual losses/gradients/timings
if computed, and tracebacks on failure. Publisher checksums for the two original
Google Storage assets remain unavailable; local hashes establish cache consistency.

The authors’ hardcoded `/root/bert-base-uncased` cache is unavailable. Its
contents and equivalence to publisher BERT weights are unverified. The audit
records this explicitly; the smoke redirects only that known path or the public
alias to the audited Drive cache, without editing upstream files. Other source
paths are rejected.

## Explicit compatibility changes

- The Transformers 4.57.6 three-helper alias from notebook02 is applied inside
  the isolated process. Source/model files remain unchanged.
- BERT's original public ID is redirected to its locally cached, publisher-pinned
  equivalent with local_files_only=True. Configuration and architecture are not
  replaced. The candidate uses the actual upstream constructor/from_config path.
- Hardcoded CUDA eye/arange/target allocations in two loss methods move to the
  input tensor's device. The transformation rejects unexpected method structures.
- The robust mask's upstream `.to(float)` requests FP64. This candidate explicitly
  changes only that mask to FP32 for native TPU; it is a precision variant, not a
  claim of identical original CUDA-AMP execution.
- Vision initialization and all forward/OT operations use FP32, retaining the
  original vision-encoder freeze. CUDA autocast is disabled; native FP32 matmul
  precision is requested as highest. No BF16 training or memory-fit promise.
- Fidelity normalization/selection, query-loss broadcasting, negative costs,
  transport masks, label smoothing and objective constants are preserved,
  including known questionable behavior. Nonfinite values fail explicitly.

## Checkpoint exceptions are narrow and reported

New BERT cross-attention and *_query branches are expected during the original
Q-Former constructor; deterministic position/token-type buffers and verified
tied aliases may be absent from publisher safetensors. Standard BERT pooling and
sequence-relationship pretraining heads may be extra. The candidate records raw
differences, verifies shared tensor shapes and rejects other differences.

The final general BLIP-2 checkpoint may omit `negative_tokens` (copied from query
tokens by original prompt_load) and visual_encoder weights (loaded independently
from EVA). A successful audited vision-state load is required. `temp` may be extra
because original ConeSep uses a fixed scalar rather than a learned parameter.
The pinned EVA constructor uses 39 blocks and defines no final norm/projection
head. The actual EVA checkpoint contains one extra block (`blocks.39.*`, 13
keys), `norm.*` and `head.*` (four keys). The original loader already ignores
these 17 tensors via strict=False. The audit now permits exactly those observed
keys/shapes only when all 511 required EVA tensors match, the encoder is the
original 39-block/1408-wide class, and no other extra keys exist. This changes
the audit rather than the architecture or checkpoint. Missing vision tensors,
shape changes or additional unused keys still stop initialization.

All other missing/unexpected/shape differences stop initialization. Original
loader filtering is assessable from saved initialization source plus raw layouts;
the hooks alone do not certify every internal loader transformation.

## Remaining verification

The live audit is needed before BERT download. The real initialization may expose
further old/new Transformers API differences or intentional checkpoint keys that
need separate review; do not broaden allowlists indiscriminately. Native TPU
operator support, actual peak HBM, CPU/CUDA loss/gradient parity and TPU RNG/resume
remain unverified. A one-batch smoke pass does not validate robustness, paper
reproduction, corrected mathematics or readiness for full training. Notebook04 has an implemented candidate trainer/source validator, still gated
on the actual model smoke and contamination review.

Sources: actual pinned upstream files (read at runtime),
[LAVIS reference initialization](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2.py),
[official BERT files](https://huggingface.co/google-bert/bert-base-uncased/tree/main).
