# Training and evaluation workflows

Notebooks04/05 now contain implemented workflows rather than readiness
placeholders. These are single-native-TPU FP32 research candidates. No real
model, optimizer training run, full benchmark inference or CUDA parity has been
verified locally. The local host lacks PyTorch and accelerator hardware.

## Run order after reconnecting

1. Mount Drive and run notebook02's consolidated dependency/import cell.
   Keep the provided native torch/torchvision/torch_tpu/libtpu stack constrained.
2. Re-extract the source image archive to `/content/laion-data` if necessary;
   use notebook01's existing extraction cell. Reuse persistent manifests/weights.
3. In notebook03's final staged cell run `fetch-bert` if that stage has not
   completed, then `smoke`. Do not run `audit` between fetch and smoke: audit
   resets the BERT download plan. The staged cell syncs the maintained helper
   into the project, and its hash must match the passing smoke before training.
4. Complete notebook01's final image-only screening/review workflow. Supply
   complete local FashionIQ/CIRR image trees, run `screen`, inspect candidate
   image pairs and save explicit decisions. `apply` removes exact/confirmed
   matches, re-splits connected components and writes reviewed manifests to
   `PERSIST/manifests/combined-screened-seed42`. Original manifests remain intact.
5. Notebook04: run cells **2, 3, 4**. Cell4 defaults to `preflight`. After all
   gates pass, change that same cell to `STAGE = "train"`. Use `small` first.
6. Notebook05: run cells **2, 3, 4**. Configure official benchmark roots and
   `RUN_NAME` matching notebook04. Run `preflight`, then `evaluate` after source
   checkpoint selection completes. Use `CIRR_SPLIT = "test1"` for submission
   export instead of labelled CIRR validation metrics.

Only the updated notebook files need transferring to the remote environment:
their sync cells embed maintained project code/configs with SHA checks. No
upstream files, dataset records or weights are rewritten by those sync cells.
Earlier successful notebook01/03 outputs are preserved locally. When scripts
change, `python scripts/build_workflow_notebooks.py` refreshes embedded copies.

## Source-only trainer

`scripts/train_source.py` defaults to preflight and downloads nothing. It
accepts only external source manifests with matching provenance and disjoint
image IDs, the E4 objective, original two-epoch NBL followed by BTU, physical
batch>=2 and accumulation=1. It rejects a BTU configuration with zero selected
noisy rows, preserving the documented upstream mask issue rather than changing
the mask. It keeps targetpad/caption processing and the frozen visual encoder.

The candidate uses FP32 throughout, including the documented robust-loss mask
cast; it disables CUDA autocast and remaps CUDA allocations in memory. It retains
the known fidelity, broadcasting and transport semantics. Nonfinite loss or
gradients stop execution and save the traceback. There is no nan_to_num or
fallback objective. CUDA AMP parity remains unverified.

AdamW uses learning rate from config, betas (.9,.98), epsilon 1e-7 and weight
decay .05. The source protocol explicitly uses constant LR. The full source-val
gallery contains every unique reference/target image. Source R@10 alone chooses
the best checkpoint; strict improvements win, so ties preserve the earlier one.
Small/medium cap training rows deterministically and are labelled pilots. Source
validation is not subsampled. Full config consumes the entire training manifest.

Epoch records include trained IDs, dropped-tail count, losses, source recalls,
step/time and available public accelerator memory counters. Run metadata includes
package versions, physical batch, trainable count, source-image/manifest hashes,
asset provenance, preprocessing and initializer/trainer/runtime hashes. No
multi-device aggregation or batch128 memory fit is assumed.

## Checkpoints and recovery

The native path lives in `zsconesep.runtime`, separately from the retained
CPU/CUDA `zsconesep.io` helper. Native RNG uses the public accelerator getter
and TPU setter documented in the [TorchTPU API reference](https://torchtpu.readthedocs.io/en/0.2.0/api_reference/).
Before training it checks random-number replay and the next AdamW/dropout update
after serialization/reload on a small native module. Failure blocks training.
This probe is not evidence of real ConeSep resume parity.

`latest.pt` and `periodic.pt` contain non-EVA model state, optimizer, scheduler,
CPU/native TPU/NumPy/Python RNG, DataLoader generator, completed epoch, step,
best source metric and config/provenance. FP32 needs no AMP scaler; its absence
is explicit. The most recent periodic generation is retained at the configured
interval (default five epochs). `source-best-*.pt` contains inference weights and
provenance only, reducing Drive storage. Frozen EVA is reconstructed from the
verified general checkpoint in every process; every other model key is required.

Current and previous source-best generations are retained. Selection metadata
points to immutable bytes, so interruption cannot invalidate the previous choice.
Files are written to a temporary sibling and replaced atomically. Resume rejects
changed config, source images/manifests, initialization or runtime code. `resume`
loads latest and restarts after the last completed epoch. Interrupted epochs are
replayed; mid-epoch recovery is not implemented. Drive FUSE durability still
requires verifying saved checkpoints after interruption. Allow disk space for
latest, periodic, best and temporary files; model-dependent estimates are written
to `run.json` after construction, before training. Several GiB may be needed.

## Frozen target evaluation

`scripts/evaluate_model.py` preflight uses no torch and downloads nothing.
Inference requires the trainer's selected-checkpoint record, verifies its hash
and initialization provenance, and writes `frozen-selection.json` before reading
target scores. Subsequent evaluations cannot switch checkpoints in that run.
Both target benchmarks always use the same frozen state. Evaluation never
changes gradients, thresholds, epochs or source selection.

FashionIQ loads all three official val galleries and both captions, including
the original correction dictionaries. No missing images/queries are dropped.
CIRR reads only val or test1, preserving official gallery, subsets and pair IDs.
The adapters follow the checked-in official ConeSep source snapshots; real
benchmark and official evaluator parity still need execution on actual assets.

Original composed-query and target retrieval methods are reused. Similarity
takes max over the 32 target tokens, then excludes the reference. Galleries
are processed in chunks, and feature caches use checkpoint/preprocessing,
image-content and metadata hashes. Cache files have their own checksum and
shape validation. Query inference is recomputed after interruption.

FashionIQ exports category and overall R@10/50 and their mean. CIRR val exports
R@1/5/10/50, subset R@1/2/3 and combined (R@5+Rsub@1)/2. JSON/CSV and ranked
predictions are retained. Test1 exports separate recall and subset server JSONs
with rc2 version, query IDs and at most 50/3 candidates, following the
[official submission format](https://cirr.zheyuanliu.me/how-to). No target labels
or local test1 recall are invented. Submissions remain manual.

E3 baseline and full experimental comparisons are still separate future work;
these notebooks implement the E4 candidate, not completed research results.
