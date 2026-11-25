# Free Colab TPU execution strategy

Checked against official sources on 2026-11-25. **No live Colab runtime was
connected during development. Installation and model training are unverified.**

## Verified platform facts

[Colab's announcement](https://github.com/googlecolab/colabtools/issues/6147)
reports native TorchTPU in updated TPU runtimes. Check actual installed packages,
hardware allocation and per-device memory instead of assuming the announcement
describes every session. [PyTorch native-TPU instructions](https://docs.pytorch.org/get-started/additional-platforms/)
document `torch_tpu` with `device='tpu'`; the
[feature matrix](https://torchtpu.readthedocs.io/en/latest/feature_set/) lists
modern supported TPU generations. Legacy PyTorch/XLA is a separate backend,
not an interchangeable binary dependency. [Colab resource availability](https://research.google.com/colaboratory/faq.html)
is variable and not guaranteed.

## Smallest safe setup sequence

1. Open notebook00, select available TPU, mount Drive if desired, configure the
   uploaded project folder or its own Git URL. Keep runtime package versions.
2. Install only `requirements.txt` (NumPy/Pillow/YAML). Run environment report and
   `pip check`; record output before changing anything. Run native TPU probe if
   torch_tpu is installed. Native probe does not require torch_xla.
3. If no backend exists, consult current official package requirements, inspect
   a `pip install --dry-run --report ...` in a separate cell, choose matching
   torch/backend/Python wheels, and restart after binary changes. Do not blindly
   combine modern torch with old XLA or install CUDA wheels for TPU.
4. Clone pinned ConeSep. Read vendored lavis imports and checkpoint chain. First
   attempt dependency resolution without installing:

   ```bash
   python -m pip install --dry-run --report results/upstream-dependency-proposal.json -r requirements-upstream-reference.txt
   ```

   This historical list is expected to conflict with modern runtimes and may
   fail. A failure is evidence to preserve, not a reason to downgrade everything.
   In particular old tokenizers/transformers/Python wheel availability and timm
   import APIs need verification. The vendored LAVIS tree is required.
5. Propose the minimal import/API compatibility patch, without backbone/weights
   substitution. First run the original CUDA reference on matched inputs when
   available; preserve its results before comparing the TPU port.

## Port acceptance requirements

Replace hardcoded CUDA allocations with input-device allocations in an explicit
compatibility patch. Replace CUDA-only autocast with the selected backend API;
avoid fp16 EVA initialization on TPU, validate BF16 against a float reference.
Keep the original frozen vision encoder. No new neural modules or losses.
Check every other vendored LAVIS CUDA path, not only the ConeSep class.

Compute transport/softmax/KL-sensitive operations in FP32 as a documented numeric
variant; validate finite gradients, row/column residuals and loss parity. The
original query broadcasting, fidelity polynomial and mask bugs must remain
documented; any semantic correction gets a separate experiment/configuration.
Do not hide them with nan_to_num, arbitrary epsilon or fallback labels.

Run a **single-device** model forward/backward first with batch>=2, record actual
HBM, compile time, steady-step time and trainable parameters. Tensor arithmetic
probe success is insufficient. Multi-core work is later: local versus gathered
candidate batches change both contrastive and OT computations. Gradient
accumulation does not replicate a large joint candidate matrix. Total allocated
TPU slice memory is not automatically available to one model replica.

## Persistence and blocker

Use Drive archives and local staged data. The new runtime candidate uses the
public `torch.accelerator.random.get_rng_state` and `torch.tpu.set_rng_state`,
checks RNG replay and exercises AdamW/dropout checkpoint reload before training.
The older `zsconesep.io` CPU/CUDA helper still rejects TPU saves; the new native
path lives in `zsconesep.runtime`. A small probe does not establish real ConeSep
resume parity. Completed epochs resume; interrupted epochs restart.

No live TPU or torch/LAVIS exists in this local workspace. Model execution,
HBM fit, throughput and real-model reload remain unverified. The source/asset
audit and imports passed remotely, while real-model smoke remains pending.
See `docs/TRAINING_EVALUATION.md` for updated notebook04/05 instructions.

Native RNG API reference:
https://torchtpu.readthedocs.io/en/0.2.0/api_reference/
