# Source and environment audit

Audit date: 2026-11-25. Read before modifying model algorithms.

## Retrieval status and reproducibility

The initial workspace contained `paper.pdf` and reading notes from the preceding
turn. No environment, models or datasets existed. Local Python is 3.14.10;
NumPy, Pillow and PyYAML are available; PyTorch and pytest are absent.
`git ls-remote` failed with `Could not resolve host: github.com`.
Browser access succeeded for the official repository, core, trainer, dataset,
transform, evaluation and submission code. Complete line-indexed responses were
saved as text snapshots; syntax is checked. They are not a runnable LAVIS tree.

[Lee-zixu/ConeSep](https://github.com/Lee-zixu/ConeSep) redirects to
[iLearn-Lab/CVPR26-ConeSep](https://github.com/iLearn-Lab/CVPR26-ConeSep).
[Observed commit](https://github.com/iLearn-Lab/CVPR26-ConeSep/commit/bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b):
`bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b`. This is a reproducibility pin observed
in history, not a claim of the latest head. Browser snapshots are branch-based
and may have a different revision; the fetch utility compares them after clone.
Other upstream commits remain explicitly null until a real clone records them.

## Dependencies and licenses

Repository metadata advertises Apache-2.0. Full LICENSE retrieval failed;
individual LAVIS code headers say BSD-3-Clause. Keep both notices when fetching.
ZS-CIR license is not established. No TransAgg implementation is copied.
Dataset rights and model rights are independent of repository licenses.

The README lists Python3.8.10, torch2.1/cu121, torchvision.16, transformers4.25,
salesforce-lavis1.0.2, timm.9.16 and sklearn1.3.2. It also mentions CUDA12.6.
These are reported environments, not a resolved compatible lock. Imports add
`clip`, `thop`, `setproctitle`, PIL, tqdm and numerous LAVIS transitive packages.
The customized `lavis` tree must take precedence over PyPI LAVIS. Installing
salesforce-lavis can pull incompatible torch/transformers/opencv/spacy versions;
inspect `pip --dry-run` first. Do not downgrade the Colab runtime wholesale.

## Initialization: verified and unverified

Trainer: `load_model_and_preprocess(name="ConeSep",model_type="pretrain")`, then
`prompt_load()`. The latter copies pretrained query_tokens into negative_tokens.
ConeSep.from_config builds BLIP-2/EVA/Q-Former and calls
`load_checkpoint_from_config`. The visual encoder is frozen by default; Q-Former,
query tokens, projection heads, ln_vision and negative tokens are not explicitly
frozen in the inspected class. Confirm actual trainable counts after loading.

The official **LAVIS reference** YAML points to
`https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth`
with load_finetuned=False. The ConeSep-specific copy of that YAML and its base
loader could not be retrieved via the browser, so the exact full initialization
chain is **pending verification**, not assumed identical. EVA/BERT/tokenizer
assets may be loaded separately. Their total download size is unverified and
likely multi-GB; use HEAD/inventory in Colab before downloading.

The smoke script intercepts all Module.load_state_dict calls, records missing,
unexpected and mismatched shapes, and fails unless each key exception is
explicitly allowed. No blanket strict=False success is accepted. It rejects
finetuned or unrecognized initial URLs. General LAVIS loaders can perform key
filtering before this hook; inspect those loaders too before claiming complete
checkpoint compatibility. Do not call a hook report a full pre-filter audit.

[HF checkpoint card](https://huggingface.co/iLearn-Lab/CVPR26-ConeSep) explicitly
identifies FashionIQ/CIRR training provenance. Those weights are forbidden for
zero-shot initialization; no weights were downloaded.

## Training and evaluation

- `train.py`: zero-based epochs 0–1 are NBL; later epochs BTU. AdamW actually
  uses betas(.9,.98), eps1e-7, weight_decay.05 in the parameter group. The
  CLI's other optimizer defaults do not necessarily control these values.
- Source forward returns loss dictionaries summed by the trainer. Default
  query-oriented weight is .8, unlike paper .5. CLI weight options lack `type`,
  so overriding them may produce strings. Default epochs12 differs from paper20.
- Dataset objects preload target validation and sometimes test content; they
  cannot be reused for strict zero-shot source training.
- FashionIQ loader requires resized_image/{category}/{id}.jpg and correction
  dictionaries, unlike the simplified README layout. It concatenates two
  corrected captions. Source LAION captions must not use target-specific dictionaries.
- TargetPad(1.25), resize/center crop and CLIP normalization are used. The new
  letterbox transform is explicitly an alternative, not upstream reproduction.
- Upstream validation drives checkpoint selection. FashionIQ picks summed
  category R@10; CIRR sums seven validation recalls, not just the official pair.
- Entire model objects are pickled; optimizer/scheduler/RNG are not saved.
  Best-model references can continue mutating. New resume utilities use state
  dicts, but are not wired into a zero-shot trainer yet.
- `test.py` uses the same max-over-query retrieval and excludes reference IDs.
  `cirr_sub.py` generates test submissions. Labels are unavailable for official
  test1; validation metrics cannot be presented as official test results.

## LAION-CIR audit

[Official data loader directory](https://github.com/Code-kunkun/ZS-CIR/tree/master/data)
and [annotation filenames](https://github.com/Code-kunkun/ZS-CIR/tree/master/data/files)
were inspected. Combined and Template use list entries `ref_image_id`,
`tgt_image_id`, `relative_cap`; LLM uses a reference-ID-keyed mapping whose values
contain `tgt_image_id`, `relative_cap`. Paths are padded to seven digits with
`.png`, rooted in a machine-specific GPFS location. The new adapter makes the
root configurable and validates these actual schemas strictly.

The repository README links this
[Drive folder](https://drive.google.com/drive/folders/1EGpylkOMj9tduUjAhTLtaX5UqjPMyN3X?usp=sharing).
Folder contents, accessibility, annotation sample counts, image completeness and
download sizes are not verified. No automatic bulk download is provided. The
previous project's reported 32,000 triplets is not substituted for inspection.
Image availability is a separate issue from the annotation links.

## TPU compatibility

The official code is CUDA-specific: .cuda(), device='cuda', CUDA AMP and fp16
vision initialization. Other LAVIS code may require changes. Device substitutions
alone do not resolve loss discrepancies. No original source has been patched.

[Colab's October 2026 announcement](https://github.com/googlecolab/colabtools/issues/6147)
announces TorchTPU and an updated PyTorch runtime. Probe the actual allocation
and versions. [Native TPU instructions](https://docs.pytorch.org/get-started/additional-platforms/)
and [supported hardware](https://torchtpu.readthedocs.io/en/latest/feature_set/)
describe modern TorchTPU; older allocations may require a separately matched
legacy torch/XLA stack. Never install torch_xla alongside an incompatible torch.
The TPU arithmetic probe is executable; actual ConeSep TPU training remains
unverified. BF16 vision/Q-Former and FP32 OT are proposed port choices, pending
numerical comparison. No multi-core aggregation is assumed; each physical batch
defines the contrastive/OT problem. Summed device HBM is not single-core memory.
