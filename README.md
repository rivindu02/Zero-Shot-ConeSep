# Zero-Shot ConeSep

A research foundation for testing whether ConeSep's noisy-correspondence
mechanisms improve composed image retrieval when trained on external automatic
triplets and evaluated on FashionIQ/CIRR without benchmark-specific adaptation.
**Controlled benchmark performance is not established. A development pilot has trained on LAION; the matched zero-shot comparison is separate.**

The requested primary execution environment is **free Google Colab TPU**.
Environment/data notebooks and a native TorchTPU arithmetic probe are provided.
**Real ConeSep TPU training remains unvalidated.** An explicit single-device
FP32 compatibility candidate is implemented; notebook03 must pass before training.
The original paper/code discrepancies remain recorded and unchanged. No substitute backbone or TransAgg component is used.

The **entc CUDA server environment and a source-only CUDA FP32 path are available**; see
[server connection and activation instructions](docs/SERVER_ENTC.md).
Keep its Python3.10/CUDA dependencies separate from the Colab TPU setup.

## Presentation

[![Open in Canva](https://img.shields.io/badge/Open%20in-Canva-00C4CC?logo=canva&logoColor=white)](https://canva.link/ltmhif2z2qepvh8)

The final ConeSep presentation is hosted on Canva:
**[open the presentation in Canva](https://canva.link/ltmhif2z2qepvh8)**.
Open it in Canva to play the embedded videos. A static PDF export is kept at
[presentations/Conesep_presentation.pdf](presentations/Conesep_presentation.pdf),
but its videos do not play.

## What exists

- Paper reading and equation-to-source audit, protocol, implementation plan,
  known issues and provenance records.
- Browser-retrieved upstream source snapshots, plus a pinned checkout utility.
- Strict adapters for the three observed LAION-CIR schemas; image decode/path
  checks; SHA256/pixel/dHash fingerprints; connected-component source splitting;
  reproducible optional corruption with both selected and changed masks.
- CPU numerical diagnostics, retrieval metrics and JSON/CSV score evaluation.
- Atomic CPU/CUDA epoch-boundary checkpoint/resume helpers, with torch tests
  awaiting a torch-enabled environment.
- Six Colab notebooks, now including source-only training/resume, source validation,
  frozen FashionIQ/CIRR inference, gallery caches and test1 submission export.
  TPU execution remains unvalidated; CUDA model smokes are recorded separately.

Read [phase status](docs/PHASE_STATUS.md) and [known issues](docs/KNOWN_ISSUES.md)
before attempting model execution. The detailed [implementation plan](docs/IMPLEMENTATION_PLAN.md)
defines the remaining acceptance gates.

## Original method and extension

ConeSep uses BLIP-2 with Q-Former, Geometric Fidelity Quantization (GFQ), Negative
Boundary Learning (NBL), learnable negative prompts, robust contrastive learning
and Boundary-based Targeted Unlearning (BTU) with optimal transport. Warm-up
learns negative boundaries; later training adds targeted unlearning. Gallery
retrieval uses maximum similarity across image query tokens.

The proposed extension changes the **training/evaluation protocol**, retaining
the architecture. Source training is LAION-CIR-Combined primarily, optionally
Template/LLM; source validation alone selects settings and checkpoints. FashionIQ
and CIRR are downstream evaluation only and must use the same frozen source
checkpoint. Supervised reproduction is a separate experiment with separate
checkpoints. Target-trained official ConeSep weights cannot initialize zero-shot
runs. The previous TransAgg project is a data-reference source only.

The paper is preserved at `paper.pdf`. See
[paper analysis](docs/PAPER_ANALYSIS.md) for the exact
equation-to-code map and mathematical discrepancies. No algorithm was silently
fixed. The NumPy mathematical routines are diagnostics, not model losses.

## Local CPU development

Python >=3.10. No CUDA or model downloads required:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/environment.py
python scripts/audit_upstream.py
python scripts/math_audit.py
```

Alternatively `pip install -e .` installs the utility package. Accelerator torch
is deliberately separate. The current local host lacks PyTorch; tests that
need it are explicitly skipped. Installing historical upstream torch on local
Python3.14 is not a supported reference environment.

## Upstream code, initialization and licensing

The original source is not rewritten. On a host with network access:

```bash
python scripts/fetch_upstream.py --name ConeSep
python scripts/fetch_upstream.py --name ZS-CIR
python scripts/fetch_upstream.py --name LAVIS
python scripts/audit_upstream.py
```

ConeSep pin: `bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b`, observed via GitHub history.
The tool records actual commits/licenses in `results/upstream_lock.json`; archive
that file with each experiment. Other repositories resolve once; replay them
with `--commit FULL_SHA`. Browser `main` snapshots have not been verified against
the pinned checkout. Terminal DNS prevented local cloning in this session.

Inspect the cloned BLIP-2 pretrain YAML, base loader and EVA/BERT/tokenizer loads
before downloading assets. The general LAVIS reference uses
`blip2_pretrained.pth`; the exact ConeSep-specific initialization chain is still
pending full-checkout verification. Record checkpoint architecture, parameter
keys/shapes, load differences and frozen/trainable parameter inventory.

No weights were downloaded. The historical dependency list is in
`requirements-upstream-reference.txt`, **not a verified Colab recipe**. The
source audit identifies package shadowing and version/API risks. Do not install
that list over current TPU torch or blindly downgrade Python/CUDA. See
[codebase analysis](docs/CODEBASE_ANALYSIS.md) and [TPU guide](docs/TPU_COLAB.md).
Licensing/attribution status is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Colab and Drive

Start with [00_environment_setup.ipynb](notebooks/00_environment_setup.ipynb).
Upload this entire project folder to
`MyDrive/ZeroShotConeSep/project`, or configure your own project repository URL
inside the notebook. Choose a TPU runtime if available. The first cell mounts
Drive only when `MOUNT_DRIVE=True`; all paths are configurable.

The notebook reports installed packages, Python/CUDA/GPU VRAM where applicable,
probes native TorchTPU or explicitly detected legacy XLA, runs CPU tests, fetches
the source and archives audit evidence. A passing tensor arithmetic test does
not establish model support. Colab availability and runtimes are not guaranteed.

Keep data archives, source manifests, logs and future checkpoints under
`MyDrive/ZeroShotConeSep`; stage image files under `/content` once per runtime
and verify integrity before training. Never depend on `/content` surviving reset.
Do not repeatedly download existing large archives. The setup changes no model
algorithm and performs no bulk data/weight downloads.

Continue with [01_dataset_preparation.ipynb](notebooks/01_dataset_preparation.ipynb)
and [03_zero_shot_smoke_test.ipynb](notebooks/03_zero_shot_smoke_test.ipynb).
[02_conesep_reproduction.ipynb](notebooks/02_conesep_reproduction.ipynb) prepares
the separate CUDA reference; its expensive real-model smoke switch defaults off.

## Dataset acquisition and source preparation

Start from [ZS-CIR's dataset instructions](https://github.com/Code-kunkun/ZS-CIR)
and its linked [Drive folder](https://drive.google.com/drive/folders/1EGpylkOMj9tduUjAhTLtaX5UqjPMyN3X?usp=sharing).
Verify current access, license, archive size and image completeness manually
before transfer. Annotation availability does not guarantee image availability.
Actual counts are not assumed from the previous project's README.

Verified loader formats:

| Variant | Annotation container | Fields/path convention |
|---|---|---|
| LAION-CIR-Combined | List of objects | ref_image_id, tgt_image_id, relative_cap |
| LAION-CIR-Template | List of objects | same fields |
| LAION-CIR-LLM | Reference-ID-keyed dictionary | values: tgt_image_id, relative_cap |

Images use zero-padded seven-digit IDs and `.png`; root is configurable. If a
download has another schema/layout, inspect it and extend an explicit adapter;
do not guess alternative fields or silently skip missing images.

```bash
python scripts/data.py inspect --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined
python scripts/data.py prepare --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined --images /path/images --output results/source --seed 42 --noise-ratio 0
python scripts/data.py visualize --annotations /path/laion_combined_info.json --variant LAION-CIR-Combined --images /path/images
python scripts/screen_contamination.py --source-integrity results/source/integrity.json --target-images /path/benchmark/images --output results/contamination.json
```

Preparation fails on missing/corrupt images. Pixel-identical images and connected
reference/target images remain in one split. A giant component fails explicitly;
the realized validation fraction may differ from the requested fraction.
Review near-duplicate candidates, remove confirmed contaminants, then regenerate
and freeze source splits before training. No target captions/labels inform this
screen. Foundation pretraining contamination cannot be fully established.

The optional full-image letterbox preprocessing does not flip, recolor or crop
away relative-caption semantics. It is explicitly different from upstream's
targetpad/resize/crop, and is not enabled as a silent reproduction change.

## Matched zero-shot comparison on ENTC

Two separate source-only methods are implemented: a plain symmetric contrastive
BLIP-2/Q-Former CIR baseline (E3) and full ConeSep (E4). Both use the same audited
general initialization and image-screened LAION split; checkpoints are selected
only by source validation. The supplied FashionIQ validation copy passed metadata
and strict image audits. See [comparison protocol, commands and verification](docs/COMPARISON_ZERO_SHOT.md).
This is a FashionIQ-val scope; CIRR/full-dataset screening and foundation
pretraining contamination are not certified. No target comparison score is yet
reported. The user selected a fresh matched pilot before any full-data run.

## Model smoke and supervised reference

After obtaining a compatible CUDA environment and reviewing model asset sizes:

```bash
python scripts/upstream_model_smoke.py --allow-large-downloads
python scripts/reproduce.py --config configs/reproduction/fashioniq.json --dataset-root /path/FashionIQ
python scripts/reproduce.py --config configs/reproduction/cirr.json --dataset-root /path/CIRR
```

The first command may download multi-GB general backbone assets; it must not be
run automatically. It checks checkpoint differences, then synthetic warm-up and
BTU forward/backward. Default missing/unexpected-key allowlists are empty. Inspect
the recorded report before allowing exact intentional key differences.

`reproduce.py` prints commands only. Add `--execute` only after environment,
data and smoke gates pass and you intend to launch supervised training. Upstream
datasets have extra correction dictionaries/cache/layout assumptions documented
in the source audit. Unmodified training requires CUDA and cannot run on TPU.

## Zero-shot training and resumption status

`configs/zero_shot/{small,medium,full}.json` configure the implemented E4 native
TPU FP32 candidate. Small/medium are pilots. Notebook04 defaults to preflight;
training requires notebook03's real-model smoke and reviewed image-only
contamination exclusions. It uses source manifests only, original two-epoch NBL
warm-up, unchanged BTU equations and source-val R@10 for checkpoint selection.
The LR is constant, optimizer AdamW uses the original (.9,.98)/1e-7/.05 values.

The new `zsconesep.runtime` checkpoint path records CPU/native TPU RNG, loader
state, optimizer, scheduler, completed epoch and initialization/data/code hashes.
It probes native RNG replay and a small AdamW/dropout save/reload before training.
Real ConeSep resume is still unverified. Latest/periodic are resumable;
source-best generations are inference states. Frozen EVA is reconstructed from audited assets.
The older `zsconesep.io` CPU/CUDA helper is retained independently.

Run notebook04's preflight while waiting for TPU access. After reconnecting,
restore notebook02 dependencies and notebook01 local images. Completed epochs
resume; interrupted epochs restart. No mid-epoch recovery, CUDA AMP parity,
BF16, multi-device execution or batch128 memory fit is claimed.
See [workflow instructions](docs/TRAINING_EVALUATION.md).

## Evaluation status and exports

Notebook05 now calls `scripts/evaluate_model.py`, loading official FashionIQ
validation galleries/caption corrections and CIRR val/test1 metadata without
importing target training datasets. It freezes the source-selected checkpoint
hash before either target, reuses content-keyed gallery feature caches and exports
JSON/CSV plus CIRR test1 server files. The full runtime remains unverified;
metadata and protocol fixtures are tested locally. `evaluate_scores.py` remains
available for independently prepared score matrices.

FashionIQ: per-category R@10/50, average R@10/50 and overall average. CIRR:
global R@1/5/10/50, subset R@1/2/3 and combined `(R@5+Rsub@1)/2`. Validation
and official test1 server submission are separate. Freeze source-selected
checkpoint identity before either target is evaluated.

## Research records and next work

See [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) for E1/E2 supervised
references, E3 matched BLIP-2 CIR baseline, E4 full ConeSep, natural versus
injected noise, source-only selection, multi-seed comparisons and artifact
requirements. Zero/20% injected noise have priority; 50/80% follow if feasible.
The hypothesis is supported only if controlled real experiments demonstrate it.

References: [ConeSep source](https://github.com/iLearn-Lab/CVPR26-ConeSep),
[official supervised weights](https://huggingface.co/iLearn-Lab/CVPR26-ConeSep),
[LAVIS](https://github.com/salesforce/LAVIS),
[ZS-CIR](https://github.com/Code-kunkun/ZS-CIR), supplied ConeSep PDF.
