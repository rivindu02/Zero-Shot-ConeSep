# entc server setup — 2026-11-25

SSH alias `entc` connects to `elgin` as `ravindu`. The inspected machine has
93 GiB RAM and three Quadro RTX 5000 GPUs, each with 16 GiB VRAM and compute
capability 7.5. GPU0 was busy; checks used physical GPU2 through
`CUDA_VISIBLE_DEVICES=2`. This selects a GPU; it does not reserve it.

The root filesystem had only 8–9 GiB free. The project, environment, downloads,
temporary files and caches were placed on the secondary volume, which had about
298 GiB available before setup. No existing environment or other process was
modified or stopped.

## Connect and activate

```bash
ssh entc
source ~/ZeroShotConeSep/project/scripts/activate_entc.sh
```

`~/ZeroShotConeSep` is a symlink to
`/mnt/minura/tmp/zero-shot-conesep-ravindu`.

- Project: `~/ZeroShotConeSep/project`
- Python: `~/ZeroShotConeSep/env/bin/python`
- Logs and reports: `~/ZeroShotConeSep/logs`
- Package/asset caches: `~/ZeroShotConeSep/cache`
- Jupyter kernel: **ConeSep CUDA (Python 3.10)**

The kernel explicitly sets GPU2 and cache locations. Check GPU availability
before a substantial run. To select another available GPU, activate the shell
and set `CUDA_VISIBLE_DEVICES`, or register the kernel again with
`python scripts/register_entc_kernel.py --gpu INDEX`.

## Installed environment

Dedicated conda-forge Python3.10 environment, without changing the system Python
or other projects. Installed PyTorch2.1.2+cu121, torchvision0.16.2+cu121,
torchaudio2.1.2+cu121, NumPy1.26.4, Transformers4.25.1, timm0.9.16 and the
dependencies in `requirements-server-cuda.txt`. PyTorch uses the official
[CUDA12.1 reference installation](https://pytorch.org/get-started/previous-versions/#v212).
This is a 2.1-family reference candidate, not an exact historical paper lock.

The vendored ConeSep checkout remains unchanged at
`bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b`. Core SHA256:
`513672a3a2a5d19ddcda03ecfe4bc7237a37031f02ce24fe3e097936dbbc2ba3`.
Source code and notebooks were copied; server notebook outputs were cleared.
The original PDF remains in the local workspace. No pretrained weights or
training/benchmark data were downloaded during environment setup.

## Actual verification

- CUDA arithmetic, autograd and an AdamW parameter update: passed on GPU2.
- Original ConeSep import: passed, with Transformers4.25.1 and no import aliases.
- Upstream `train.py --help`: passed without starting training.
- Project tests: **51 passed, zero skipped**, including CPU checkpoint replay.
- `pip check`: **No broken requirements found.**
- Decord video decode: passed on a generated four-frame diagnostic clip.
- Original upstream tracked files: unchanged.

Reports: `logs/server-environment.json`, `logs/unit-tests.log`,
`logs/pip-check.log`, `logs/video-decode-check.json`,
`logs/upstream-train-help.log`, `logs/requirements-frozen.txt`.
The environment occupies approximately 5.2 GiB, plus installation caches.

## Decord packaging correction

The official Decord0.6.0 filename advertises Python3/ABI-independent bindings,
but its internal WHEEL metadata says cp36-cp36m, and RECORD contains inconsistent
hashes. Modern pip reports a platform warning even though the ctypes binding
imports and decodes video successfully on Python3.10.

`scripts/repair_decord_wheel.py` verifies the original archive against its
[PyPI publisher checksum](https://pypi.org/pypi/decord/0.6.0/json), checks its
ctypes wrapper and binary linkage, rebuilds only WHEEL/RECORD metadata, and
verifies every code/binary byte remains identical. The original and corrected
wheel, hashes and complete audit are retained under `cache/wheel-audit`.
No model or upstream source is patched. The frozen environment references this
locally repaired wheel. To reproduce that correction after installing dependencies:

```bash
python -m pip download --no-deps decord==0.6.0 --dest "$CONESEP_SERVER_ROOT/cache/wheel-audit"
python scripts/repair_decord_wheel.py --wheel-dir "$CONESEP_SERVER_ROOT/cache/wheel-audit" --install
python -m pip check
```

## Run on the CUDA server

The source-only trainer and evaluator now select CUDA when configured with
`configs/zero_shot/cuda_{small,medium,full}.json`. No TorchTPU package or Colab
installation/mount cells are used on this path. Upstream remains unchanged.
These are explicitly named FP32 candidates: the original GFQ/NBL/BTU losses,
negative prompts and robust mask are retained, with FP32 vision/Q-Former and
retrieval autocast disabled. Equivalence to the original CUDA AMP run is not
claimed. Physical/per-device batch and contrastive candidate count are all 2;
accumulation is 1. The small pilot uses 128 source rows for four epochs; full
source validation is still used. No benchmark result has been produced.

Verified on physical GPU1, Quadro RTX5000 (16 GiB), with the installed
PyTorch2.1.2+cu121 / Transformers4.25.1 stack:

- Real cached-general-checkpoint model initialization: passed.
- NBL and BTU forward/backward at physical batch2: passed with finite losses,
  finite gradients and negative-prompt gradients.
- Retrieval query `[2,1,1,256]`, target `[2,256,32]`, scores `[2,2]`: passed.
- Peak CUDA allocation in this no-update smoke: 6,466,334,208 bytes (6.02 GiB).
  This does not establish peak optimizer/full-training memory or AMP parity.
- All 65 server tests passed, zero skipped, including the two opt-in CUDA
  RNG/AdamW/checkpoint replay tests. Local CPU run: 59 passed, six skipped
  because PyTorch/CUDA are unavailable there.
- Upstream pinned checkout remains unchanged. No model optimizer update,
  source training run, target evaluation or research result is claimed.

Reports: `logs/cuda-model-smoke.log`, `logs/cuda-unit-tests.log`,
`logs/cuda-preflight.log`, and `environment_audit/real-model-smoke-cuda.json`.
The model contains 1,172,624,573 parameters, of which 186,730,045 are trainable;
checkpoint sizes and optimizer memory must be budgeted separately from the
smoke allocation. The launcher reports missing screening without training.

After activation, the launcher takes a stage, physical GPU index and preset:

```bash
# Inspect current GPU use; GPU selection does not reserve it.
nvidia-smi
# Real model initialization, NBL/BTU backward and retrieval; no optimizer update.
bash scripts/run_entc_cuda.sh smoke 1
# Check source data and all gates; no training or downloads.
bash scripts/run_entc_cuda.sh preflight 1 small
# Once preflight is ready, train or resume completed epochs.
bash scripts/run_entc_cuda.sh train 1 small
bash scripts/run_entc_cuda.sh resume 1 small
```

`1` selects physical GPU1, independent of the activation script's GPU2 default.
Change it based on current server availability. Cache assets are verified;
the launcher sets Hugging Face offline mode and installs/downloads nothing.
CUDA model reports are separate from TPU reports:
`environment_audit/real-model-smoke-cuda.json`. Re-run the model smoke after
initializer changes. All key differences, legacy BERT gamma/beta aliases,
loaded BERT tensor equality, parameter counts, runtime and memory are audited.

Training still requires the image-only contamination review in the project
protocol. Only LAION images are currently staged on this server. No FashionIQ
or CIRR captions or labels may enter training or checkpoint selection. To
prepare the required screened split once complete benchmark images are available:

```bash
python scripts/review_contamination.py screen \
  --manifests "$CONESEP_SERVER_ROOT/manifests/combined-seed42" \
  --images "$CONESEP_SERVER_ROOT/datasets/laion/images" \
  --fashioniq-images /actual/path/to/FashionIQ/images \
  --cirr-images /actual/path/to/CIRR/images \
  --output "$CONESEP_SERVER_ROOT/manifests/combined-screened-seed42"
# Review every near-match decision in decisions-template.json and save decisions.json.
# If there are no near matches, still provide an explicit empty decisions object.
python scripts/review_contamination.py apply \
  --manifests "$CONESEP_SERVER_ROOT/manifests/combined-seed42" \
  --images "$CONESEP_SERVER_ROOT/datasets/laion/images" \
  --decisions "$CONESEP_SERVER_ROOT/manifests/combined-screened-seed42/decisions.json" \
  --output "$CONESEP_SERVER_ROOT/manifests/combined-screened-seed42"
```

The launcher prefers the screened manifests and otherwise inspects the original
split, which the trainer refuses to train without a valid review. Set
`CONESEP_MANIFESTS` for another reviewed split and `CONESEP_RUN_DIR` for a fresh
run directory. Outputs default to `checkpoints/zero_shot/cuda_small` under the
server root. Resume restores optimizer, scheduler, CUDA/CPU/Python/NumPy and
loader RNG, configuration, source selection state and initialization/data/code
provenance, using atomic writes at completed-epoch boundaries. FP32 uses no
scaler. Plan disk for multiple checkpoint generations plus an atomic temporary
copy; the trainer records tensor-based size estimates in `run.json`.

## Drive transfer and source recovery — completed

Shared root: `https://drive.google.com/drive/folders/1_k4NwrSTDtEMDNX7Y5Ke__NAHsgLaTtZ`.
The archive shortcut resolves publicly to file `1McMGfPoJFjFttlMwFXPUl2eNBjQDmyzZ`.
The source checkout already installed on the server was preserved; the older
Drive `project` subtree was not copied over it.

- Images: `~/ZeroShotConeSep/datasets/laion/images`.
- Frozen manifests: `~/ZeroShotConeSep/manifests/combined-seed42`.
- Cleaned annotations: `~/ZeroShotConeSep/datasets/laion/laion_combined_info.cleaned.json`.
- BLIP-2/EVA cache: `~/ZeroShotConeSep/cache/torch/hub/checkpoints`.
- General BERT cache: `~/ZeroShotConeSep/cache/bert-base-uncased`.
- Original downloaded Drive metadata/files: `~/ZeroShotConeSep/incoming-drive`.

Archive: 3,410,151,997 bytes; SHA256
`4573fe14cd134163e417205333dd39d98ba0f7756b0c2c08304e9984542354f3`.
Extraction contains 54,693 PNGs. All 54,656 unique retained source images match
the SHA256 fingerprints from the original Colab strict-decode audit. Eight
retained images also underwent fresh strict decode checks. The 24 corrupt
archive images are absent from the retained training/validation manifests.

The Drive file named `laion_combined_info.cleaned.json` had been overwritten
with 32,000 rows, and its exclusion log was empty. The frozen manifests still
contained the correct 28,777 training / 3,197 validation rows. The recovery tool
reapplied the 24-image corruption audit, removing 26 triplets. Its 31,974-row
output matched the exact annotation SHA sealed in both manifests:
`afcb4390d1148e64a9e1e1da7b40ec250187f9e6420775e3e8dee1095c02f9f7`.
Canonical row IDs/content were compared against all saved split entries.
The saved split was not regenerated and its manifest bytes are unchanged.
Raw Drive files remain intact under `incoming-drive` for provenance.

BLIP-2 and EVA bytes match their original saved Colab sizes/SHA256s. Server
cache symlinks avoid duplicate large copies, and the active provenance manifest
records the original Colab path and rebased server path. No BERT cache was in
Drive, so the previously audited 420.73 MiB general BERT assets were fetched at
publisher revision `86b5e0934494bd15c9632b12f734a8a67f723594`. Asset sizes,
local hashes and revision are in `environment_audit/bert-assets.json`. This does
not prove equivalence to the authors' unavailable `/root/bert-base-uncased` cache.

Reports: `logs/drive-transfers.json`, `logs/drive-large-transfer-plan.json`,
`logs/source-metadata-recovery.json`, `datasets/laion/extraction.json`,
`environment_audit/general-backbone-assets.json`, and `environment_audit/bert-assets.json`.
Transfers, extraction/hash verification and BERT stages all exited zero.
After the recovery regressions were added, **all 54 server tests passed**.

Source/target contamination screening is still pending. Transfer checks do not
establish that screening, real ConeSep model execution or CUDA training readiness.

## User-authorized unscreened development pilot

The user explicitly authorized enabling an unscreened LAION-only pilot while
benchmark images are unavailable. This is the separate `cuda_dev.json`
configuration (`protocol=unscreened_source_development`), not a screened E4
benchmark experiment. The regular small/medium/full configurations still require
contamination screening. The named development exception is restricted to
128 training rows, four epochs, batch2, CUDA FP32 and source validation only.
Its checkpoints record screening as pending and are refused by the benchmark
evaluator. No contamination review is fabricated.

```bash
source ~/ZeroShotConeSep/project/scripts/activate_entc.sh
bash scripts/run_entc_cuda.sh preflight 1 dev
bash scripts/run_entc_cuda.sh train 1 dev
# Resume after a completed epoch:
bash scripts/run_entc_cuda.sh resume 1 dev
```

The pilot uses 64 optimizer steps per epoch (256 planned total), including two
NBL warm-up epochs followed by BTU. It still validates on all 3,197 source-val
triplets. This exercises the real training/validation/checkpoint path, so it can
take substantially longer than the two-sample smoke. No downloads are needed.
Budget roughly 8 GiB for checkpoint generations/temporary copies; full-training
GPU memory has not yet been measured. Separate outputs:
`~/ZeroShotConeSep/checkpoints/development/cuda_unscreened_pilot`.

Development-mode regression checks verify that the exception removes only the
screening gate, retains the CUDA smoke and source-only constraints, and prevents
benchmark evaluation of development checkpoints. Preflight launches no training.
