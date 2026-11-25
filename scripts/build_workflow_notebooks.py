"""Regenerate maintained workflow cells; preserve earlier notebook outputs."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, identifier, source):
    result = {"cell_type": kind, "id": identifier, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
    return result


def bundle():
    paths = [*sorted((ROOT / "src/zsconesep").glob("*.py")),
             *sorted((ROOT / "configs/zero_shot").glob("*.json")),
             *[ROOT / "scripts" / name for name in ["_bootstrap.py", "tpu_model_smoke.py", "train_source.py",
                                                     "evaluate_model.py", "review_contamination.py"]]]
    files = {str(p.relative_to(ROOT)): p.read_text() for p in paths}
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
    return '''# Sync this notebook's maintained project code; no upstream source or data changes.
# Run this cell after reconnecting. Dependency installation remains in notebook02.
import hashlib, json
FILES = ''' + repr(files) + '''
HASHES = ''' + repr(hashes) + '''
for relative, source in FILES.items():
    content = source.encode()
    assert hashlib.sha256(content).hexdigest() == HASHES[relative]
    path = PROJECT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != content:
        temporary = path.with_suffix(path.suffix + ".sync-partial")
        temporary.write_bytes(content)
        temporary.replace(path)
print("Workflow code synced. No packages, model weights, or datasets downloaded.")
'''


def bootstrap():
    return '''from pathlib import Path
import os, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
PERSIST = Path("/content/drive/MyDrive/ZeroShotConeSep")
PROJECT = PERSIST / "project"
assert (PROJECT / "pyproject.toml").is_file(), "Mount Drive and check the uploaded project directory"
os.chdir(PROJECT)
os.environ["PYTHONPATH"] = str(PROJECT / "src")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

def run_logged(arguments, label):
    from datetime import datetime, timezone
    folder = PERSIST / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / f"{label}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.log"
    command = [sys.executable, "-u", *map(str, arguments)]
    with log_path.open("w") as log:
        with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
    print("Exit code:", code, "Log:", log_path)
    if code:
        raise subprocess.CalledProcessError(code, command)
print("Project:", PROJECT)
'''


def write_notebook(name, cells):
    path = ROOT / "notebooks" / name
    notebook = json.loads(path.read_text())
    # Archive executed placeholders before replacing them, for local traceability.
    if any(c.get("outputs") for c in notebook["cells"]):
        archive = ROOT / "results" / f"{path.stem}-before-workflow-update.ipynb"
        if not archive.exists():
            archive.write_text(path.read_text())
    notebook["cells"] = cells
    path.write_text(json.dumps(notebook, indent=1)+"\n")


def main():
    # Refresh the embedded initializer without discarding the user's prior outputs.
    smoke_path = ROOT / "notebooks/03_zero_shot_smoke_test.ipynb"
    smoke_nb = json.loads(smoke_path.read_text())
    program = (ROOT / "scripts/tpu_model_smoke.py").read_text()
    for c in smoke_nb["cells"]:
        if c.get("id") != "real-model-pipeline":
            continue
        text = "".join(c["source"])
        lines = text.splitlines(keepends=True)
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SMOKE_PROGRAM" for t in n.targets))
        assert "'''" not in program
        literal = "r'''\n" + program + "'''"
        text = "".join(lines[:node.lineno-1]) + "SMOKE_PROGRAM = " + literal + "\n" + "".join(lines[node.end_lineno:])
        text = re.sub(r'(assert hashlib.sha256\(program_bytes\).hexdigest\(\) == ")[a-f0-9]{64}',
                      lambda m: m[1]+hashlib.sha256(program.encode()).hexdigest(), text)
        marker = 'runtime_script = Path("/tmp/zero_shot_conesep_real_model_smoke.py")'
        if 'maintained_script = PROJECT' not in text:
            text = text.replace(marker, '''# Keep the maintained project helper identical for later training/evaluation gates.
maintained_script = PROJECT / "scripts/tpu_model_smoke.py"
if not maintained_script.exists() or maintained_script.read_bytes() != program_bytes:
    temporary = maintained_script.with_suffix(".py.sync-partial")
    temporary.write_bytes(program_bytes)
    temporary.replace(maintained_script)
''' + marker)
        ast.parse(text)
        c["source"] = text.splitlines(keepends=True)
    smoke_path.write_text(json.dumps(smoke_nb, indent=1)+"\n")
    common = bundle()
    write_notebook("04_zero_shot_training.ipynb", [
        cell("markdown", "training-guide", '''# 04 — Source-only ConeSep training candidate
Run cells 2–4 in order. Cell 4 defaults to `STAGE = "preflight"`, which needs no TPU
and launches no training. It reports remaining prerequisites. Once notebook03's
real-model smoke and image-only contamination review pass, change the same cell
to `train`. Use `resume` after a disconnected runtime; only completed epochs resume.

The runner retains the official architecture, original two-epoch NBL warm-up and
BTU losses. This is the explicit single-native-TPU FP32 variant, with CUDA AMP parity
still unverified. It stops on unsupported operations, nonfinite losses or failed RNG/
optimizer replay. Small and medium configs are pilots; do not report them as full runs.

No target captions, target metrics or supervised checkpoints enter training or source
selection. Full source-validation gallery R@10 selects one source-best checkpoint.
`small` uses 128 training triplets, four epochs, batch 2; source validation stays complete.
'''), cell("code", "training-bootstrap", bootstrap()), cell("code", "training-sync", common),
        cell("code", "training-stage", '''# EDIT THIS CELL; do not add separate troubleshooting cells.
STAGE = "preflight"  # "preflight", then "train"; "resume" restores latest completed epoch
CONFIG = "small"  # "small", "medium", "full"; increase only after measuring memory/time
RUN_NAME = "conesep-fp32-small-seed42"  # fresh directory for each independent run
MANIFESTS = PERSIST / "manifests/combined-screened-seed42"
IMAGES = Path("/content/laion-data/laion_cir_combined")
OUTPUT = PERSIST / "checkpoints/zero_shot" / RUN_NAME
assert STAGE in {"preflight", "train", "resume"}
assert CONFIG in {"small", "medium", "full"}
if STAGE == "preflight" and not (MANIFESTS / "source_train.json").is_file():
    MANIFESTS = PERSIST / "manifests/combined-seed42"
    print("Reviewed manifests not ready; checking original manifests and reporting screening as pending.")
arguments = ["scripts/train_source.py", "--project", PROJECT, "--persist", PERSIST,
             "--config", PROJECT / f"configs/zero_shot/{CONFIG}.json", "--manifests", MANIFESTS,
             "--images", IMAGES, "--output", OUTPUT]
if STAGE != "preflight":
    arguments.append("--execute")
if STAGE == "resume":
    arguments.append("--resume")
run_logged(arguments, f"source-{STAGE}")
'''), cell("markdown", "training-recovery", '''## After a session expires
Mount Drive, restore dependencies with notebook02's consolidated setup cell and
re-extract source images with notebook01. Then run cells 2–4 here with `resume`.
Audited weights, manifests, latest/source-best checkpoints and logs stay in Drive.
An interrupted epoch restarts from the previous completed epoch; no mid-epoch
resume is claimed. If no latest checkpoint exists, use `train`.

Before training, use notebook01's final image-only screening workflow to create
`combined-screened-seed42`. Confirmed source duplicates are removed and connected
components are repartitioned. All near candidates need explicit review. Missing
benchmark images or pending review blocks training; no clean-data claim is invented.

Checkpoint files omit frozen EVA weights and reconstruct them from audited general
assets. Latest and the most recent periodic generation retain AdamW, schedule,
RNG and loader state; source-best generations contain inference weights and provenance.
Manifests, initialization and runtime hashes are recorded. Plan disk space for
latest, periodic, source-best and atomic temporary copies: non-EVA FP32 weights
plus two AdamW moments per resume file (measured in `run.json`). No downloads
occur in this notebook. GPU/CUDA, legacy XLA, BF16,
gradient accumulation and distributed training are outside this candidate.
''')])
    write_notebook("05_zero_shot_evaluation.ipynb", [
        cell("markdown", "evaluation-guide", '''# 05 — Frozen ConeSep benchmark evaluation
Run cells 2–4 in order. `preflight` checks local official validation metadata and
image paths without a TPU or inference. After training selects a checkpoint,
`evaluate` freezes its hash and runs both benchmarks with that same checkpoint.
Target results never select checkpoints. Pilot checkpoints are labelled as pilots.

Full official galleries are retained, references excluded, gallery token scores
max-pooled using original retrieval methods. Gallery caches include checkpoint,
preprocessing, split metadata and image-content hashes. JSON/CSV metrics and ranked
predictions persist in Drive. There are no model or dataset downloads here.
'''), cell("code", "evaluation-bootstrap", bootstrap()), cell("code", "evaluation-sync", common),
        cell("code", "evaluation-stage", '''# EDIT THIS CELL; run preflight before expensive inference.
STAGE = "preflight"  # change to "evaluate" after metadata and training gates pass
RUN_NAME = "conesep-fp32-small-seed42"  # must match notebook04
FASHIONIQ = PERSIST / "datasets/FashionIQ"
CIRR = PERSIST / "datasets/CIRR"
CIRR_SPLIT = "val"  # "test1" exports server JSON, never labelled test metrics
SELECTION = PERSIST / "checkpoints/zero_shot" / RUN_NAME / "selected-checkpoint.json"
OUTPUT = PERSIST / "results/zero_shot" / RUN_NAME
assert STAGE in {"preflight", "evaluate"}
arguments = ["scripts/evaluate_model.py", "--project", PROJECT, "--persist", PERSIST,
             "--selection", SELECTION, "--fashioniq", FASHIONIQ, "--cirr", CIRR,
             "--cirr-split", CIRR_SPLIT, "--output", OUTPUT, "--batch-size", "2"]
if STAGE == "evaluate":
    arguments.append("--execute")
run_logged(arguments, f"evaluation-{STAGE}")
'''), cell("markdown", "evaluation-layout", '''## Required local dataset layout
FashionIQ: `captions/cap.{dress,shirt,toptee}.val.json`, the matching official
`image_splits/split.{category}.val.json`, and the upstream
`captions/correction_dict_{category}.json`. Images can be in
`resized_image/{category}/{id}.jpg`, `images/{category}` or a flat `images` folder.
Missing or ambiguous paths fail; images and queries are never silently skipped.
Both captions are joined using the original correction/concatenation convention.

CIRR: `captions/cap.rc2.{val,test1}.json`, the matching
`image_splits/split.rc2.{val,test1}.json`, and image paths relative to the dataset root.
Only the selected split is read. FashionIQ aggregates all three categories; CIRR
val exports global/subset recalls and `(R@5 + Rsub@1)/2`.

For CIRR test1, switch `CIRR_SPLIT` in the same cell. Two files are exported:
`cirr-test1-recall.json` (top 50) and `cirr-test1-recall-subset.json` (top 3).
Upload manually to the [official server](https://cirr.zheyuanliu.me/evaluate).
The exporter follows the [official schema](https://cirr.zheyuanliu.me/how-to).
No submission is sent automatically and server scores must be saved separately.

A frozen selection file prevents swapping the checkpoint after seeing target
results. Resume interrupted inference by rerunning the same cell; verified gallery
caches are reused. Query inference is recomputed. Real model/benchmark parity still
requires execution on the user's runtime; local fixtures are not benchmark results.
''')])
    # Append a maintained image-only workflow to notebook01; preserve completed outputs.
    path = ROOT / "notebooks/01_dataset_preparation.ipynb"
    nb = json.loads(path.read_text())
    ids = {"screening-guide", "screening-sync", "screening-stage"}
    nb["cells"] = [c for c in nb["cells"] if c.get("id") not in ids]
    nb["cells"] += [cell("markdown", "screening-guide", '''## Image-only contamination review before notebook04
After the official FashionIQ and CIRR images are locally available, run the final
two cells here with `STAGE = "screen"`. This fingerprints images only, with no
target captions/labels. Review every near pair using the source ID and target path
in `image-screen.json`. Copy `decisions-template.json` to `decisions.json`, replacing
each `REVIEW` with `duplicate` or `different`; an empty template needs an explicit
empty decisions file. Then run this same cell with `STAGE = "apply"`.

Exact matches and confirmed near duplicates are removed; source components are
re-split with the original seed. Original manifests remain intact. The reviewed
outputs go to `combined-screened-seed42`, used by notebook04. Supply all available
benchmark images across their splits; completeness is a user-verified input.
dHash is heuristic and cannot certify semantic or foundation-pretraining isolation.
'''), cell("code", "screening-sync", common), cell("code", "screening-stage", '''STAGE = "screen"  # "screen", then "apply" after explicit near-pair review
RUN_SCREENING = False  # enable once both benchmark image directories are complete
MANIFESTS = PERSIST / "manifests/combined-seed42"
SCREENED = PERSIST / "manifests/combined-screened-seed42"
IMAGES = Path("/content/laion-data/laion_cir_combined")
FASHIONIQ_IMAGES = PERSIST / "datasets/FashionIQ/resized_image"
CIRR_IMAGES = PERSIST / "datasets/CIRR/images"  # point at the full image tree, not captions
if RUN_SCREENING:
    args = ["scripts/review_contamination.py", STAGE, "--manifests", MANIFESTS,
            "--images", IMAGES, "--output", SCREENED]
    if STAGE == "screen":
        args += ["--fashioniq-images", FASHIONIQ_IMAGES, "--cirr-images", CIRR_IMAGES]
    else:
        assert STAGE == "apply"
        args += ["--decisions", SCREENED / "decisions.json"]
    run(*args)
else:
    print("Screening not started. Configure complete benchmark image directories, then enable RUN_SCREENING.")
''')]
    path.write_text(json.dumps(nb, indent=1)+"\n")


if __name__ == "__main__":
    main()
