# REAL MODEL SMOKE PIPELINE — EDIT STAGE HERE, NOT BY ADDING CELLS
SMOKE_CELL_VERSION = "eva39-audit-v2"
print("Smoke cell version:", SMOKE_CELL_VERSION, flush=True)
STAGE = "smoke"  # BERT already fetched; retry the existing smoke stage
IMAGES = Path("/content/laion-data/laion_cir_combined")

# Maintained program embedded for the remote runtime; no separate script upload.
SMOKE_PROGRAM = r'''
"""Staged, auditable CUDA/native-TPU ConeSep smoke candidates; no optimizer updates.

Stages audit/fetch-bert/smoke are explicit. No benchmark-trained weights or
target datasets are used. Runtime compatibility patches are reported, not written
into the upstream checkout. A passing import is not model verification.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import textwrap
import time
import traceback


PIN = "bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b"
BERT_REPO = "google-bert/bert-base-uncased"
UPSTREAM_BERT_SOURCES = frozenset({"bert-base-uncased", "/root/bert-base-uncased"})
EVA_BLOCK_SHAPES = {
    "attn.proj.bias": [1408], "attn.proj.weight": [1408, 1408],
    "attn.q_bias": [1408], "attn.qkv.weight": [4224, 1408], "attn.v_bias": [1408],
    "mlp.fc1.bias": [6144], "mlp.fc1.weight": [6144, 1408],
    "mlp.fc2.bias": [1408], "mlp.fc2.weight": [1408, 6144],
    "norm1.bias": [1408], "norm1.weight": [1408],
    "norm2.bias": [1408], "norm2.weight": [1408],
}
EVA_UNUSED_CHECKPOINT_SHAPES = {
    **{f"blocks.39.{key}": shape for key, shape in EVA_BLOCK_SHAPES.items()},
    "head.bias": [1024], "head.weight": [1024, 1408],
    "norm.bias": [1408], "norm.weight": [1408],
}


def approved_eva_unused_keys(expected_shapes, checkpoint_shapes, *, module, depth, width):
    """Exactly the pinned upstream EVA39 loader's observed EVA40 difference.

    The original loader already uses strict=False for these unused tensors.
    No keys are removed and no layers are added to the actual model.
    """
    required = {
        "cls_token": [1, 1, 1408], "pos_embed": [1, 257, 1408],
        "patch_embed.proj.weight": [1408, 3, 14, 14], "patch_embed.proj.bias": [1408],
        **{f"blocks.{i}.{key}": shape for i in range(39) for key, shape in EVA_BLOCK_SHAPES.items()},
    }
    if module != "lavis.models.eva_vit" or depth != 39 or width != 1408 or expected_shapes != required:
        return []
    if set(checkpoint_shapes)-set(expected_shapes) != set(EVA_UNUSED_CHECKPOINT_SHAPES):
        return []
    if any(checkpoint_shapes.get(k) != v for k, v in {**required, **EVA_UNUSED_CHECKPOINT_SHAPES}.items()):
        return []
    return sorted(EVA_UNUSED_CHECKPOINT_SHAPES)


def save(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def checksum(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(args, report):
    """Inspect actual checked-out initialization code; query HF metadata only."""
    from huggingface_hub import HfApi
    root = args.project / "third_party/ConeSep"
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if actual != PIN:
        raise ValueError(f"Upstream revision differs: {actual}; expected {PIN}")
    files = {
        "lavis/models/blip2_models/blip2.py": {"init_tokenizer", "init_Qformer", "init_vision_encoder", "load_from_pretrained"},
        "lavis/models/eva_vit.py": {"create_eva_vit_g"},
        "lavis/models/base_model.py": {"load_checkpoint_from_config", "load_checkpoint"},
    }
    snippets, bert_ids = {}, set()
    report["initialization_source"] = snippets
    for relative, names in files.items():
        source = (root / relative).read_text()
        found = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                found.add(node.name)
                snippets[f"{relative}:{node.name}"] = ast.get_source_segment(source, node)
                if node.name in {"init_tokenizer", "init_Qformer"}:
                    for call in ast.walk(node):
                        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "from_pretrained":
                            if not call.args or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
                                raise ValueError("Dynamic from_pretrained source requires manual initialization review")
                            bert_ids.add(call.args[0].value)
        if names - found:
            raise ValueError(f"Missing expected initialization functions in {relative}: {sorted(names-found)}")
    report["detected_bert_ids"] = sorted(bert_ids)
    if not bert_ids or not bert_ids <= UPSTREAM_BERT_SOURCES:
        raise ValueError(f"Unexpected initial BERT sources: {sorted(bert_ids)}")
    # Resolve the public model alias; the authors' local cache is unavailable.
    report["bert_source_adaptation"] = {
        "original_sources": sorted(bert_ids),
        "replacement_repo": BERT_REPO,
        "authors_local_cache_contents_verified": False,
        "reason": "Use publisher-pinned general BERT assets; equivalence to the authors' local cache is unverified",
    }
    info = HfApi().model_info("bert-base-uncased", files_metadata=True)
    if info.id != BERT_REPO or not info.sha or len(info.sha) != 40:
        raise ValueError(f"Unexpected BERT alias destination: {info.id}")
    catalog = {item.rfilename: item for item in info.siblings}
    required = {"config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors"}
    if required - catalog.keys():
        raise ValueError(f"Missing publisher BERT assets: {sorted(required-catalog.keys())}")
    names = sorted(required | ({"tokenizer.json", "LICENSE", "README.md"} & catalog.keys()))
    if any(catalog[name].size is None for name in names):
        raise ValueError("Publisher metadata omitted asset sizes; no download authorized by this audit")
    total = sum(catalog[name].size for name in names)
    if total > 600 * 1024**2:
        raise ValueError(f"BERT asset plan unexpectedly exceeds 600 MiB: {total} bytes")
    report.update({"upstream_commit": actual, "initialization_source": snippets,
                   "bert": {"original_sources": sorted(bert_ids), "public_alias": "bert-base-uncased", "repo_id": info.id,
                            "revision": info.sha, "files": [{"name": name, "size_bytes": catalog[name].size} for name in names],
                            "total_bytes": total, "downloaded": False}})
    print(f"BERT source: {info.id}@{info.sha}", flush=True)
    print(f"Remaining BERT weights/tokenizer/config: {total/1024**2:.2f} MiB", flush=True)
    print("Actual initialization method sources are saved in the report.", flush=True)


def fetch_bert(args, report):
    from huggingface_hub import hf_hub_download
    plan = report["bert"]
    directory = args.persist / "cache/bert-base-uncased"
    assets = []
    for entry in plan["files"]:
        path = Path(hf_hub_download(repo_id=plan["repo_id"], revision=plan["revision"],
                                   filename=entry["name"], local_dir=directory))
        if path.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"BERT download size mismatch: {path}")
        assets.append({**entry, "path": str(path), "sha256": checksum(path)})
    plan.update({"downloaded": True, "local_directory": str(directory), "assets": assets})
    print("BERT assets cached persistently:", directory, flush=True)


def portable_method_source(source: str, method: str):
    """Device allocations only, plus the explicitly reported FP64->FP32 mask.

    Pure source transformation; all original objectives, constants, selection,
    broadcasting and transport semantics are deliberately retained.
    """
    events = []

    class Port(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and method == "robust_infoNCE":
                if node.func.attr == "cuda" and not node.args and not node.keywords:
                    events.append(".cuda() -> .to(query.device)")
                    return ast.Call(func=ast.Attribute(value=node.func.value, attr="to", ctx=ast.Load()),
                                    args=[ast.Attribute(value=ast.Name(id="query", ctx=ast.Load()), attr="device", ctx=ast.Load())], keywords=[])
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch" and node.func.attr == "arange":
                    if not any(k.arg == "device" for k in node.keywords):
                        events.append("torch.arange: allocate on query.device")
                        node.keywords.append(ast.keyword(arg="device", value=ast.Attribute(value=ast.Name(id="query", ctx=ast.Load()), attr="device", ctx=ast.Load())))
                if node.func.attr == "to" and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == "float":
                    events.append("mask .to(float/FP64) -> .to(torch.float32), native-TPU precision variant")
                    node.args[0] = ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="float32", ctx=ast.Load())
            if method == "targe_oriented_learning":
                for keyword in node.keywords:
                    if keyword.arg == "device" and isinstance(keyword.value, ast.Constant) and keyword.value.value == "cuda":
                        events.append("torch.eye: cuda -> sims_img_per_text.device")
                        keyword.value = ast.Attribute(value=ast.Name(id="sims_img_per_text", ctx=ast.Load()), attr="device", ctx=ast.Load())
            return node

    tree = Port().visit(ast.parse(textwrap.dedent(source)))
    ast.fix_missing_locations(tree)
    expected = 4 if method == "robust_infoNCE" else 2
    if len(events) != expected:
        raise ValueError(f"Unexpected source for {method}: expected {expected} narrow edits, got {events}")
    return ast.unparse(tree), events


def normalized_bert_layout(raw_shapes):
    """Match Transformers' legacy LayerNorm gamma/beta aliases, retaining audit."""
    normalized, renames = {}, {}
    for key, shape in raw_shapes.items():
        name = key
        if key.endswith(".gamma"):
            name = key[:-6] + ".weight"
        elif key.endswith(".beta"):
            name = key[:-5] + ".bias"
        if name in normalized:
            raise ValueError(f"Colliding BERT checkpoint aliases: {name}")
        normalized[name] = shape
        if name != key:
            renames[key] = name
    return normalized, renames


def initialize_model(args, report, report_path):
    import sys
    import numpy as np
    import torch
    accelerator = getattr(args, "accelerator", "tpu")
    if accelerator == "tpu":
        import torch_tpu
    elif accelerator != "cuda" or not torch.cuda.is_available():
        raise ValueError("Requested CUDA runtime is unavailable")
    from safetensors import safe_open
    if not report["bert"].get("downloaded"):
        raise ValueError("Run fetch-bert after reviewing the saved audit before attempting smoke")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(args.persist / "cache/torch")
    import transformers
    required_transformers = "4.25.1" if accelerator == "cuda" else "4.57.6"
    if transformers.__version__ != required_transformers:
        raise ValueError(f"This {accelerator} candidate requires Transformers {required_transformers}")
    import transformers.modeling_utils as legacy
    import transformers.pytorch_utils as helpers
    for name in ["apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"]:
        if not hasattr(legacy, name):
            setattr(legacy, name, getattr(helpers, name))
    root = args.project / "third_party/ConeSep"
    sys.path.insert(0, str(root))
    module = importlib.import_module("lavis.models.blip2_models.ConeSep")
    base_module = importlib.import_module("lavis.models.blip2_models.blip2")
    q_module = importlib.import_module("lavis.models.blip2_models.Qformer")
    cls = module.ConeSep
    import inspect
    report["runtime_changes"] = []
    for name in ([] if accelerator == "cuda" else ["robust_infoNCE", "targe_oriented_learning"]):
        original_source = inspect.getsource(getattr(cls, name))
        adapted, events = portable_method_source(original_source, name)
        scope = dict(vars(module))
        exec(compile(adapted, f"<explicit-native-tpu-port:{name}>", "exec"), scope)
        setattr(cls, name, scope[name])
        report["runtime_changes"].append({"method": name, "changes": events,
                                          "original_source": original_source, "adapted_source": adapted})
    cls.maybe_autocast = lambda self, *a, **kw: contextlib.nullcontext()
    report["runtime_changes"].append({"method": "maybe_autocast", "changes": ["Explicit FP32 retrieval; disable inherited CUDA autocast"]})
    report["accelerator"] = accelerator
    report["precision_variant"] = ("CUDA FP32 parameters/forward; original upstream losses including robust FP64 mask; no autocast; not AMP parity"
                                   if accelerator == "cuda" else
                                   "FP32 parameters/forward/OT; no CUDA autocast; FP32 robust mask; not original CUDA AMP parity")
    report["mathematical_discrepancies_corrected"] = False
    report["checkpoint_loads"] = []

    bert_dir = Path(report["bert"]["local_directory"])
    for asset in report["bert"]["assets"]:
        if checksum(Path(asset["path"])) != asset["sha256"]:
            raise ValueError(f"BERT asset checksum changed: {asset['path']}")
    with safe_open(bert_dir / "model.safetensors", framework="pt", device="cpu") as state:
        bert_shapes = {key: list(state.get_slice(key).get_shape()) for key in state.keys()}
    report["bert_checkpoint_tensor_shapes"] = bert_shapes
    raw_bert_shapes = bert_shapes
    bert_shapes, bert_aliases = normalized_bert_layout(bert_shapes)
    report["bert_loader_key_aliases"] = bert_aliases

    def remap_factory(factory_cls, audit_model=False):
        original = factory_cls.from_pretrained.__func__

        def wrapped(factory, source, *a, **kw):
            if str(source) not in UPSTREAM_BERT_SOURCES | {str(bert_dir)}:
                raise ValueError(f"Unapproved pretrained source: {source}")
            kw["local_files_only"] = True
            wants_info = kw.get("output_loading_info", False)
            if audit_model:
                kw["output_loading_info"] = True
                kw["ignore_mismatched_sizes"] = False
            result = original(factory, str(bert_dir), *a, **kw)
            if audit_model:
                model, info = result
                expected = model.state_dict()
                mismatch = {k: [list(v.shape), bert_shapes[k]] for k, v in expected.items()
                            if k in bert_shapes and list(v.shape) != bert_shapes[k]}
                missing = sorted(set(expected)-bert_shapes.keys())
                unexpected = sorted(bert_shapes.keys()-set(expected))
                # Transformers may omit tied aliases from safetensors. Verify the
                # alias shares actual storage with a named tensor in the checkpoint.
                loaded_storage = {expected[k].data_ptr() for k in bert_shapes.keys() & expected.keys()}
                tied = {k for k in missing if expected[k].data_ptr() in loaded_storage}
                allowed = lambda k: (".crossattention." in k or "_query." in k or
                                     k.endswith(".position_ids") or k.endswith(".token_type_ids") or k in tied)
                invalid_missing = [k for k in missing if not allowed(k)]
                # Verify actual loaded values after the factory applies its legacy key aliases.
                inverse_aliases = {v: k for k, v in bert_aliases.items()}
                unequal = []
                with safe_open(bert_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
                    for key in expected.keys() & bert_shapes.keys():
                        if not torch.equal(expected[key].detach().cpu(), checkpoint.get_tensor(inverse_aliases.get(key, key))):
                            unequal.append(key)
                allowed_extra = {"cls.seq_relationship.weight", "cls.seq_relationship.bias",
                                 "bert.pooler.dense.weight", "bert.pooler.dense.bias",
                                 "bert.embeddings.token_type_embeddings.weight"}
                record = {"stage": "general_bert_to_qformer", "factory_loading_info": info,
                          "raw_missing": sorted(set(expected)-raw_bert_shapes.keys()),
                          "raw_unexpected": sorted(raw_bert_shapes.keys()-set(expected)),
                          "normalized_missing": missing, "normalized_unexpected": unexpected, "shape_mismatches": mismatch,
                          "loaded_value_mismatches": unequal,
                          "verified_tied_aliases": sorted(tied),
                          "allowed_new_modules": "crossattention and *_query branches, as in upstream init_Qformer"}
                report["checkpoint_loads"].append(record)
                save(report_path, report)
                if unequal or mismatch or info.get("mismatched_keys") or info.get("error_msgs") or invalid_missing or set(unexpected)-allowed_extra:
                    raise ValueError("BERT checkpoint incompatibility outside documented new Q-Former branches; inspect report")
                return result if wants_info else model
            return result
        factory_cls.from_pretrained = classmethod(wrapped)

    remap_factory(base_module.BertTokenizer)
    remap_factory(q_module.BertConfig)
    remap_factory(q_module.BertLMHeadModel, audit_model=True)
    original_load = torch.nn.Module.load_state_dict

    def checked_load(model, state, strict=True, **kw):
        expected = model.state_dict()
        missing, unexpected = sorted(set(expected)-state.keys()), sorted(set(state)-expected.keys())
        mismatch = {k: [list(expected[k].shape), list(state[k].shape)] for k in expected.keys() & state.keys()
                    if expected[k].shape != state[k].shape}
        is_composed = isinstance(model, cls)
        allowed_eva = approved_eva_unused_keys(
            {k: list(v.shape) for k, v in expected.items()},
            {k: list(v.shape) for k, v in state.items()},
            module=type(model).__module__, depth=len(getattr(model, "blocks", ())),
            width=getattr(model, "num_features", None))
        invalid_missing = [k for k in missing if not (is_composed and (k == "negative_tokens" or k.startswith("visual_encoder.")))]
        invalid_extra = set(unexpected) - ({"temp"} if is_composed else set()) - set(allowed_eva)
        report["checkpoint_loads"].append({"stage": type(model).__name__, "missing": missing,
                                           "unexpected": unexpected, "shape_mismatches": mismatch,
                                           "matched_count": len(expected.keys() & state.keys()),
                                           "approved_unused_eva_keys": allowed_eva,
                                           "eva_exception_reason": "Original pinned EVA has 39 blocks and no norm/head; the checkpoint also stores block 39, norm and head" if allowed_eva else None,
                                           "invalid_missing": invalid_missing, "invalid_unexpected": sorted(invalid_extra)})
        save(report_path, report)
        if mismatch or invalid_missing or invalid_extra:
            raise ValueError(f"Unapproved {type(model).__name__} state-dict incompatibility: "
                             f"missing={invalid_missing[:8]}, unexpected={sorted(invalid_extra)[:8]}, "
                             f"shape_mismatches={list(mismatch)[:8]}; full details in checkpoint_loads")
        return original_load(model, state, strict=strict, **kw)

    backbone_manifest = json.loads((args.persist / "environment_audit/general-backbone-assets.json").read_text())
    report["raw_backbone_checkpoint_layouts"] = {}
    for asset in backbone_manifest["assets"].values():
        path = Path(asset["path"])
        if not path.is_file() or checksum(path) != asset["sha256"]:
            raise ValueError(f"General backbone cache is missing or changed: {path}")
        print("Inspecting raw general checkpoint keys/shapes:", path.name, flush=True)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise ValueError(f"Unexpected checkpoint container: {path}")
        state = raw.get("model", raw)
        if not isinstance(state, dict):
            raise ValueError(f"Unexpected checkpoint state container: {path}")
        report["raw_backbone_checkpoint_layouts"][path.name] = {
            "container_keys": list(raw.keys()) if "model" in raw else "flat_state_dict",
            "tensor_layouts": {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                               for k, v in state.items() if isinstance(v, torch.Tensor)},
            "non_tensor_keys": [k for k, v in state.items() if not isinstance(v, torch.Tensor)],
        }
        del state, raw
        gc.collect()
        save(report_path, report)
    import yaml
    config = yaml.safe_load((root / "lavis/configs/models/blip2/blip2_pretrain.yaml").read_text())["model"]
    if config.get("load_finetuned", True) or config.get("finetuned"):
        raise ValueError("Finetuned initialization is forbidden")
    general_url = "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth"
    if config.get("pretrained") != general_url or general_url not in backbone_manifest["assets"]:
        raise ValueError("General-purpose initialization URL changed")
    config["pretrained"] = backbone_manifest["assets"][general_url]["path"]
    config["vit_precision"] = "fp32"
    config["freeze_vit"] = True
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    print("Constructing original ConeSep on CPU from audited general weights...", flush=True)
    torch.nn.Module.load_state_dict = checked_load
    try:
        model = cls.from_config(config)
    finally:
        torch.nn.Module.load_state_dict = original_load
    if not any(r.get("stage") == type(model.visual_encoder).__name__ and r.get("matched_count", 0) > 0 for r in report["checkpoint_loads"]):
        raise ValueError("No audited vision checkpoint load was observed")
    model.prompt_load()
    if any(p.requires_grad for p in model.visual_encoder.parameters()):
        raise ValueError("Original frozen vision encoder strategy was not retained")
    if tuple(model.negative_tokens.shape) != (1, 32, 768):
        raise ValueError(f"Unexpected negative prompt dimensions: {model.negative_tokens.shape}")
    report["parameters"] = {k: {"shape": list(p.shape), "trainable": p.requires_grad} for k, p in model.named_parameters()}
    report["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["total_parameters"] = sum(p.numel() for p in model.parameters())
    report["model_initialization_verified"] = True
    save(report_path, report)

    return model


def smoke(args, report, report_path):
    import torch
    model = initialize_model(args, report, report_path)
    root = args.project / "third_party/ConeSep"
    from zsconesep.data import SourceTriplets
    source_manifest = json.loads((args.persist / "manifests/combined-seed42/source_train.json").read_text())
    if source_manifest.get("role") != "source_train":
        raise ValueError("Only source training data may be used for this smoke")
    prep_spec = importlib.util.spec_from_file_location("conesep_original_preprocessing", root / "data_utils.py")
    prep = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep)
    data = SourceTriplets(source_manifest, args.images, prep.targetpad_transform(1.25, 224))
    if len(data) < 2:
        raise ValueError("Need at least two valid source training triplets")
    batch = [data[0], data[1]]
    from lavis.processors.blip_processors import BlipCaptionProcessor
    caption = BlipCaptionProcessor()
    device = torch.device(getattr(args, "accelerator", "tpu"))
    torch.set_float32_matmul_precision("highest")
    print(f"Moving original model to one {device} device, explicit FP32 variant...", flush=True)
    model = model.to(device)
    samples = {"image": torch.stack([r["image"] for r in batch]).to(device),
               "target": torch.stack([r["target"] for r in batch]).to(device),
               "text_input": [caption(r["text_input"]) for r in batch]}
    report["source_sample_ids"] = [r["uid"] for r in batch]
    report["source_manifest_sha256"] = checksum(args.persist / "manifests/combined-seed42/source_train.json")
    from zsconesep.data import resolve_image
    report["source_sample_image_sha256"] = {row[key]: checksum(resolve_image(args.images, row[key]))
                                            for row in source_manifest["triplets"][:2] for key in ("reference", "target")}
    report["seed"] = 42
    report["physical_batch_size"] = report["per_device_batch_size"] = 2
    report["precision"] = "fp32_cuda_candidate" if device.type == "cuda" else "fp32_native_candidate"
    report["device"] = str(device)
    report["phases"] = []
    for phase, warmup in [("NBL", True), ("BTU", False)]:
        print(f"{phase}: original forward/backward, batch=2; no optimizer step", flush=True)
        started = time.monotonic()
        model.train()
        model.zero_grad(set_to_none=True)
        losses = model(samples, device, warmup, .5, .5, .5, .8)
        total = sum(losses.values())
        if not bool(torch.isfinite(total).detach().cpu().item()):
            raise ValueError(f"Nonfinite {phase} loss; no equation or labels were silently corrected")
        total.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all().cpu().item()):
            raise ValueError(f"Missing/nonfinite {phase} gradients")
        if model.negative_tokens.grad is None:
            raise ValueError(f"No negative-prompt gradient in {phase}")
        report["phases"].append({"phase": phase, "losses": {k: v.detach().cpu().item() for k, v in losses.items()},
                                 "elapsed_seconds": time.monotonic()-started, "finite_gradients": True})
        save(report_path, report)
    model.eval()
    with torch.no_grad():
        query = model.extract_retrieval_compose(samples["image"], samples["text_input"])
        target = model.extract_retrieval_target(samples["target"])
        if tuple(query.shape) != (2, 1, 1, 256) or tuple(target.shape) != (2, 256, 32):
            raise ValueError(f"Unexpected retrieval dimensions: {query.shape}, {target.shape}")
        scores = torch.matmul(query, target).squeeze().max(-1)[0]
        if tuple(scores.shape) != (2, 2) or not bool(torch.isfinite(scores).all().cpu().item()):
            raise ValueError("Retrieval similarity dimensions/values failed")
    report.update({"query_shape": list(query.shape), "target_shape": list(target.shape),
                   "similarity_shape": list(scores.shape), "model_forward_backward_verified": True,
                   "optimizer_updates": 0, "benchmark_results": False,
                   "HBM_measurement": "not implemented; no memory-fit claim beyond this actual single-batch attempt"})
    if device.type == "cuda":
        from zsconesep import runtime as rt
        report["runtime"] = rt.runtime_inventory("cuda")
        report["accelerator_memory_bytes"] = rt.memory_inventory("cuda")
        report.pop("HBM_measurement", None)
    print(f"Actual ConeSep {device} smoke passed for this explicit FP32 candidate.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=["tpu", "cuda"], default="tpu")
    parser.add_argument("--stage", choices=["audit", "fetch-bert", "smoke"], default="audit")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--persist", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("/content/laion-data/laion_cir_combined"))
    args = parser.parse_args()
    args.project, args.persist = args.project.resolve(), args.persist.resolve()
    import sys
    sys.path.insert(0, str(args.project / "src"))
    report_path = args.persist / ("environment_audit/real-model-smoke-cuda.json" if args.accelerator == "cuda" else "environment_audit/real-model-smoke.json")
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report.update({"requested_stage": args.stage, "stage_status": "started"})
    report["smoke_program_sha256"] = checksum(Path(__file__))
    report["accelerator"] = args.accelerator
    if args.accelerator == "cuda" and args.stage == "smoke":
        report["bert"] = json.loads((args.persist / "environment_audit/bert-assets.json").read_text())
    if args.stage == "smoke":
        report.update({"model_initialization_verified": False, "model_forward_backward_verified": False})
    if args.stage == "audit":
        report.pop("bert", None)
    try:
        root = args.project / "third_party/ConeSep"
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if actual != PIN:
            raise ValueError(f"Wrong upstream revision: {actual}")
        status = subprocess.run(["git", "-c", "core.filemode=false", "diff", "--quiet", "HEAD"], cwd=root)
        if status.returncode != 0:
            raise ValueError("Upstream tracked files differ; preserve and inspect before model execution")
        if args.stage == "audit":
            audit(args, report)
        elif args.stage == "fetch-bert":
            if "bert" not in report:
                raise ValueError("Run and review the audit stage first")
            fetch_bert(args, report)
        else:
            smoke(args, report, report_path)
        report["stage_status"] = "passed"
        report.pop("failure_traceback", None)
    except Exception:
        report["stage_status"] = "failed"
        report["failure_traceback"] = traceback.format_exc()
        raise
    finally:
        save(report_path, report)
        print("Report:", report_path, flush=True)


if __name__ == "__main__":
    main()
'''
import hashlib
import subprocess
from datetime import datetime, timezone

program_bytes = SMOKE_PROGRAM.lstrip("\n").encode()
assert hashlib.sha256(program_bytes).hexdigest() == "8f2582e40b865064690ef994e131c338cf3d2eadf389c4e91312511f39b5eed9", "Embedded smoke program changed; regenerate from the maintained script"
# Keep the maintained project helper identical for later training/evaluation gates.
maintained_script = PROJECT / "scripts/tpu_model_smoke.py"
if not maintained_script.exists() or maintained_script.read_bytes() != program_bytes:
    temporary = maintained_script.with_suffix(".py.sync-partial")
    temporary.write_bytes(program_bytes)
    temporary.replace(maintained_script)
runtime_script = Path("/tmp/zero_shot_conesep_real_model_smoke.py")
runtime_script.write_bytes(program_bytes)
assert STAGE in {"audit", "fetch-bert", "smoke"}
if STAGE == "smoke":
    assert IMAGES.is_dir(), "Source images are absent from this runtime; re-extract the source archive from notebook01"
logs = PERSIST / "environment_audit"
logs.mkdir(parents=True, exist_ok=True)
log_path = logs / f"real-model-{STAGE}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.log"
command = [sys.executable, "-u", str(runtime_script), "--stage", STAGE,
           "--project", str(PROJECT), "--persist", str(PERSIST), "--images", str(IMAGES)]
print("Running stage:", STAGE, flush=True)
with log_path.open("w") as log:
    with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        returncode = process.wait()
print("Stage exit code:", returncode)
print("Log:", log_path)
if returncode:
    raise subprocess.CalledProcessError(returncode, command)
