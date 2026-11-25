# Consolidated notebook02 compatibility candidate

Notebook02 now uses one dependency-installation/import-check cell rather than
accumulating separate diagnostics. Prior notebook contents and outputs were
preserved in ignored `results/notebook02_before_consolidation.ipynb` locally.
Reopen the updated notebook in VS Code to use the consolidated cells.

The native TPU arithmetic probe and 29 utility tests passed in user-supplied
Colab outputs. General BLIP-2 initialization YAML and source pin were inspected
there. These observations do not establish real-model TPU forward/backward.

Observed dependency versions were consolidated. The candidate fixes Transformers
to 4.57.6 (the user's constrained pip dry-run resolved its wheels), with matching
huggingface-hub 0.36.2 and tokenizers 0.22.2. Accelerator packages and NumPy are
constrained to the runtime's installed versions. scikit-learn is included because
the core ConeSep module directly imports sklearn.cluster.KMeans.

The original model expects three helpers in transformers.modeling_utils:
apply_chunking_to_forward, find_pruneable_heads_and_indices and prune_linear_layer.
Transformers 4.57.6 provides their official implementations in pytorch_utils.
The fresh import-check subprocess explicitly aliases those implementations into
the old module namespace only where absent. No helper implementation is copied
or rewritten, and upstream source/model equations are not changed.

Sources:
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/pytorch_utils.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/modeling_utils.py

This shim applies only inside the import-check subprocess. It is not a permanent
patch or a working model/training loader. Remaining legacy API errors must be
investigated rather than masked; installation resolution alone is not runtime
or numerical validation. Full LAVIS eager imports may still require other packages
or explicit compatibility changes. Such errors are printed in full and saved.

The cell runs with Hugging Face offline flags and never constructs the model or
downloads weights. Artifacts are results/notebook02-install-report.json,
results/tpu-stack-constraints.txt and results/model-import-compatibility.json.
No installation or real model import was executed locally; local validation
checked notebook Python syntax and the embedded subprocess program syntax.
