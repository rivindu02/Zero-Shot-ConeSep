# Zero-Shot ConeSep project rules

- Preserve paper.pdf intact. Read docs/PAPER_ANALYSIS.md, CODEBASE_ANALYSIS.md,
  KNOWN_ISSUES.md, and EXPERIMENT_PROTOCOL.md before model changes.
- Reuse the official BLIP-2/Q-Former ConeSep model. Retain GFQ, NBL, BTU,
  negative prompts, robust contrastive loss, warm-up and retrieval. No TransAgg
  integration, alternate backbone, extra neural modules, or invented results.
- Primary execution target is free Colab TPU, with Linux CUDA as a reference.
  Probe the actual runtime; never assume CUDA or a particular TPU generation.
  Do not call a notebook TPU-compatible until its real-model forward/backward
  and numerical parity have run on TPU. Keep CPU utilities usable without torch.
- Source training and source validation are external LAION-CIR only. FashionIQ
  and CIRR cannot influence gradients, thresholds, tuning, stopping or checkpoint
  selection. Offline contamination screening may use target image fingerprints,
  never target captions/labels to shape source training.
- Use one source-selected checkpoint for both target benchmarks. General BLIP-2
  initialization only for zero-shot; supervised checkpoints are separate.
- Record commit hashes, checkpoint provenance, all key/shape mismatches, seeds,
  dataset hashes, corruption masks, batch size, precision and runtime versions.
- Never silently fix paper/code discrepancies. Keep upstream untouched and put
  proposed corrections in separately named configurations with explicit tests.
- No expensive training or large asset downloads without reporting size and
  necessity. Never commit data, weights, secrets or generated experiment outputs.
- Resume needs optimizer, scheduler, scaler, RNG, sampler/progress, configuration,
  initialization metadata and source validation state; use atomic writes.
- Gradient accumulation does not enlarge contrastive/OT candidate sets. Report
  physical in-batch and per-device batch sizes independently.
- Preserve upstream licenses and attribution. Dataset availability, counts and
  licenses must be measured/verified, not inferred from another project's README.
- Test data and numerical utilities on CPU. Synthetic tests are never experiments.
- Report actual passed/skipped/blocked checks and the next runnable command.
