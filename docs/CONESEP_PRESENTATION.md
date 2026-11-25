---
marp: true
theme: default
paginate: true
size: 16:9
math: mathjax
style: |
  section { font-size: 27px; }
  h1 { font-size: 40px; }
  h2 { font-size: 33px; }
  table { font-size: 23px; }
  footer { font-size: 15px; }
footer: 'ConeSep paper review · External pseudo-triplet transfer study'
---

# ConeSep

## Robust composed image retrieval under noisy supervision

**Paper review and external pseudo-triplet transfer pilot**

Paper: *Cone-based Robust Noise-Unlearning Compositional Network for Composed Image Retrieval*

Zixu Li, Yupeng Hu, Zhiwei Chen, Mingyu Zhang, Zhiheng Fu and Liqiang Nie

arXiv:2604.20358v1 · 22 April 2026

<!--
Speaker notes: This presentation separates three sources of evidence: the original
paper, existing local supervised reference experiments, and our completed LAION-only
zero-shot pilot. The original paper is a supervised CIR method. Our project changes
the source training and checkpoint-selection protocol, not the ConeSep architecture.
Primary source: ../paper.pdf, title page.
-->

---

# 1. What is composed image retrieval?

Retrieve an image using **a reference image and an instruction**.

```text
Reference image       Modification text          Desired target
 A black dress     +  “Make it red, keeping   →   A red dress with
                       the same style”           a similar style
```

- Preserve the relevant attributes of the reference.
- Change the attributes specified by the text.
- Rank images from a candidate gallery.

*Illustrative example, not an experimental prediction.*

<!--
Speaker notes: Unlike ordinary text-to-image retrieval, the query combines two
modalities. A high-quality result must satisfy both the preserved reference
attributes and the requested change. Source: paper §1 and §3.1.
-->

---

# 2. Why can training triplets be unreliable?

Training uses **(reference image, modification text, target image)**.

| Triplet type | What happens? |
|---|---|
| Clean | The target satisfies the reference and modification |
| Partial match | Only part of the combined request is satisfied |
| Hard noisy | Images look similar, but the requested edit is incorrect |

**Visual similarity can hide an incorrect modification.**

Source: paper Figure 1 and §1–2.

<!--
Speaker notes: The paper calls this Noisy Triplet Correspondence (NTC). Do not
equate every difficult triplet with a corrupted annotation: some are valid hard
examples. The problem is deciding which apparent correspondences to trust.
Suggested visual: Figure 1(a) from the supplied PDF, retaining attribution.
-->

---

# 3. Three challenges identified by the paper

| Challenge | Consequence |
|---|---|
| Modality suppression | Image similarity hides textual mismatch |
| Negative anchor deficiency | Detecting a bad match does not specify where to move it |
| Unlearning backlash | Correcting noisy matches can disturb clean representations |

**A small training loss does not reliably identify a clean triplet.**

Source: paper Figure 1(b) and §1–2.

<!--
Speaker notes: Explain the difference between rejecting a match and learning a
useful alternative direction. This motivates the three corresponding modules.
-->

---

# 4. ConeSep: three connected mechanisms

| Mechanism | Role |
|---|---|
| **GFQ**: Geometric Fidelity Quantization | Estimate which correspondences are unreliable |
| **NBL**: Negative Boundary Learning | Learn explicit negative compositions |
| **BTU**: Boundary-based Targeted Unlearning | Guide corrections while retaining retrieval learning |

```text
BLIP-2 features → fidelity estimation + negative anchors
                         ↓
              guided noise-robust training
                         ↓
                query-to-gallery retrieval
```

Source: paper Figure 2 and §3.

<!--
Speaker notes: This is a conceptual overview rather than an exact operation order
for every branch. Warm-up and later training use different objectives. Suggested
visual: Figure 2 from the supplied PDF, retaining attribution.
-->

---

# 5. Backbone and retrieval features

- BLIP-2 with an EVA visual encoder and Q-Former.
- The positive path combines reference-image and modification-text features.
- The target path encodes gallery images.
- Projection heads place both in a shared retrieval space.

In the inspected implementation:

**Query:** one 256-dimensional vector.
**Gallery image:** 32 vectors, each 256-dimensional.

Similarity is the maximum dot product over the gallery query tokens.

<!--
Speaker notes: Distinguish implementation details from the paper's generic feature
notation. The visual encoder is frozen in our construction. Retrieval features are
normalized, so the dot products act as cosine similarities. Sources: paper §3.1;
docs/PAPER_ANALYSIS.md, Architecture and diagrams; pinned upstream retrieval code.
-->

---

# 6. GFQ: estimate correspondence fidelity

- Estimate a background similarity boundary using Gaussian random inputs.
- Compare observed query–target similarity with that boundary.
- Assign fidelity values and identify likely noisy correspondences.

**Intuition:** assess a match relative to the feature space’s background similarity.

**Implementation caveat:** the printed fidelity equation and released code differ.

Source: paper §3.2, Eqs. 2–3; project equation-to-code audit.

<!--
Speaker notes: The paper motivates this through the geometric cone effect.
Do not present a guessed corrected equation as the published method. The release
normalizes positive excess and uses a nonmonotone polynomial; omega controls a
selected fraction in code, rather than the paper's stated threshold interpretation.
See appendix slide for details. Fidelity is a heuristic, not a calibrated probability.
-->

---

# 7. NBL: learn a negative composition

A learned negative prompt creates an additional composition feature.

- **Target-oriented constraint:** discourage its match with the original target.
- **Query-oriented constraint:** separate it from the positive composition.
- **Robust retrieval objective:** continue learning useful positive retrieval.

**Purpose:** provide an explicit anchor for correcting noisy associations.

Source: paper §3.3, Eqs. 4–8.

<!--
Speaker notes: A negative composition is a learned feature, not a generated image
or a guarantee of logical negation. Approximate orthogonality does not establish
semantic negation. The project preserves the upstream loss behavior and records
its differences from the paper rather than silently changing equations.
-->

---

# 8. BTU: guide corrections through transport

- Construct costs over positive targets and negative anchors.
- Mask selected assignments according to fidelity decisions.
- Solve entropy-regularized optimal transport using Sinkhorn iterations.
- Combine transport-based supervision with hard assignments.
- Apply a KL-based learning objective alongside retrieval learning.

**Intended effect:** make corrective updates more controlled than simply pushing away.

Source: paper §3.4, Eqs. 9–13 and Appendix A.

<!--
Speaker notes: The paper describes a batch-by-twice-batch assignment problem.
Its intended mask and the released implementation differ, particularly in the
negative destination columns. This slide presents the paper's design intent;
our zero-shot experiment uses the original released loss path. "Unlearning" here
means noise-robust training, not certified data deletion or retraining equivalence.
-->

---

# 9. Training and inference are different

| Stage | Operations |
|---|---|
| Warm-up | Retrieval learning and negative-boundary learning |
| Later training | Fidelity-based selection and transport-guided correction |
| Inference | Encode the query and gallery; compute similarities; rank |

**No optimal-transport solve is needed at inference.**

The inspected upstream trainer uses **two warm-up epochs**.

Source: paper Algorithm 1 and upstream trainer audit.

<!--
Speaker notes: Warm-up length is an implementation detail verified from the
upstream trainer; do not attribute a specific two-epoch value to the paper's
symbolic algorithm. Negative anchors serve training, while inference uses the
positive composed-query and target-image paths.
-->

---

# 10. Benchmarks and evaluation

| Benchmark | Retrieval setting | Main metrics |
|---|---|---|
| FashionIQ | Dress, shirt and toptee edits | R@10, R@50 and AVG |
| CIRR | General scenes and relational edits | Global recall and subset recall |

**R@K:** percentage of queries whose annotated target appears in the top K.

**FashionIQ AVG:** average the three categories at each cutoff, then average R@10 and R@50.

The paper’s FashionIQ main results use validation; its CIRR main results use test.

<!--
Speaker notes: These are retrieval recall metrics, not classification accuracy.
For CIRR, the primary combined metric is (R@5 + subset R@1)/2. Dataset-wide
counts quoted in a paper are not evidence of what was available on our server.
Source: paper experimental setup and Tables 1–2.
-->

---

# 11. Published results: noise robustness

**Paper-reported results; not our experiments. All values are percentages.**

| Injected noise | FashionIQ AVG: ConeSep / TME | CIRR combined: ConeSep / TME |
|---|---:|---:|
| 0% | 65.73 / 65.09 | 82.34 / 82.01 |
| 20% | 64.97 / 63.97 | 80.43 / 79.74 |
| 50% | 63.77 / 61.86 | 78.75 / 77.71 |
| 80% | 59.77 / 57.63 | 76.38 / 74.58 |

ConeSep exceeds TME on these reported summary metrics at every listed noise level.

Source: paper Tables 1–2.

<!--
Speaker notes: Do not generalize this to outperforming every method on every
metric: HABIT's CIRR combined score at 50% noise is 78.87, above ConeSep's 78.75.
The main paper studies supervised robustness to simulated correspondence noise,
not cross-benchmark zero-shot transfer.
-->

---

# 12. What do the ablations support?

**Paper-reported FashionIQ means at 20% injected noise:**

| Variant | R@10 | R@50 |
|---|---:|---:|
| Full ConeSep | 54.93 | 75.01 |
| Without fidelity | 53.42 | 74.09 |
| Without unlearning | 53.13 | 74.02 |
| Without robust ranking | 52.31 | 73.39 |

The reported ablations support contributions from multiple components.

Source: paper Table 3.

<!--
Speaker notes: These ablations belong to the paper's own training regime. They
do not predict that the same components will improve a tiny external-source
training run. The project's matched pilot tests that separate transfer question.
-->

---

# 13. Strengths and limits of the paper

**Strengths**

- Addresses textual mismatch hidden by visual similarity.
- Connects noise detection, negative anchors and guided correction.
- Reports experiments across several synthetic noise levels.

**Limits**

- Synthetic shuffle noise does not cover every real annotation error.
- Fidelity decisions and negative anchors remain heuristic.
- Paper/code discrepancies complicate reproduction.
- The paper does not establish zero-shot generalization or certified unlearning.

<!--
Speaker notes: This is our critical analysis, not an additional experimental
claim. The main result is a noise-robust supervised retrieval method. Its
external-source transfer behavior needs separate empirical evidence.
-->

---

# 14. Our extension: external pseudo-triplet training

**Research question:** does ConeSep improve transfer to FashionIQ when trained only on external pseudo-triplets?

| Original supervised setup | Our benchmark zero-shot setup |
|---|---|
| FashionIQ/CIRR training triplets | LAION-CIR-Combined pseudo-triplets |
| Target-benchmark validation | LAION source validation |
| Target-trained retrieval | Transfer to FashionIQ without fine-tuning |

**We changed the training protocol, not the ConeSep architecture.**

<!--
Speaker notes: This is the start of the project-specific section; it is not a
claim made by the original paper. Pseudo-triplets still supply supervision, so
the accurate description is pseudo-supervised source training with zero-shot
transfer to the target benchmark. It is not training without any supervision.
Source: docs/COMPARISON_ZERO_SHOT.md and docs/EXPERIMENT_PROTOCOL.md.
-->

---

# 15. Two models under matched source conditions

| Model | Training objective |
|---|---|
| BLIP-2 CIR baseline | Standard symmetric in-batch contrastive learning |
| ConeSep | Original GFQ, negative prompts, NBL, robust loss and BTU |

Shared controls:

- General BLIP-2 initialization; no target-supervised weights.
- Same screened LAION split, seed, preprocessing and training budget.
- Same physical batch size and target evaluation procedure.
- Checkpoint selection uses **LAION validation R@10 only**.

<!--
Speaker notes: The baseline uses max-over-gallery-token logits and symmetric
cross entropy. It does not call ConeSep's training forward path and does not use
negative prompts, GFQ or transport. ConeSep keeps its two-epoch NBL warm-up.
Loss values across these two objectives are not directly comparable.
-->

---

# 16. Data compatibility and zero-shot safeguards

- FashionIQ validation annotations matched the pinned official reference.
- All **15,415 unique validation gallery images** decoded successfully.
- Image-only screening found **zero exact byte/RGB matches** with retained source images.
- Conservatively excluded all heuristic near-match candidates before source splitting.
- FashionIQ captions and relevance labels did not shape source training or checkpoint selection.

**Scope:** FashionIQ validation transfer; foundation-pretraining overlap remains unknown.

<!--
Speaker notes: The screen excluded 1,127 source images involved in 14,549
radius-4 dHash candidate pairs, removing 1,232 triplets. These are conservative
exclusions, not confirmed semantic duplicates. The resulting source manifests
contain 27,668 training and 3,074 validation triplets. Screening is heuristic
and does not certify CIRR, full FashionIQ, or the BLIP-2 pretraining corpus.
Category overlap is allowed: this is benchmark-level, not class-disjoint zero-shot.
Source: environment audit and frozen source-screen artifacts documented in
docs/COMPARISON_ZERO_SHOT.md.
-->

---

# 17. Completed pilot: experimental settings

| Setting | Both source-trained models |
|---|---|
| Training subset | 128 screened LAION triplets |
| Training duration | 4 epochs; 256 updates per model |
| Source validation | All 3,074 validation triplets |
| Seed / physical batch / accumulation | 42 / 2 / 1 |
| Learning rate / precision | 1e-5 / FP32 |
| Hardware | One Quadro RTX 5000, physical GPU 1 |
| Evaluation | Full FashionIQ validation galleries |

**This is a small engineering pilot, not a full-data paper reproduction.**

<!--
Speaker notes: Physical contrastive candidate count is two. Gradient accumulation
does not expand that candidate set. No additional corruption was injected;
natural pseudo-triplet noise is unknown. Both models completed training and all
six category evaluations. CPU/CUDA verification included 77 server tests and
real model forward/backward checks; synthetic tests are not experiments.
-->

---

# 18. Our zero-shot FashionIQ validation results

**Completed pilot; recall values are percentages.**

| Category | Baseline R@10 | ConeSep R@10 | Baseline R@50 | ConeSep R@50 |
|---|---:|---:|---:|---:|
| Dress | 27.91 | 19.43 | 48.83 | 37.98 |
| Shirt | 30.57 | 21.39 | 49.90 | 38.52 |
| Toptee | 33.20 | 25.80 | 53.65 | 45.84 |
| **Mean** | **30.56** | **22.21** | **50.79** | **40.78** |

**AVG: baseline 40.68%; ConeSep 31.50%.**

Source: frozen-checkpoint FashionIQ validation outputs, 25 November 2026.

<!--
Speaker notes: Both checkpoints were selected using LAION validation and frozen
before target evaluation. All categories use the same selected checkpoint for
each model. These are not official FashionIQ test scores. Exact values and
source hashes are in ../results/supervised-zero-shot-report/combined.json.
-->

---

# 19. What did the pilot show?

**ConeSep underperformed the matched baseline in this run.**

| Metric | ConeSep − baseline |
|---|---:|
| Mean R@10 | −8.35 percentage points |
| Mean R@50 | −10.01 percentage points |
| AVG | −9.18 percentage points |

- The pipeline demonstrates executable external-source transfer.
- It does **not** demonstrate a ConeSep improvement.
- One tiny, single-seed pilot cannot establish general superiority or failure.

<!--
Speaker notes: Possible explanations include the limited training budget, tiny
physical candidate set, pseudo-triplet noise characteristics and upstream
implementation behavior. These are hypotheses, not findings of a diagnostic
experiment. Do not change settings or select checkpoints using these target
scores while continuing to claim the same untouched zero-shot protocol.
-->

---

# 20. Existing supervised references on the server

**Local experiments, not published paper results.**

| Run | Model | Mean R@10 | Mean R@50 | AVG |
|---|---|---:|---:|---:|
| Supervised v1 | No-targeted-unlearning control | 40.08 | 61.26 | 50.67 |
| Supervised v1 | ConeSep variant | 40.49 | 63.27 | 51.88 |
| Supervised v2 | No-targeted-unlearning control | 43.97 | 66.56 | 55.27 |
| Our zero-shot pilot | Contrastive baseline | 30.56 | 50.79 | 40.68 |
| Our zero-shot pilot | Original-loss ConeSep | 22.21 | 40.78 | 31.50 |

**Cross-protocol differences are descriptive, not a controlled zero-shot penalty.**

<!--
Speaker notes: v1 uses 18,000 FashionIQ triplets, five epochs, batch four,
AMP and 20% nominal injected shuffle noise. v2 uses 15 epochs and batch eight;
its ConeSep final result was unavailable in the imported snapshot. v1 ConeSep
improves AVG by 1.21 percentage points over its own control.
The supervised control retains robust, query-oriented and target-oriented losses;
it is not our plain contrastive baseline. The supervised ConeSep is a separate
shape-safe reimplementation with numerical guards. Cross-implementation numerical
parity and historical input-byte equivalence have not been established.
Sources: paper_server_v1/v2 final_metrics.json, experiment_design.json and
environment.json, archived in the combined report's source-evidence.json.
-->

---

# 21. Conclusions and next experiments

- The paper proposes a coherent approach to noisy supervised CIR.
- Our project adapts its training to external pseudo-triplets and source-only selection.
- In the completed pilot, standard contrastive learning transferred better.
- A larger matched source-training budget and multiple seeds are needed for stronger conclusions.
- Diagnose numerical behavior and report separately named variants before changing any equations.

**Retain the negative result: it is evidence about this setting.**

<!--
Speaker notes: Additional experiments are proposed, not completed or automatically
authorized. Source data and source validation must drive future tuning. Because
the FashionIQ validation scores have now been observed, disclose any subsequent
target-informed changes as development; reserve an untouched evaluation for a
fresh confirmatory claim. Do not promise larger training will reverse the result.
-->

---

# Appendix A. Paper–code discrepancies

| Topic | Audit observation |
|---|---|
| Fidelity | Printed polynomial and threshold differ from the release |
| Query constraint | Release tensor broadcasting differs from paired similarity |
| Transport routing | Release routes selected rows to the last negative column |
| Soft supervision | Additional softmax changes masked-label probabilities |

The zero-shot ConeSep run preserves original loss behavior.

**A correction must be named, tested and reported as a distinct variant.**

<!--
Speaker notes: This is an audit summary rather than evidence that a particular
discrepancy caused our performance gap. Consult docs/PAPER_ANALYSIS.md for exact
equation mappings and numerical edge cases. We did not silently replace the
paper or upstream implementation with a guessed interpretation.
-->

---

# Appendix B. Evidence and references

1. [Supplied ConeSep paper](../paper.pdf), arXiv:2604.20358v1; Figure 1–2, §3, Tables 1–3, Appendix A.
2. [Official ConeSep repository](https://github.com/iLearn-Lab/CVPR26-ConeSep), pinned at `bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b`.
3. [Paper/code analysis](PAPER_ANALYSIS.md) and [experiment protocol](EXPERIMENT_PROTOCOL.md).
4. [Zero-shot comparison protocol](COMPARISON_ZERO_SHOT.md).
5. [Combined results report](../results/supervised-zero-shot-report/comparison.html) and [CSV](../results/supervised-zero-shot-report/combined.csv).
6. [Result provenance and checks](../results/supervised-zero-shot-report/combined.json) and [archived source metadata](../results/supervised-zero-shot-report/source-evidence.json).

<!--
Speaker notes: The local PDF is the primary paper source. The result files are
generated experimental artifacts and should not be committed as source code.
Links to them require the local artifact directory to accompany this deck.
This Markdown is formatted for Marp; horizontal rules separate slides. HTML
comments hold presenter notes. The paper itself has not been modified.
-->
