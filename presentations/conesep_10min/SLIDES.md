# Zero-shot transfer with ConeSep

10-minute presentation. Figures and published results are attributed to Li et al.; local experiment results are labelled separately.

---

## 1. Zero-shot transfer with ConeSep

0:00–0:25 · 25 seconds

COMPOSED IMAGE RETRIEVAL  /  EXTERNAL-SOURCE TRANSFER

Zero-shot transfer
with ConeSep

External pseudo-triplets for retrieval
without target-benchmark training

Paper review and controlled transfer experiment

November 2026

---

## 2. Composed image retrieval

0:25–1:10 · 45 seconds

Problem

Composed image retrieval: reference image + modification text → target image.

![paper_fig9_fashioniq](assets/paper_fig9_fashioniq.png)

Example from the paper

Success requires both visual preservation and textual compliance.

---

## 3. From target supervision to zero-shot transfer

1:10–2:00 · 50 seconds

Contribution

Adapt the training and checkpoint-selection protocol while retaining the ConeSep backbone.

Target-supervised training

External-source transfer

FashionIQ training triplets
Target-trained model
FashionIQ evaluation

LAION pseudo-triplets
Source-selected model
FashionIQ evaluation

FashionIQ is held out of gradients, tuning, stopping decisions
and checkpoint selection.

---

## 4. Why noisy triplets are difficult

2:00–2:45 · 45 seconds

Motivation

Pseudo-triplets can contain imperfect correspondence—the paper's core motivation.

![paper_fig1_triplets](assets/paper_fig1_triplets.png)

Modality suppression

Images hide the
text mismatch.

Missing negative anchors

Where should a wrong
match move?

Unlearning backlash

Corrections can disturb
clean representations.

---

## 5. ConeSep: three mechanisms

2:45–3:45 · 60 seconds

Method

BLIP-2 / EVA / Q-Former backbone. The additional mechanisms act during training.

![paper_fig2_architecture](assets/paper_fig2_architecture.png)

GFQ

Estimate correspondence
fidelity

NBL

Learn negative
composition anchors

BTU

Guide corrective
updates with transport

---

## 6. Training objectives

3:45–4:40 · 55 seconds

Method

At retrieval: s(q, g) = maxₖ qᵀgₖ, with 32 normalized gallery query tokens.

Contrastive baseline

![equation_similarity](assets/equation_similarity.png)

![equation_baseline](assets/equation_baseline.png)

Ordinary in-batch negatives.
No GFQ, negative prompts or BTU.

ConeSep — later stage

![equation_conesep](assets/equation_conesep.png)

![equation_transport](assets/equation_transport.png)

P: transport assignments; C: costs
H: entropy; y: paired-target labels
τ: temperature

---

## 7. Evidence from the original paper

4:40–5:30 · 50 seconds

Published evidence

Published supervised FashionIQ results—separate from our experiments.

![paper_noise_robustness](assets/paper_noise_robustness.png)

64.97%

ConeSep AVG
at 20% injected noise

Evidence for supervised
robustness. Transfer
remains a separate test.

---

## 8. Dataset checks and evaluation scope

5:30–6:15 · 45 seconds

Data

Pinned FashionIQ validation annotations; the same full galleries for both models.

FashionIQ validation

Category

Gallery

Queries

Dress

3,817

2,017

Shirt

6,346

2,038

Toptee

5,373

1,961

15,415 unique images decoded and fingerprinted.

Source integrity

No exact byte or RGB matches.
Near-match candidates excluded.
3,074 source-validation queries.
Image-only screening before training.

Scope: FashionIQ validation.
Foundation-pretraining overlap is unknown.

---

## 9. Matched source-training experiment

6:15–7:10 · 55 seconds

Experiment

General BLIP-2 initialization; LAION-only training and checkpoint selection.

Setting

Both models

Training subset

128 triplets

Epochs / updates

4 / 256

Physical batch / seed

2 / 42

Precision / learning rate

FP32 / 1e−5

Source validation

3,074 queries

ConeSep training schedule

Epochs 1–2: NBL warm-up

128 optimizer updates

Epochs 3–4: BTU

128 unlearning updates

The selected checkpoint includes the completed BTU stage.

---

## 10. Zero-shot results on FashionIQ

7:10–8:15 · 65 seconds

Results

Validation recall; category means under identical source-training budgets.

![pilot_results](assets/pilot_results.png)

Observed difference

−9.18 pp

ConeSep minus baseline
in average recall

One seed
128 training examples

---

## 11. Supervised reference results

8:15–9:10 · 55 seconds

Context

Local ENTC experiments; these are not the paper's published scores.

Protocol / model

R@10

R@50

AVG

Supervised · no-unlearning control

40.08

61.26

50.67

Supervised · ConeSep variant

40.49

63.27

51.88

Zero-shot · contrastive baseline

30.56

50.79

40.68

Zero-shot · ConeSep

22.21

40.78

31.50

18,000 FashionIQ triplets × 5 epochs versus 128 LAION triplets × 4 epochs.
Different objectives, precision and checkpoint policies prevent a causal comparison.

---

## 12. What the pilot establishes

9:10–9:55 · 45 seconds

Conclusions

A completed external-source adaptation with a controlled zero-shot evaluation.

Training and evaluation completed

External pseudo-triplets, source-only selection and the full BTU stage.

ConeSep gains were not demonstrated

The contrastive baseline leads by 9.18 average-recall points in this pilot.

Stronger evidence requires a larger study

Match the source budget, use multiple seeds and diagnose numerical behavior.

---

## 13. Thank you

9:55–10:00 · 5 seconds

Thank you.

Questions and discussion

External pseudo-triplets for zero-shot composed image retrieval

---

## 14. Category-level results

Appendix — not part of the 10-minute talk

Appendix A

A single source-selected checkpoint per model is used across all categories.

Category

Baseline R@10

ConeSep R@10

Baseline R@50

ConeSep R@50

Dress

27.91

19.43

48.83

37.98

Shirt

30.57

21.39

49.90

38.52

Toptee

33.20

25.80

53.65

45.84

Mean

30.56

22.21

50.79

40.78

AVG = ½ × (category-mean R@10 + category-mean R@50).

---

## 15. Paper and implementation discrepancies

Appendix — not part of the 10-minute talk

Appendix B

The zero-shot ConeSep pilot preserves the original upstream loss behavior.

Topic

Observed discrepancy

Fidelity

Printed polynomial / threshold differs from released selection.

Query constraint

Released broadcasting differs from paired cosine similarity.

Transport mask

Selected rows route to the last negative column in the release.

Soft supervision

An extra softmax changes masked-label probabilities.

No discrepancy has been established as the cause of the pilot's performance gap.

---

## 16. Verification and limitations

Appendix — not part of the 10-minute talk

Appendix C

Passed: real CUDA forward/backward checks, 77 server tests, six target evaluations.

Recorded and checked

Initialization and code hashes
Frozen data / checkpoint identities
Complete NBL and BTU stages
Source-only model selection

Limits of this evidence

One seed; 128 source examples
Physical candidate set of two
Unknown foundation-data overlap
CIRR not evaluated

No certified forgetting claim. No official FashionIQ test score. No full-data performance claim.

---

## 17. References

Appendix — not part of the 10-minute talk

Appendix D

Paper, implementation and experimental evidence remain separate.

01  Li et al.  ConeSep.  arXiv:2604.20358v1, 22 April 2026.
      Figures 1, 2 and 9; §3; Tables 1–3; Appendix A.

02  Official implementation: github.com/iLearn-Lab/CVPR26-ConeSep
      Pinned commit: bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b

03  Local results: results/comparison/pilot/comparison.json
      Combined reference report: results/supervised-zero-shot-report/

04  Protocol and audit: docs/COMPARISON_ZERO_SHOT.md
      docs/PAPER_ANALYSIS.md · results/unlearning-stage-audit.json
