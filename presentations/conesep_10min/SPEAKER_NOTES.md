# Zero-shot transfer with ConeSep — 10-minute speaker script

13 main slides including Thank you · 600 seconds total · Appendix for questions only.

## 1. Zero-shot transfer with ConeSep

0:00–0:25 · 25 seconds

Our project asks whether ConeSep can transfer to FashionIQ without training on FashionIQ. We adapt a supervised noise-robust retrieval method to external pseudo-triplet training. I will explain the method, the safeguards behind our zero-shot claim, and the completed pilot. The contribution is the transfer protocol; an improvement is something the experiment must demonstrate.

Source: Li et al., arXiv:2604.20358v1 · Our LAION-only pilot, 25 Nov 2026

## 2. Composed image retrieval

0:25–1:10 · 45 seconds

A composed query has two parts. The reference supplies attributes to preserve, while the text specifies what should change. Here, the paper's FashionIQ example asks for a different colour, fit and sleeves. The upper row shows the paper's positive composed feature retrieving matching edits; the lower row illustrates its learned negative feature. These are the paper's qualitative examples, not predictions from our pilot. Our evaluation ranks the full category gallery and excludes the reference image.

Source: Paper Figure 9, FashionIQ panel · Images reproduced for research presentation

## 3. From target supervision to zero-shot transfer

1:10–2:00 · 50 seconds

The original paper trains with target-benchmark annotations. We instead train on LAION-CIR-Combined pseudo-triplets and select checkpoints using LAION validation only. FashionIQ is held out for retrieval evaluation. This is benchmark-level zero-shot transfer: the models may have seen clothing categories in general data, but they do not learn from FashionIQ training triplets. It remains pseudo-supervised learning on the source, not learning without supervision. We make no claim of a new architecture or of being the first method to study zero-shot CIR.

Source: Project experiment

## 4. Why noisy triplets are difficult

2:00–2:45 · 45 seconds

ConeSep targets noisy triplet correspondence. A partial match satisfies only part of the request. A hard noisy example can show very similar images even though the modification is wrong, making loss-based filtering unreliable. The paper identifies three challenges: visual features suppressing textual mismatch, an unclear direction for rejecting incorrect matches, and corrective updates harming nearby clean representations. LAION pseudo-triplets make this motivation relevant, but their true semantic noise rate is unknown. Relevance of the motivation does not guarantee a performance improvement.

Source: Paper Figure 1(a), §1–2 · LAION natural semantic noise is unmeasured

## 5. ConeSep: three mechanisms

2:45–3:45 · 60 seconds

The backbone is BLIP-2 with an EVA visual encoder and Q-Former. GFQ estimates a background similarity boundary and uses it to assess correspondence fidelity. NBL learns a negative composition through a learned prompt and query- and target-oriented constraints. BTU uses masked optimal transport to guide corrective supervision while retaining retrieval learning. The figure is the authors' architecture. Our run keeps the released ConeSep loss path rather than silently correcting paper-code discrepancies. At inference, both methods use the positive query and gallery features; there is no optimal-transport solve during retrieval.

Source: Paper Figure 2, §3.1–3.4 · Original loss path retained in our ConeSep arm

## 6. Training objectives

3:45–4:40 · 55 seconds

Both models share the positive feature paths and retrieve by maximum similarity over the target image's 32 query tokens. The baseline uses ordinary symmetric in-batch cross entropy over query-to-target scores. ConeSep adds its original robust objective, negative-boundary learning and later targeted unlearning. The displayed ConeSep objective summarizes the paper's later training stage; exact fidelity, transport masks and normalization differ in the release and are documented in our audit. The transport objective balances assignment cost and entropy. These objectives have different scales, so comparing their raw training losses would not measure retrieval quality.

Source: Baseline implementation · Paper Eqs. 9–13; displayed ConeSep equations summarize design intent

## 7. Evidence from the original paper

4:40–5:30 · 50 seconds

In the paper, ConeSep exceeds TME on FashionIQ AVG at each of the four reported injected-noise levels. The chart is redrawn directly from Table 1. At twenty percent noise the reported AVG is 64.97, compared with 63.97 for TME. This supports the authors' supervised noise-robustness claim. It does not establish external-source zero-shot performance, and it does not mean ConeSep wins every metric against every method. Our transfer experiment therefore needs its own baseline and evaluation.

Source: Li et al., Table 1 · Published percentages; chart redrawn from the supplied PDF

## 8. Dataset checks and evaluation scope

5:30–6:15 · 45 seconds

We checked the existing FashionIQ copy against pinned official validation annotations and strictly decoded all 15,415 unique gallery images. Before training, source images were screened against the validation galleries using byte, pixel and perceptual fingerprints. There were no exact matches; all heuristic near-match candidates were conservatively excluded, without calling them confirmed semantic duplicates. This left a frozen LAION source split. FashionIQ captions and relevance labels were not used to shape training. Screening is heuristic, and BLIP-2's original pretraining overlap remains unknown.

Source: FashionIQ audit + frozen image-screen report · Scope: FashionIQ validation only

## 9. Matched source-training experiment

6:15–7:10 · 55 seconds

The matched pilot uses 128 training triplets for four epochs, with seed forty-two and physical batch size two. Both models use FP32, the same source data and preprocessing, and source-validation R at ten to select checkpoints. Each completes 256 optimizer updates. For ConeSep, the first two epochs give 128 NBL warm-up updates, and the next two give 128 GFQ and BTU updates. The selected final-epoch checkpoint therefore includes unlearning. This confirms execution of the training mechanism, not certified data deletion or proven improvement. The physical candidate set is only two, an important limitation for contrastive and transport learning.

Source: Project experiment

## 10. Zero-shot results on FashionIQ

7:10–8:15 · 65 seconds

These are the completed zero-shot FashionIQ validation results. The baseline achieves mean R at ten of 30.56 and R at fifty of 50.79. ConeSep achieves 22.21 and 40.78. Their AVG scores are 40.68 and 31.50 respectively, a ConeSep-minus-baseline gap of minus 9.18 percentage points. ConeSep trails in all three categories. Both checkpoints were source-selected before target evaluation, and all six evaluations completed successfully. We should report this negative result directly: the pilot demonstrates a working transfer pipeline, but provides no evidence of a ConeSep gain. It is one seed and a tiny training subset, not a conclusion about every possible training regime.

Source: Completed frozen-checkpoint FashionIQ validation outputs · Recall %, not official test scores

## 11. Supervised reference results

8:15–9:10 · 55 seconds

For context, the completed supervised version-one pair trained on eighteen thousand FashionIQ triplets for five epochs with physical batch four and twenty percent nominal injected shuffle corruption. Its no-targeted-unlearning control obtains AVG 50.67, while its ConeSep variant obtains 51.88, a gain of 1.21 points within that pair. Our zero-shot pilot has a much smaller training budget and a different source distribution. The supervised control also retains robust and negative-query losses, and its ConeSep is a separate shape-safe implementation. Consequently, the gap between supervised and zero-shot rows is descriptive. We cannot attribute it solely to zero-shot transfer.

Source: Local paper_server_v1 final_metrics.json + experiment_design.json · Implementations differ

## 12. What the pilot establishes

9:10–9:55 · 45 seconds

The project contribution is a verified adaptation from target-supervised training to external pseudo-triplets, with source-only selection and a matched baseline. We completed warm-up, unlearning and held-out FashionIQ evaluation. In this pilot, the baseline transfers better, so a claim that ConeSep improves zero-shot retrieval would be unsupported. Next, a larger matched source budget, multiple seeds and source-side numerical diagnostics would provide stronger evidence. Any mathematical corrections must be separately named and tested. Because these FashionIQ validation scores are now observed, future target-informed changes must be disclosed and a fresh confirmatory evaluation preserved. The appendix contains exact category scores, equations and provenance.

Source: Project experiment

## 13. Thank you

9:55–10:00 · 5 seconds

Thank you. I welcome your questions.

Source: Zero-shot transfer with ConeSep

## 14. Category-level results

Appendix — not part of the 10-minute talk

Use the slide to answer questions; cite its source.

Source: Frozen pair: baseline b73ad2f17919… · ConeSep 5badb203908c…

## 15. Paper and implementation discrepancies

Appendix — not part of the 10-minute talk

Use the slide to answer questions; cite its source.

Source: Paper Eqs. 3, 7, 9–12 · docs/PAPER_ANALYSIS.md · Pinned upstream audit

## 16. Verification and limitations

Appendix — not part of the 10-minute talk

Use the slide to answer questions; cite its source.

Source: Audit JSONs, completed-epoch records, frozen checkpoints and source-evidence.json

## 17. References

Appendix — not part of the 10-minute talk

Use the slide to answer questions; cite its source.

Source: Research presentation · Paper figures retained with attribution · No generated experimental images
