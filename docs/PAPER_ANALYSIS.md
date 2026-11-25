# Paper analysis

Read on 2026-11-25: supplied `paper.pdf`, 24 pages (main paper, supplements,
figures, references). The original PDF remains intact. `PAPER_MEMORY.txt` contains
the detailed reading notes; this document adds the source-code comparison.

## Research question

ConeSep trains composed image retrieval from `(reference, modification, target)`
triplets with noisy correspondence. Visually similar reference/target images can
mask incorrect text and yield low loss. The paper proposes geometric detection,
learned negative anchors and transport-guided forgetting. It is supervised;
external pseudo-triplet training with target-independent selection is our new
protocol, whose benefit remains an untested hypothesis.

## Architecture and diagrams

Figure 1 motivates modality suppression, negative-anchor deficiency and
unlearning backlash. Figure 2 links these to GFQ, NBL and BTU. BLIP-2 supplies
the frozen EVA visual encoder and trainable Q-Former. The inspected code uses
32 learned query tokens, a 768-wide Q-Former and 256-dimensional projections.
The composed query is one projected text-position feature `[B,256]`; gallery
images retain 32 projected query tokens `[G,256,32]`. Retrieval takes the maximum
dot product over gallery query tokens, excludes the reference and ranks images.
These actual tensor shapes are more specific than Eq. 1's generic `Q x D`.

## Equation-to-code map

Line numbers below are **one-based** in
`docs/upstream_snapshots/ConeSep.py.txt` (browser-retrieved `main`, 533 lines).
The snapshot is not yet verified byte-for-byte against the pinned checkout.

| Paper | Intent | Observed source locations |
|---|---|---|
| 1 | Query/target extraction | 195–219, 242–262; retrieval 417–476 |
| 2 | Gaussian background boundary | 287–332, a full Gaussian batch rather than explicit K=4 averaging |
| 3 | Fidelity | `fidelity_measure`, 77–82; selection 347–349 |
| 4 | Robust contrastive objective | `robust_infoNCE`, 399–416 |
| 5 | Negative composition | negative token init 149–152, copy 185–186, negative text/prompt path 193, 221–240 |
| 6 | Target-oriented loss | 272–277, 394–398 |
| 7 | Query-oriented loss | 65–70, calls 279 and 389 |
| 8 | Warm-up objective | return dictionary 281; trainer uses zero-based epochs <2 |
| 9 | Transport costs | 341–359; mixed probability/raw similarity blocks |
| 10 | OT and mask | 32–63 and 360–368 |
| 11 | Soft supervision | 369–379, then softmax at 382 and 385 |
| 12 | KL | 380–388; `KLDivLoss(batchmean)` with log-softmax input |
| 13 | Final objective | return dictionary 392, summed by trainer |

## Mathematical findings

The differences below are observations, **not approved corrections**.

1. Eq. 3 prints `a²(a-1)`, `a=ReLU(s-boundary)`, negative on `(0,1)`.
   Code normalizes `a` by the batch maximum and returns `a²(1-a²)`, in `[0,.25]`
   when finite. It is nonmonotone: maximum at `a=1/sqrt(2)` and zero at `a=1`.
   If every similarity is below the boundary, division by zero produces NaNs.
   The code's omega=.5 means select the lowest `floor(.5*B)` scores as noisy,
   not the paper's fidelity threshold .5. A threshold .5 would select no clean
   finite scores under the implemented range. Figure 10's ~.249 scores fit the
   code range but not the printed threshold story.
2. Query-oriented code fixes the unscaled interval to `[-.007,-.002]`, scaled
   by temperature; it does not use batch-dependent positive/negative means.
   Moreover the actual call multiplies `[B,1,1,256]` by `[B,256]`, broadcasting
   to `[B,1,B,256]`, then sums dimension 1. This is not a paired cosine dot
   product. Changing it requires a separately recorded mathematical variant.
3. Target-oriented loss receives already-softmaxed similarities, divides its
   summed sigmoid loss by B, not clean-count times B, and uses the whole batch.
   No GFQ partition occurs during the warm-up branch.
4. Robust loss uses temperature outside the token-max dot product and clamps
   probabilities. It row-normalizes once; the second transposed sum is not a
   separately column-normalized contrastive distribution. The symmetry of
   summation makes those terms equivalent in the unfiltered square case.
5. Code cost concatenates positive softmax probabilities and raw negative/target
   cosine similarities, unlike Eq. 9's query-to-target/query-to-negative costs.
6. Code masks only the **last** negative column for clean examples, and directs
   all selected noisy examples toward that same column. Paper masks each own
   negative column and assigns each noisy sample its own negative anchor.
   With no selected noisy rows, the code's last column has positive required
   marginal mass but no allowed edge: infeasible. Paper masks also fail for
   certain tiny batches (e.g. B=1); mask feasibility must be tested explicitly.
7. Upstream uses log-domain Sinkhorn, reg=.03, up to 100 iterations, stopping
   on dual change rather than checking marginal residuals. Masking uses -1e6
   in log space. CUDA autocast is not explicitly disabled for this computation.
8. Code row-normalizes the transport plan before mixing labels, resolving one
   ambiguity in Eq. 11, but additionally softmaxes the mixed labels. This
   restores positive probability even on previously blocked edges. Reverse
   supervision has a transposed hard-label matrix whose rows need not sum to 1.
9. All raw `squeeze()` calls need testing at B=1; default smoke batch is >=2.

`scripts/math_audit.py` and CPU tests reproduce range, normalization,
broadcasting and feasibility consequences. They are mathematical diagnostics,
not replacement training losses. No corrected ConeSep model has been invented.

## Experiments and limitations

Main tables report supervised FashionIQ AVG 65.73/64.97/63.77/59.77 and CIRR
combined 82.34/80.43/78.75/76.38 at 0/20/50/80% noise. These are **paper results**,
never project results. CIRR HABIT at 50% has 78.87, exceeding ConeSep 78.75;
the prose claim of universal superiority is too strong. Ablation CIRR labels
and numbers differ from main results and require split verification.

Appendices A–F cover Sinkhorn, dataset descriptions, efficiency, negative-anchor
similarities, filtering purity, sampling ablations, training pseudocode and
qualitative results. The reported inference speed/memory are measurements on
the authors' hardware. Approximate orthogonality and synthetic shuffle-noise
results do not prove semantic negation, certified unlearning, perfect separation
or zero-shot generalization. No explicit separation theorem was located.

## Sources

- Local `paper.pdf` and `PAPER_MEMORY.txt`.
- [Official core source](https://github.com/iLearn-Lab/CVPR26-ConeSep/blob/main/lavis/models/blip2_models/ConeSep.py).
- [Official trainer](https://github.com/iLearn-Lab/CVPR26-ConeSep/blob/main/train.py).
