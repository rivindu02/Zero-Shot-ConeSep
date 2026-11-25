"""Build an editable PPTX, vector PDF, HTML deck and timed notes from one layout.

Requires python-pptx, Pillow, pycairo and Pango. No model imports or execution.
Charts are standard Matplotlib outputs; figures are attributed PDF extracts.
"""
from __future__ import annotations
import hashlib
import html
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, "/tmp/conesep-slides-deps")
import cairo
import gi
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = HERE / "assets"
W, H = 1600, 900
NAVY, INK, TEAL, CORAL = "20252A", "252B30", "2B4C68", "8B4A40"
MUTED, BG, LINE, WHITE = "626A72", "FFFFFF", "D4D7DA", "FFFFFF"
PALE_TEAL, PALE_CORAL = "E4F2EF", "FBEDE7"
SLIDES = []
MAIN_COUNT = 13


def new(section, title, subtitle="", seconds=0, notes="", source="Project experiment", dark=False):
    slide = dict(section=section, title=title, seconds=seconds, notes=notes, source=source,
                 bg=NAVY if dark else BG, elements=[])
    SLIDES.append(slide)
    if section != "OPENING":
        text(slide, 76, 42, 1400, 30, section, 18, TEAL if not dark else "7CD4CA", True)
        text(slide, 76, 96, 1440, 105, title, 53, WHITE if dark else NAVY, True)
        if subtitle:
            text(slide, 78, 198, 1430, 62, subtitle, 25, "C3D1DF" if dark else MUTED)
    return slide


def text(s, x, y, w, h, value, size=28, color=INK, bold=False, font="Noto Sans"):
    s["elements"].append(dict(kind="text", x=x, y=y, w=w, h=h, text=value,
                              size=size, color=color, bold=bold, font=font))


def rect(s, x, y, w, h, fill=WHITE, radius=16):
    s["elements"].append(dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill, radius=radius))


def line(s, x1, y1, x2, y2, color=LINE, width=2):
    s["elements"].append(dict(kind="line", x=x1, y=y1, x2=x2, y2=y2, color=color, width=width))


def image(s, name, x, y, w, h):
    s["elements"].append(dict(kind="image", path=str(ASSETS/name), x=x, y=y, w=w, h=h))


def pill(s, value, x, y, w=220, color=TEAL):
    captions={"CONTRASTIVE BASELINE":"Contrastive baseline",
              "CONESEP · LATER STAGE":"ConeSep — later stage",
              "PAPER QUALITATIVE EXAMPLE":"Example from the paper"}
    text(s, x, y+7, w, 31, captions.get(value,value), 18, MUTED)


def card(s, x, y, w, title, body, accent=TEAL, height=225):
    line(s,x,y+8,x+w-25,y+8,LINE,1)
    text(s, x, y+28, w-28, 70, title, 29, NAVY, False,"Noto Serif")
    text(s, x, y+113, w-38, height-115, body, 25, MUTED)


def table(s, x, y, widths, headers, rows, row_h=69, size=25):
    total = sum(widths)
    line(s,x,y,x+total,y,INK,2)
    line(s,x,y+row_h,x+total,y+row_h,INK,1)
    left=x
    for width, value in zip(widths, headers):
        text(s, left+12, y+20, width-23, row_h-17, value, size-2, INK, True)
        left+=width
    for i,row in enumerate(rows):
        top=y+(i+1)*row_h
        line(s,x,top+row_h,x+total,top+row_h,INK if i==len(rows)-1 else LINE,1.5 if i==len(rows)-1 else .7)
        left=x
        for width,value in zip(widths,row):
            text(s,left+12,top+20,width-23,row_h-17,str(value),size,INK,str(row[0])=="Mean")
            left+=width


# Timed main deck: 600 seconds exactly. Appendix slides have no talk allocation.
s=new("OPENING", "Zero-shot transfer with ConeSep", seconds=25, dark=True,
      source="Li et al., arXiv:2604.20358v1 · Our LAION-only pilot, 25 Nov 2026",
      notes="Our project asks whether ConeSep can transfer to FashionIQ without training on FashionIQ. We adapt a supervised noise-robust retrieval method to external pseudo-triplet training. I will explain the method, the safeguards behind our zero-shot claim, and the completed pilot. The contribution is the transfer protocol; an improvement is something the experiment must demonstrate.")
text(s,78,60,1400,38,"ZERO-SHOT COMPOSED IMAGE RETRIEVAL",20,"7CD4CA",True)
text(s,76,148,1440,98,"Zero-shot transfer with ConeSep",70,WHITE,True)
text(s,80,274,1050,126,"Can external pseudo-triplets replace\ntarget-benchmark training?",43,"D7E4EE")
pill(s,"PAPER → TRANSFER STUDY",82,447,310)
rect(s,78,530,1442,230,"20364E",18)
for x,label,sub in [(118,"LAION","External pseudo-triplets"),(642,"ConeSep","Noise-robust source training"),(1160,"FashionIQ","Unseen benchmark")]:
    text(s,x,568,355,52,label,39,WHITE,True)
    text(s,x,638,345,70,sub,23,"BDCEDD")
text(s,520,578,90,65,"→",52,"7CD4CA")
text(s,1045,578,90,65,"→",52,"7CD4CA")

s=new("01 / THE TASK", "Retrieve the edit, preserve the reference", "Composed image retrieval: reference image + modification text → target image.",45,
      "A composed query has two parts. The reference supplies attributes to preserve, while the text specifies what should change. Here, the paper's FashionIQ example asks for a different colour, fit and sleeves. The upper row shows the paper's positive composed feature retrieving matching edits; the lower row illustrates its learned negative feature. These are the paper's qualitative examples, not predictions from our pilot. Our evaluation ranks the full category gallery and excludes the reference image.",
      "Paper Figure 9, FashionIQ panel · Images reproduced for research presentation")
rect(s,78,279,1442,444)
image(s,"paper_fig9_fashioniq.png",105,296,1388,406)
pill(s,"PAPER QUALITATIVE EXAMPLE",80,748,365)
text(s,490,756,1010,58,"Success requires both visual preservation and textual compliance.",27,NAVY,True)

s=new("02 / OUR CONTRIBUTION", "Zero-shot is a change in the learning protocol", "Our contribution: external-source training and target-independent checkpoint selection.",50,
      "The original paper trains with target-benchmark annotations. We instead train on LAION-CIR-Combined pseudo-triplets and select checkpoints using LAION validation only. FashionIQ is held out for retrieval evaluation. This is benchmark-level zero-shot transfer: the models may have seen clothing categories in general data, but they do not learn from FashionIQ training triplets. It remains pseudo-supervised learning on the source, not learning without supervision. We make no claim of a new architecture or of being the first method to study zero-shot CIR.")
card(s,78,290,690,"Original supervised setting","FashionIQ training triplets\n↓ target-trained model\nFashionIQ evaluation",MUTED,310)
card(s,800,290,720,"Our zero-shot setting","LAION pseudo-triplets\n↓ source-selected model\nFashionIQ evaluation",TEAL,310)
rect(s,78,638,1442,142,PALE_TEAL)
text(s,108,659,1350,105,"No FashionIQ gradients, threshold tuning, stopping decisions\nor checkpoint selection.",31,TEAL,True)

s=new("03 / WHY CONESEP?", "A visually similar target can hide the wrong edit", "Pseudo-triplets can contain imperfect correspondence—the paper's core motivation.",45,
      "ConeSep targets noisy triplet correspondence. A partial match satisfies only part of the request. A hard noisy example can show very similar images even though the modification is wrong, making loss-based filtering unreliable. The paper identifies three challenges: visual features suppressing textual mismatch, an unclear direction for rejecting incorrect matches, and corrective updates harming nearby clean representations. LAION pseudo-triplets make this motivation relevant, but their true semantic noise rate is unknown. Relevance of the motivation does not guarantee a performance improvement.",
      "Paper Figure 1(a), §1–2 · LAION natural semantic noise is unmeasured")
rect(s,78,280,1442,246)
image(s,"paper_fig1_triplets.png",96,298,1406,209)
card(s,78,558,460,"Modality suppression","Images hide the\ntext mismatch.",TEAL,205)
card(s,570,558,460,"Missing negative anchors","Where should a wrong\nmatch move?",TEAL,205)
card(s,1062,558,458,"Unlearning backlash","Corrections can disturb\nclean representations.",CORAL,205)

s=new("04 / THE PAPER'S MECHANISM", "Detect → anchor → guide the correction", "BLIP-2 / EVA / Q-Former backbone; GFQ, NBL and BTU operate during training.",60,
      "The backbone is BLIP-2 with an EVA visual encoder and Q-Former. GFQ estimates a background similarity boundary and uses it to assess correspondence fidelity. NBL learns a negative composition through a learned prompt and query- and target-oriented constraints. BTU uses masked optimal transport to guide corrective supervision while retaining retrieval learning. The figure is the authors' architecture. Our run keeps the released ConeSep loss path rather than silently correcting paper-code discrepancies. At inference, both methods use the positive query and gallery features; there is no optimal-transport solve during retrieval.",
      "Paper Figure 2, §3.1–3.4 · Original loss path retained in our ConeSep arm")
rect(s,78,284,1065,486)
image(s,"paper_fig2_architecture.png",94,300,1033,453)
for y,num,title,body,color in [(290,"01","GFQ","Assess fidelity",TEAL),(444,"02","NBL","Learn negative anchors",TEAL),(598,"03","BTU","Guide noisy updates",CORAL)]:
    rect(s,1170,y,350,141)
    text(s,1192,y+20,63,52,num,31,color,True)
    text(s,1260,y+17,225,48,title,31,NAVY,True)
    text(s,1194,y+82,305,45,body,24,MUTED)

s=new("05 / OBJECTIVES", "Same retrieval space, different training objectives", "At retrieval: s(q, g) = maxₖ qᵀgₖ, with 32 normalized gallery query tokens.",55,
      "Both models share the positive feature paths and retrieve by maximum similarity over the target image's 32 query tokens. The baseline uses ordinary symmetric in-batch cross entropy over query-to-target scores. ConeSep adds its original robust objective, negative-boundary learning and later targeted unlearning. The displayed ConeSep objective summarizes the paper's later training stage; exact fidelity, transport masks and normalization differ in the release and are documented in our audit. The transport objective balances assignment cost and entropy. These objectives have different scales, so comparing their raw training losses would not measure retrieval quality.",
      "Baseline implementation · Paper Eqs. 9–13; displayed ConeSep equations summarize design intent")
rect(s,78,285,690,476)
rect(s,800,285,720,476)
pill(s,"CONTRASTIVE BASELINE",106,312,300)
image(s,"equation_similarity.png",110,399,580,65)
image(s,"equation_baseline.png",110,496,620,96)
text(s,110,645,610,72,"Ordinary in-batch negatives.\nNo GFQ, negative prompts or BTU.",25,MUTED)
pill(s,"CONESEP · LATER STAGE",828,312,320,CORAL)
image(s,"equation_conesep.png",832,397,640,75)
image(s,"equation_transport.png",832,497,635,87)
text(s,832,600,640,115,"P: transport assignments; C: costs\nH: entropy; y: paired-target labels\nτ: temperature",24,MUTED)

s=new("06 / PUBLISHED EVIDENCE", "The paper reports robustness to injected noise", "Published supervised FashionIQ results—separate from our experiments.",50,
      "In the paper, ConeSep exceeds TME on FashionIQ AVG at each of the four reported injected-noise levels. The chart is redrawn directly from Table 1. At twenty percent noise the reported AVG is 64.97, compared with 63.97 for TME. This supports the authors' supervised noise-robustness claim. It does not establish external-source zero-shot performance, and it does not mean ConeSep wins every metric against every method. Our transfer experiment therefore needs its own baseline and evaluation.",
      "Li et al., Table 1 · Published percentages; chart redrawn from the supplied PDF")
rect(s,78,283,1045,490)
image(s,"paper_noise_robustness.png",90,295,1020,465)
text(s,1170,331,350,100,"64.97%",63,TEAL,True)
text(s,1170,445,335,125,"Published FashionIQ AVG\nat 20% injected noise",27,NAVY,True)
line(s,1170,590,1507,590)
text(s,1170,620,340,145,"Evidence for supervised\nrobustness. Transfer\nremains a separate test.",27,MUTED)

s=new("07 / DATA INTEGRITY", "Verify the benchmark before evaluating transfer", "Same FashionIQ validation categories, full galleries and evaluation rules for both models.",45,
      "We checked the existing FashionIQ copy against pinned official validation annotations and strictly decoded all 15,415 unique gallery images. Before training, source images were screened against the validation galleries using byte, pixel and perceptual fingerprints. There were no exact matches; all heuristic near-match candidates were conservatively excluded, without calling them confirmed semantic duplicates. This left a frozen LAION source split. FashionIQ captions and relevance labels were not used to shape training. Screening is heuristic, and BLIP-2's original pretraining overlap remains unknown.",
      "FashionIQ audit + frozen image-screen report · Scope: FashionIQ validation only")
for x,num,label in [(78,"15,415","Decoded target images"),(570,"3,074","LAION validation queries"),(1062,"3","FashionIQ categories")]:
    rect(s,x,286,458,200)
    text(s,x+30,315,400,83,num,61,TEAL,True)
    text(s,x+30,415,400,49,label,25,MUTED)
card(s,78,520,690,"Image-only screening","0 exact byte/RGB matches\nConservative near-candidate exclusions",TEAL,237)
card(s,800,520,720,"Held-out target evaluation","Dress · Shirt · Toptee\nFoundation pretraining overlap unknown",CORAL,237)

s=new("08 / COMPLETED EXPERIMENT", "A matched pilot—including the unlearning stage", "Both runs start fresh from general BLIP-2 weights and use LAION-only checkpoint selection.",55,
      "The matched pilot uses 128 training triplets for four epochs, with seed forty-two and physical batch size two. Both models use FP32, the same source data and preprocessing, and source-validation R at ten to select checkpoints. Each completes 256 optimizer updates. For ConeSep, the first two epochs give 128 NBL warm-up updates, and the next two give 128 GFQ and BTU updates. The selected final-epoch checkpoint therefore includes unlearning. This confirms execution of the training mechanism, not certified data deletion or proven improvement. The physical candidate set is only two, an important limitation for contrastive and transport learning.")
table(s,78,282,[490,290,300,362],["Shared setting","Budget","Batch / seed","Precision"],[["Both source models","128 × 4 epochs","2 / 42","FP32"],["Optimizer updates","256 per model","Accumulation 1","LR 1e−5"]],77,25)
text(s,83,563,1400,48,"ConeSep's completed training schedule",30,NAVY,True)
rect(s,78,634,690,109,PALE_TEAL)
rect(s,800,634,720,109,PALE_CORAL)
text(s,109,663,630,54,"Epochs 1–2  ·  NBL  ·  128 updates",30,TEAL,True)
text(s,830,663,655,54,"Epochs 3–4  ·  BTU  ·  128 updates",30,CORAL,True)

s=new("09 / ZERO-SHOT RESULTS", "The contrastive baseline leads in this pilot", "FashionIQ validation · category means · identical source-training budgets.",65,
      "These are the completed zero-shot FashionIQ validation results. The baseline achieves mean R at ten of 30.56 and R at fifty of 50.79. ConeSep achieves 22.21 and 40.78. Their AVG scores are 40.68 and 31.50 respectively, a ConeSep-minus-baseline gap of minus 9.18 percentage points. ConeSep trails in all three categories. Both checkpoints were source-selected before target evaluation, and all six evaluations completed successfully. We should report this negative result directly: the pilot demonstrates a working transfer pipeline, but provides no evidence of a ConeSep gain. It is one seed and a tiny training subset, not a conclusion about every possible training regime.",
      "Completed frozen-checkpoint FashionIQ validation outputs · Recall %, not official test scores")
rect(s,78,283,1050,490)
image(s,"pilot_results.png",88,295,1030,465)
rect(s,1160,284,360,490,PALE_CORAL)
text(s,1190,324,310,91,"−9.18",64,CORAL,True)
text(s,1191,431,298,89,"percentage points\nin AVG",28,NAVY,True)
line(s,1190,553,1485,553,"E7CFC5")
text(s,1191,590,292,143,"Baseline: 40.68%\nConeSep: 31.50%\nOne seed · tiny pilot",26,MUTED)

s=new("10 / SUPERVISED CONTEXT", "Supervised references answer a different question", "Local ENTC experiments; these are not the paper's published scores.",55,
      "For context, the completed supervised version-one pair trained on eighteen thousand FashionIQ triplets for five epochs with physical batch four and twenty percent nominal injected shuffle corruption. Its no-targeted-unlearning control obtains AVG 50.67, while its ConeSep variant obtains 51.88, a gain of 1.21 points within that pair. Our zero-shot pilot has a much smaller training budget and a different source distribution. The supervised control also retains robust and negative-query losses, and its ConeSep is a separate shape-safe implementation. Consequently, the gap between supervised and zero-shot rows is descriptive. We cannot attribute it solely to zero-shot transfer.",
      "Local paper_server_v1 final_metrics.json + experiment_design.json · Implementations differ")
table(s,78,285,[610,220,220,392],["Protocol / model","R@10","R@50","AVG"],[["Supervised · no-unlearning control","40.08","61.26","50.67"],["Supervised · ConeSep variant","40.49","63.27","51.88"],["Zero-shot · contrastive baseline","30.56","50.79","40.68"],["Zero-shot · ConeSep","22.21","40.78","31.50"]],72,25)
rect(s,78,695,1442,102,PALE_CORAL)
text(s,110,710,1360,85,"18,000 FashionIQ triplets × 5 epochs versus 128 LAION triplets × 4 epochs.\nDifferent objectives, precision and checkpoint policies prevent a causal comparison.",25,CORAL,True)

s=new("11 / TAKEAWAY", "A completed transfer study, an honest negative result", "Our novelty is the external-source zero-shot adaptation and its controlled evaluation.",50,dark=True,
      notes="The project contribution is a verified adaptation from target-supervised training to external pseudo-triplets, with source-only selection and a matched baseline. We completed warm-up, unlearning and held-out FashionIQ evaluation. In this pilot, the baseline transfers better, so a claim that ConeSep improves zero-shot retrieval would be unsupported. Next, a larger matched source budget, multiple seeds and source-side numerical diagnostics would provide stronger evidence. Any mathematical corrections must be separately named and tested. Because these FashionIQ validation scores are now observed, future target-informed changes must be disclosed and a fresh confirmatory evaluation preserved. Thank you; the appendix contains exact category scores, equations and provenance.")
for y,num,title,body in [(286,"01","Adaptation completed","External pseudo-triplets + source-only checkpoint selection."),(440,"02","Benefit not demonstrated","ConeSep trails the baseline by 9.18 AVG points in this pilot."),(594,"03","Next: strengthen the evidence","Larger matched source budget, multiple seeds and numerical diagnostics.")]:
    rect(s,78,y,1442,132,"20364E")
    text(s,109,y+29,85,62,num,39,"7CD4CA",True)
    text(s,214,y+21,1250,49,title,32,WHITE,True)
    text(s,214,y+77,1250,43,body,25,"BDCEDD")

s=new("APPENDIX A / EXACT RESULTS", "Full zero-shot FashionIQ validation scores", "A single source-selected checkpoint per model is used across all categories.",source="Frozen pair: baseline b73ad2f17919… · ConeSep 5badb203908c…")
table(s,78,285,[310,285,285,280,282],["Category","Baseline R@10","ConeSep R@10","Baseline R@50","ConeSep R@50"],[["Dress","27.91","19.43","48.83","37.98"],["Shirt","30.57","21.39","49.90","38.52"],["Toptee","33.20","25.80","53.65","45.84"],["Mean","30.56","22.21","50.79","40.78"]],78,24)
text(s,95,729,1390,55,"AVG = ½ × (category-mean R@10 + category-mean R@50).",30,TEAL,True)

s=new("APPENDIX B / AUDIT", "Paper intent and released implementation differ", "The zero-shot ConeSep pilot preserves the original upstream loss behavior.",source="Paper Eqs. 3, 7, 9–12 · docs/PAPER_ANALYSIS.md · Pinned upstream audit")
table(s,78,285,[340,1102],["Topic","Observed discrepancy"],[["Fidelity","Printed polynomial / threshold differs from released selection."],["Query constraint","Released broadcasting differs from paired cosine similarity."],["Transport mask","Selected rows route to the last negative column in the release."],["Soft supervision","An extra softmax changes masked-label probabilities."]],84,25)
text(s,95,746,1390,60,"No discrepancy has been established as the cause of the pilot's performance gap.",27,CORAL,True)

s=new("APPENDIX C / REPRODUCIBILITY", "What was verified—and what remains unknown", "Passed: real CUDA forward/backward checks, 77 server tests, six target evaluations.",source="Audit JSONs, completed-epoch records, frozen checkpoints and source-evidence.json")
card(s,78,286,690,"Recorded and checked","Initialization and code hashes\nFrozen data / checkpoint identities\nComplete NBL and BTU stages\nSource-only model selection",TEAL,385)
card(s,800,286,720,"Limits of this evidence","One seed; 128 source examples\nPhysical candidate set of two\nUnknown foundation-data overlap\nCIRR not evaluated",CORAL,385)
text(s,95,722,1400,70,"No certified forgetting claim. No official FashionIQ test score. No full-data performance claim.",27,NAVY,True)

s=new("APPENDIX D / SOURCES", "Sources and presentation assets", "Paper, implementation and experimental evidence remain separate.",source="Research presentation · Paper figures retained with attribution · No generated experimental images")
text(s,95,292,1410,440,"01  Li et al.  ConeSep.  arXiv:2604.20358v1, 22 April 2026.\n      Figures 1, 2 and 9; §3; Tables 1–3; Appendix A.\n\n02  Official implementation: github.com/iLearn-Lab/CVPR26-ConeSep\n      Pinned commit: bd4bf629ebe68045c1a54dcc61e4a3ea65f8759b\n\n03  Local results: results/comparison/pilot/comparison.json\n      Combined reference report: results/supervised-zero-shot-report/\n\n04  Protocol and audit: docs/COMPARISON_ZERO_SHOT.md\n      docs/PAPER_ANALYSIS.md · results/unlearning-stage-audit.json",27,INK)

def editorial_header(s,kicker,title,subtitle):
    s["title"]=title;s["bg"]=WHITE
    text(s,78,46,1400,32,kicker,18,MUTED)
    text(s,76,104,1444,108,title,49,INK,False,"Noto Serif")
    if subtitle:text(s,78,211,1435,62,subtitle,24,MUTED)


def reset(s,kicker,title,subtitle):
    s["elements"]=[]
    editorial_header(s,kicker,title,subtitle)


def editorial_redesign():
    """Replace interface-style cards with a typographic seminar layout."""
    headings=[
        ("Research presentation","Zero-shot transfer with ConeSep"),
        ("Problem","Composed image retrieval"),
        ("Contribution","From target supervision to zero-shot transfer"),
        ("Motivation","Why noisy triplets are difficult"),
        ("Method","ConeSep: three mechanisms"),
        ("Method","Training objectives"),
        ("Published evidence","Evidence from the original paper"),
        ("Data","Dataset checks and evaluation scope"),
        ("Experiment","Matched source-training experiment"),
        ("Results","Zero-shot results on FashionIQ"),
        ("Context","Supervised reference results"),
        ("Conclusions","What the pilot establishes"),
        ("Appendix A","Category-level results"),
        ("Appendix B","Paper and implementation discrepancies"),
        ("Appendix C","Verification and limitations"),
        ("Appendix D","References"),
    ]
    for s,(kicker,title) in zip(SLIDES,headings):
        subtitle=next((e["text"] for e in s["elements"] if e["kind"]=="text" and e["y"]==198),"")
        body=[e for e in s["elements"] if e["y"]>=270 and e["kind"]!="rect"]
        for e in body:
            if e["kind"]=="text":
                if e["color"] in (TEAL,CORAL,WHITE):e["color"]=INK
                if e["color"] in ("BDCEDD","D7E4EE","C3D1DF","7CD4CA"):e["color"]=MUTED
        reset(s,kicker,title,subtitle)
        s["elements"].extend(body)

    s=SLIDES[0]
    s["elements"]=[]
    text(s,100,86,1380,37,"COMPOSED IMAGE RETRIEVAL  /  EXTERNAL-SOURCE TRANSFER",19,MUTED)
    text(s,94,229,1390,245,"Zero-shot transfer\nwith ConeSep",79,INK,False,"Noto Serif")
    text(s,101,488,1320,103,"External pseudo-triplets for retrieval\nwithout target-benchmark training",32,MUTED)
    line(s,101,666,1499,666,INK,1.4)
    text(s,102,702,1350,51,"Paper review and controlled transfer experiment",25,INK)
    text(s,102,758,1350,40,"November 2026",21,MUTED)

    s=SLIDES[2]
    reset(s,"Contribution","From target supervision to zero-shot transfer",
          "Adapt the training and checkpoint-selection protocol while retaining the ConeSep backbone.")
    text(s,80,311,660,62,"Target-supervised training",32,INK,False,"Noto Serif")
    text(s,840,311,670,62,"External-source transfer",32,INK,False,"Noto Serif")
    line(s,80,386,735,386,LINE,1);line(s,840,386,1510,386,LINE,1)
    text(s,82,419,650,185,"FashionIQ training triplets\nTarget-trained model\nFashionIQ evaluation",29,INK)
    text(s,842,419,650,185,"LAION pseudo-triplets\nSource-selected model\nFashionIQ evaluation",29,INK)
    line(s,785,312,785,616,LINE,1)
    line(s,80,671,1510,671,INK,1)
    text(s,82,704,1400,93,"FashionIQ is held out of gradients, tuning, stopping decisions\nand checkpoint selection.",28,INK)

    s=SLIDES[4]
    reset(s,"Method","ConeSep: three mechanisms",
          "BLIP-2 / EVA / Q-Former backbone. The additional mechanisms act during training.")
    image(s,"paper_fig2_architecture.png",78,309,1080,486)
    for y,title,body in [(320,"GFQ","Estimate correspondence\nfidelity"),(487,"NBL","Learn negative\ncomposition anchors"),(654,"BTU","Guide corrective\nupdates with transport")]:
        text(s,1210,y,300,49,title,31,INK,False,"Noto Serif")
        text(s,1210,y+62,300,91,body,24,MUTED)

    s=SLIDES[6]
    for e in s["elements"]:
        if e["kind"]=="text" and e["text"]=="64.97%":
            e.update(size=49,font="Noto Serif",bold=False)
        if e["kind"]=="text" and e["text"].startswith("Published FashionIQ AVG"):
            e.update(text="ConeSep AVG\nat 20% injected noise",size=25,bold=False)

    s=SLIDES[7]
    reset(s,"Data","Dataset checks and evaluation scope",
          "Pinned FashionIQ validation annotations; the same full galleries for both models.")
    text(s,80,307,670,56,"FashionIQ validation",31,INK,False,"Noto Serif")
    table(s,80,390,[290,190,200],["Category","Gallery","Queries"],
          [["Dress","3,817","2,017"],["Shirt","6,346","2,038"],["Toptee","5,373","1,961"]],68,24)
    text(s,81,700,690,57,"15,415 unique images decoded and fingerprinted.",23,MUTED)
    text(s,890,307,630,56,"Source integrity",31,INK,False,"Noto Serif")
    text(s,892,405,610,222,"No exact byte or RGB matches.\nNear-match candidates excluded.\n3,074 source-validation queries.\nImage-only screening before training.",26,INK)
    line(s,892,667,1515,667,LINE,1)
    text(s,892,700,610,92,"Scope: FashionIQ validation.\nFoundation-pretraining overlap is unknown.",23,MUTED)

    s=SLIDES[8]
    reset(s,"Experiment","Matched source-training experiment",
          "General BLIP-2 initialization; LAION-only training and checkpoint selection.")
    table(s,80,312,[380,320],["Setting","Both models"],
          [["Training subset","128 triplets"],["Epochs / updates","4 / 256"],
           ["Physical batch / seed","2 / 42"],["Precision / learning rate","FP32 / 1e−5"],
           ["Source validation","3,074 queries"]],69,24)
    text(s,905,308,615,65,"ConeSep training schedule",31,INK,False,"Noto Serif")
    line(s,916,421,916,689,INK,2)
    line(s,916,421,950,421,INK,2);line(s,916,582,950,582,INK,2)
    text(s,980,401,510,53,"Epochs 1–2: NBL warm-up",27,INK,True)
    text(s,980,464,510,70,"128 optimizer updates",26,MUTED)
    text(s,980,562,510,53,"Epochs 3–4: BTU",27,INK,True)
    text(s,980,625,510,70,"128 unlearning updates",26,MUTED)
    text(s,82,775,1410,42,"The selected checkpoint includes the completed BTU stage.",23,MUTED)

    s=SLIDES[9]
    reset(s,"Results","Zero-shot results on FashionIQ",
          "Validation recall; category means under identical source-training budgets.")
    image(s,"pilot_results.png",78,300,1055,484)
    text(s,1190,334,320,54,"Observed difference",24,MUTED)
    text(s,1185,407,325,83,"−9.18 pp",49,INK,False,"Noto Serif")
    text(s,1190,515,315,102,"ConeSep minus baseline\nin average recall",25,INK)
    line(s,1190,650,1506,650,LINE,1)
    text(s,1190,683,315,106,"One seed\n128 training examples",24,MUTED)

    s=SLIDES[10]
    for e in s["elements"]:
        if e["kind"]=="text" and e["text"].startswith("18,000 FashionIQ"):
            e.update(bold=False,color=MUTED,size=24,y=715,h=95)

    s=SLIDES[11]
    reset(s,"Conclusions","What the pilot establishes",
          "A completed external-source adaptation with a controlled zero-shot evaluation.")
    points=[("Training and evaluation completed",
             "External pseudo-triplets, source-only selection and the full BTU stage."),
            ("ConeSep gains were not demonstrated",
             "The contrastive baseline leads by 9.18 average-recall points in this pilot."),
            ("Stronger evidence requires a larger study",
             "Match the source budget, use multiple seeds and diagnose numerical behavior.")]
    for y,(title,body) in zip((310,475,640),points):
        line(s,80,y-13,1515,y-13,LINE,1)
        text(s,80,y+5,1415,58,title,32,INK,False,"Noto Serif")
        text(s,82,y+78,1410,68,body,26,MUTED)
    s["seconds"]=45
    s["notes"]=s["notes"].replace("Thank you; the appendix contains exact category scores, equations and provenance.",
                                      "The appendix contains exact category scores, equations and provenance.")

    thanks=dict(section="CLOSING",title="Thank you",seconds=5,
                notes="Thank you. I welcome your questions.",source="Zero-shot transfer with ConeSep",bg=WHITE,elements=[])
    text(thanks,98,287,1390,145,"Thank you.",93,INK,False,"Noto Serif")
    text(thanks,103,476,1350,62,"Questions and discussion",32,MUTED)
    line(thanks,103,620,1495,620,INK,1.2)
    text(thanks,104,659,1350,63,"External pseudo-triplets for zero-shot composed image retrieval",25,MUTED)
    SLIDES.insert(12,thanks)


editorial_redesign()


def apply_navy_brass_theme():
    """Use a consistent conference theme without rounded panels or badges."""
    deep, ivory, gold = "0D2538", "F5F1E9", "C4A36B"
    pale, mist, dark_rule = "F5F1E9", "BECCD7", "3B566B"
    dark_indices={0,2,11,12}
    for index,s in enumerate(SLIDES):
        original=s["elements"]
        s["dark_theme"]=index in dark_indices
        underlays=[]
        if s["dark_theme"]:
            s["bg"]=deep
            underlays.append(dict(kind="rect",x=0,y=0,w=W,h=5,fill=gold,radius=0))
            for e in original:
                if e["kind"]=="text":
                    e["color"]=mist if e["color"]==MUTED else pale
                    if e["y"]<85 or e["text"]=="Questions and discussion":e["color"]=gold
                elif e["kind"]=="line":
                    e["color"]=gold if e["x2"]-e["x"]>1300 else dark_rule
            if index==0:
                underlays.append(dict(kind="rect",x=1130,y=5,w=470,h=831,fill="123047",radius=0))
                # Abstract cone geometry, a cover motif rather than experimental data.
                for end_y in range(250,611,45):
                    underlays.append(dict(kind="line",x=1195,y=430,x2=1510,y2=end_y,
                                          color="46647A",width=1.2))
                underlays.append(dict(kind="line",x=1510,y=250,x2=1510,y2=610,
                                      color="8A795B",width=1.2))
                for e in original:
                    if e["kind"]=="text" and e["text"]=="November 2026":e["color"]=gold
        else:
            # White artwork pages keep the paper extracts and equations seamless;
            # text/table pages use a warm stock-paper tone.
            s["bg"]=WHITE if any(e["kind"]=="image" for e in original) else ivory
            underlays.extend([
                dict(kind="rect",x=0,y=0,w=W,h=265,fill=deep,radius=0),
                dict(kind="rect",x=0,y=263,w=W,h=2,fill=gold,radius=0),
            ])
            for e in original:
                if e["kind"]=="text" and e["y"]<270:
                    e["color"]=gold if e["y"]<85 else pale if e["y"]<200 else mist
                elif e["kind"]=="text" and e.get("font")=="Noto Serif":
                    e["color"]=deep
            # Table bands follow existing rules, retaining their open layout.
            tops=[e for e in original if e["kind"]=="line" and e["width"]==2
                  and e["y"]>=280 and e["y2"]==e["y"] and e["x2"]-e["x"]>500]
            for top in tops:
                boundaries=sorted({e["y"] for e in original if e["kind"]=="line"
                    and e["x"]==top["x"] and e["x2"]==top["x2"]
                    and e["y2"]==e["y"] and e["y"]>=top["y"]})
                for row,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
                    if b-a>100:break
                    if row==0 or row%2==0:
                        underlays.append(dict(kind="rect",x=top["x"],y=a,
                            w=top["x2"]-top["x"],h=b-a,
                            fill="DDE6EB" if row==0 else "EAEDEB",radius=0))
        s["elements"]=underlays+original


apply_navy_brass_theme()

# Shared source footer and page numbering, kept out of the content region.
for i,s in enumerate(SLIDES):
    dark=s.get("dark_theme",False)
    line(s,78,836,1520,836,"385069" if dark else LINE,1)
    text(s,80,850,1340,30,s["source"],15,"AFC0D1" if dark else MUTED)
    label=f"{i+1:02d} / {MAIN_COUNT}" if i<MAIN_COUNT else f"A{i-MAIN_COUNT+1} / 4"
    text(s,1450,848,75,35,label,16,"AFC0D1" if dark else MUTED,True)


def rgb(value):
    return tuple(int(value[i:i+2],16)/255 for i in (0,2,4))


def rounded(ctx,x,y,w,h,r):
    r=min(r,w/2,h/2)
    ctx.new_sub_path()
    for cx,cy,start in [(x+w-r,y+r,-math.pi/2),(x+w-r,y+h-r,0),
                        (x+r,y+h-r,math.pi/2),(x+r,y+r,math.pi)]:
        ctx.arc(cx,cy,r,start,start+math.pi/2)
    ctx.close_path()


OVERFLOWS=[]
def draw_slide(ctx,s,index,qa=False):
    ctx.set_source_rgb(*rgb(s["bg"]));ctx.paint()
    for e in s["elements"]:
        ctx.save()
        if e["kind"]=="rect":
            rounded(ctx,e["x"],e["y"],e["w"],e["h"],e["radius"])
            ctx.set_source_rgb(*rgb(e["fill"]));ctx.fill()
        elif e["kind"]=="line":
            ctx.set_source_rgb(*rgb(e["color"]));ctx.set_line_width(e["width"])
            ctx.move_to(e["x"],e["y"]);ctx.line_to(e["x2"],e["y2"]);ctx.stroke()
        elif e["kind"]=="text":
            layout=PangoCairo.create_layout(ctx)
            desc=Pango.FontDescription()
            desc.set_family(e["font"]);desc.set_absolute_size(e["size"]*Pango.SCALE)
            desc.set_weight(Pango.Weight.BOLD if e["bold"] else Pango.Weight.NORMAL)
            layout.set_font_description(desc)
            layout.set_width(int(e["w"]*Pango.SCALE));layout.set_wrap(Pango.WrapMode.WORD_CHAR)
            layout.set_spacing(int(e["size"]*.10*Pango.SCALE))
            layout.set_text(e["text"],-1)
            _,logical=layout.get_pixel_extents()
            if qa and logical.height>e["h"]+3:
                OVERFLOWS.append(dict(slide=index+1,text=e["text"][:85],height=logical.height,box=e["h"]))
            ctx.set_source_rgb(*rgb(e["color"]));ctx.move_to(e["x"],e["y"])
            PangoCairo.show_layout(ctx,layout)
        else:
            img=cairo.ImageSurface.create_from_png(e["path"])
            iw,ih=img.get_width(),img.get_height();scale=min(e["w"]/iw,e["h"]/ih)
            ctx.translate(e["x"]+(e["w"]-iw*scale)/2,e["y"]+(e["h"]-ih*scale)/2)
            ctx.scale(scale,scale);ctx.set_source_surface(img,0,0);ctx.paint()
        ctx.restore()


def make_pdf(slides,path):
    # A 16 × 9 inch vector PDF; scaling maps the shared 1600 × 900 layout.
    surface=cairo.PDFSurface(str(path),1152,648)
    ctx=cairo.Context(surface)
    for i,s in enumerate(slides):
        ctx.save();ctx.scale(.72,.72);draw_slide(ctx,s,i);ctx.restore();ctx.show_page()
    surface.finish()


def make_pptx():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title="Zero-shot transfer with ConeSep — 10-minute research presentation"
    prs.core_properties.subject="External pseudo-triplet training for benchmark-level zero-shot CIR"
    prs.core_properties.author="Zero-Shot ConeSep project"
    for index,s in enumerate(SLIDES):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        if index>=MAIN_COUNT:
            slide._element.set("show", "0")  # Appendix remains editable; slideshow skips it.
        slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string(s["bg"])
        for e in s["elements"]:
            x,y=Inches(e["x"]/100),Inches(e["y"]/100)
            if e["kind"]=="line":
                if e["x2"]!=e["x"] and e["y2"]!=e["y"]:
                    shape=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,x,y,
                        Inches(e["x2"]/100),Inches(e["y2"]/100))
                    shape.line.color.rgb=RGBColor.from_string(e["color"])
                    shape.line.width=Pt(e["width"]*.72)
                    continue
                # Use thin rules instead of themed PowerPoint connectors.
                vertical=e["x2"]==e["x"]
                rw=e["width"] if vertical else e["x2"]-e["x"]
                rh=e["y2"]-e["y"] if vertical else e["width"]
                shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,x,y,Inches(rw/100),Inches(rh/100))
                shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(e["color"]);shape.line.fill.background()
            elif e["kind"]=="rect":
                shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if e["radius"] else MSO_SHAPE.RECTANGLE,x,y,Inches(e["w"]/100),Inches(e["h"]/100))
                if e["radius"]:shape.adjustments[0]=min(.2,e["radius"]/min(e["w"],e["h"]))
                shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(e["fill"]);shape.line.fill.background()
            elif e["kind"]=="image":
                iw,ih=Image.open(e["path"]).size;scale=min(e["w"]/iw,e["h"]/ih)
                slide.shapes.add_picture(e["path"],Inches((e["x"]+(e["w"]-iw*scale)/2)/100),Inches((e["y"]+(e["h"]-ih*scale)/2)/100),width=Inches(iw*scale/100),height=Inches(ih*scale/100))
            else:
                shape=slide.shapes.add_textbox(x,y,Inches(e["w"]/100),Inches(e["h"]/100))
                tf=shape.text_frame;tf.clear();tf.word_wrap=True
                tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
                for k,value in enumerate(e["text"].split("\n")):
                    p=tf.paragraphs[0] if k==0 else tf.add_paragraph()
                    p.text=value;p.font.name=e["font"];p.font.size=Pt(e["size"]*.72)
                    p.font.bold=e["bold"];p.font.color.rgb=RGBColor.from_string(e["color"])
                    p.space_after=Pt(e["size"]*.072);p.line_spacing=1.1
        timing=(f"TARGET: {s['seconds']} seconds. " if s["seconds"] else "APPENDIX: use only for questions. ")
        slide.notes_slide.notes_text_frame.text=timing+s["notes"]+"\nSOURCE: "+s["source"]
    prs.save(HERE/"ConeSep_10min.pptx")


def make_html():
    sections=[]
    for i,s in enumerate(SLIDES):
        elements=[]
        for e in s["elements"]:
            style=f"left:{e['x']}px;top:{e['y']}px;"
            if e["kind"]=="line":
                vertical=e["x2"]==e["x"]
                diagonal=e["x2"]!=e["x"] and e["y2"]!=e["y"]
                rw=math.hypot(e["x2"]-e["x"],e["y2"]-e["y"]) if diagonal else e["width"] if vertical else e["x2"]-e["x"]
                rh=e["width"] if diagonal else e["y2"]-e["y"] if vertical else e["width"]
                style+=f"width:{rw}px;height:{rh}px;background:#{e['color']};"
                if diagonal:
                    angle=math.degrees(math.atan2(e["y2"]-e["y"],e["x2"]-e["x"]))
                    style+=f"transform-origin:0 0;transform:rotate({angle}deg);"
                content=""
            else:
                style+=f"width:{e['w']}px;height:{e['h']}px;"
                if e["kind"]=="rect":
                    style+=f"background:#{e['fill']};border-radius:{e['radius']}px;";content=""
                elif e["kind"]=="image":
                    content=f'<img alt="{html.escape(Path(e["path"]).stem)}" src="assets/{Path(e["path"]).name}">'
                else:
                    style+=f"font:{'700' if e['bold'] else '400'} {e['size']}px '{e['font']}',sans-serif;color:#{e['color']};white-space:pre-wrap;line-height:1.28;"
                    content=html.escape(e["text"])
            elements.append(f'<div class="element" style="{style}">{content}</div>')
        sections.append(f'<section class="slide" id="slide-{i+1}" style="background:#{s["bg"]}" aria-label="{html.escape(s["title"])}">'+"".join(elements)+"</section>")
    notes=json.dumps([dict(title=s["title"],seconds=s["seconds"],notes=s["notes"]) for s in SLIDES]).replace("</","<\\/")
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Zero-shot transfer with ConeSep</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0d1725;font-family:'Noto Sans',Arial,sans-serif;overflow:hidden}.slide{position:absolute;width:1600px;height:900px;display:none;transform-origin:top left;overflow:hidden}.slide.active{display:block}.element{position:absolute}.element img{width:100%;height:100%;object-fit:contain}#controls{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);background:#ffffff;color:#252b30;border-top:1px solid #d4d7da;border-radius:0;padding:10px 20px;display:flex;gap:15px;align-items:center;opacity:0;transition:opacity .2s;font-size:13px}body:hover #controls{opacity:1}button{background:none;border:0;color:#252b30;cursor:pointer;font-size:16px}#notes{display:none;position:fixed;right:20px;top:20px;width:430px;max-height:80vh;overflow:auto;padding:24px;background:#fff;color:#14263d;border-radius:0;border:1px solid #d4d7da;font-size:18px;line-height:1.55}#notes.visible{display:block}#notes h2{font-size:21px}@media print{body{background:white;overflow:visible}.slide{display:block!important;position:relative;transform:none!important;left:0!important;top:0!important;page-break-after:always}#controls,#notes{display:none!important}@page{size:1600px 900px;margin:0}}</style>'''
    page+="".join(sections)+'''<nav id="controls"><button id="prev" aria-label="Previous slide">←</button><span id="count"></span><button id="next" aria-label="Next slide">→</button><button id="fullscreen">Full screen</button><button id="toggleNotes">Notes</button><span>← → / Space · F · N</span></nav><aside id="notes"></aside><script>'''
    page+="const notes="+notes+";"
    page+='''let current=Math.max(0,Math.min(notes.length-1,Number(location.hash.slice(1)||1)-1));const slides=[...document.querySelectorAll('.slide')];function resize(){const scale=Math.min(innerWidth/1600,innerHeight/900);slides.forEach(s=>{s.style.transform=`scale(${scale})`;s.style.left=`${(innerWidth-1600*scale)/2}px`;s.style.top=`${(innerHeight-900*scale)/2}px`})}function show(i){current=Math.max(0,Math.min(slides.length-1,i));slides.forEach((s,j)=>s.classList.toggle('active',j===current));document.querySelector('#count').textContent=`${current+1} / ${slides.length}${current>=13?' · appendix':''}`;const n=notes[current];document.querySelector('#notes').replaceChildren();const h=document.createElement('h2');h.textContent=n.title;const t=document.createElement('p');t.textContent=n.seconds?`Target: ${n.seconds} seconds`:'Appendix';const p=document.createElement('p');p.textContent=n.notes;document.querySelector('#notes').append(h,t,p);history.replaceState(null,'','#'+(current+1))}function full(){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}document.querySelector('#prev').onclick=()=>show(current-1);document.querySelector('#next').onclick=()=>show(current+1);document.querySelector('#fullscreen').onclick=full;document.querySelector('#toggleNotes').onclick=()=>document.querySelector('#notes').classList.toggle('visible');addEventListener('keydown',e=>{if(['ArrowRight',' ','PageDown'].includes(e.key)){e.preventDefault();show(current+1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(current-1)}if(e.key.toLowerCase()==='f')full();if(e.key.toLowerCase()==='n')document.querySelector('#notes').classList.toggle('visible');if(e.key==='Home')show(0);if(e.key==='End')show(slides.length-1)});addEventListener('resize',resize);resize();show(current);</script></html>'''
    (HERE/"index.html").write_text(page)


def main():
    assert sum(s["seconds"] for s in SLIDES)==600
    # Validate the copied numeric evidence before building presentation assets.
    evidence=json.loads((ROOT/"results/supervised-zero-shot-report/combined.json").read_text())
    means={r["arm"]:r for r in evidence["rows"] if r["run"]=="laion_pilot" and r["category"]=="mean"}
    assert abs(means["baseline"]["AVG"]-40.67702371453766)<1e-9
    assert abs(means["conesep"]["AVG"]-31.495132491597776)<1e-9
    previews=HERE/"previews";previews.mkdir(exist_ok=True)
    for i,s in enumerate(SLIDES):
        surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H)
        draw_slide(cairo.Context(surface),s,i,qa=True)
        surface.write_to_png(str(previews/f"slide-{i+1:02d}.png"))
    (HERE/"layout_qa.json").write_text(json.dumps({"overflow_count":len(OVERFLOWS),"overflows":OVERFLOWS},indent=2))
    if OVERFLOWS:
        raise ValueError("Text boxes overflow: "+json.dumps(OVERFLOWS))
    make_pdf(SLIDES[:MAIN_COUNT],HERE/"ConeSep_10min.pdf")
    make_pdf(SLIDES,HERE/"ConeSep_10min_with_appendix.pdf")
    make_pptx();make_html()
    notes=["# Zero-shot transfer with ConeSep — 10-minute speaker script\n", "13 main slides including Thank you · 600 seconds total · Appendix for questions only.\n"]
    outline=["# Zero-shot transfer with ConeSep\n", "10-minute presentation. Figures and published results are attributed to Li et al.; local experiment results are labelled separately.\n"]
    elapsed=0
    for i,s in enumerate(SLIDES):
        if s["seconds"]:
            start=f"{elapsed//60}:{elapsed%60:02d}";elapsed+=s["seconds"];end=f"{elapsed//60}:{elapsed%60:02d}"
            label=f"{start}–{end} · {s['seconds']} seconds"
        else:label="Appendix — not part of the 10-minute talk"
        notes.append(f"## {i+1}. {s['title']}\n\n{label}\n\n{s['notes'] or 'Use the slide to answer questions; cite its source.'}\n\nSource: {s['source']}\n")
        outline.append(f"---\n\n## {i+1}. {s['title']}\n\n{label}\n")
        for e in s["elements"]:
            if e["kind"]=="text" and e["y"]<835 and e["text"] not in (s["title"],s["section"]):
                outline.append(e["text"]+"\n")
            if e["kind"]=="image":outline.append(f"![{Path(e['path']).stem}](assets/{Path(e['path']).name})\n")
    (HERE/"SPEAKER_NOTES.md").write_text("\n".join(notes))
    (HERE/"SLIDES.md").write_text("\n".join(outline))
    (HERE/"slides.json").write_text(json.dumps(SLIDES,indent=2))
    manifest={"main_slides":MAIN_COUNT,"appendix_slides":4,"planned_seconds":600,
              "design":"Navy, ivory and brass; serif headings, open tables, no rounded panels",
              "speaker_script_words":sum(len(s["notes"].split()) for s in SLIDES[:MAIN_COUNT]),
              "overflow_count":len(OVERFLOWS),"paper_sha256":hashlib.sha256((ROOT/"paper.pdf").read_bytes()).hexdigest(),
              "evidence_sha256":hashlib.sha256((ROOT/"results/supervised-zero-shot-report/combined.json").read_bytes()).hexdigest(),
              "assets":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ASSETS.iterdir()) if p.is_file()}}
    (HERE/"build_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
