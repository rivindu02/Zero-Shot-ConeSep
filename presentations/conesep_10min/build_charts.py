"""Render standalone presentation charts with Matplotlib. No model execution."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/tmp/conesep-presentation-charts")
OUT.mkdir(exist_ok=True)
NAVY, TEAL, CORAL, MUTED = "#20252A", "#2B4C68", "#8B4A40", "#70777D"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "svg.fonttype": "none"})

fig, ax = plt.subplots(figsize=(9.4, 4.6))
noise = [0, 20, 50, 80]
for values, label, color in [([65.73, 64.97, 63.77, 59.77], "ConeSep", TEAL),
                              ([65.09, 63.97, 61.86, 57.63], "TME", MUTED)]:
    ax.plot(noise, values, color=color, lw=3.2, marker="o", ms=8, label=label)
    for x, y in zip(noise, values):
        dy = 0.35 if label == "ConeSep" else -0.8
        ax.text(x, y+dy, f"{y:.2f}", color=color, ha="center", fontsize=13)
ax.set(xlim=(-5, 85), ylim=(55.5, 68.4), xticks=noise,
       xlabel="Injected correspondence noise (%)", ylabel="FashionIQ AVG (%)")
ax.grid(axis="y", color="#E2E8ED", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=9)
ax.legend(frameon=False, loc="lower left", ncol=2)
fig.tight_layout(pad=1.3)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"paper_noise_robustness.{ext}", dpi=220, facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9.4, 4.6))
x = np.arange(3)
baseline = [30.55975848774408, 50.79428894133124, 40.67702371453766]
conesep = [22.210496292881487, 40.779768690314064, 31.495132491597776]
for offset, values, color, label in [(-0.19, baseline, TEAL, "Contrastive baseline"),
                                    (0.19, conesep, CORAL, "ConeSep")]:
    bars = ax.bar(x+offset, values, width=0.33, color=color, label=label, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=7, fontsize=15, color=NAVY)
ax.set(xticks=x, xticklabels=["Mean R@10", "Mean R@50", "AVG"], ylim=(0, 65),
       ylabel="FashionIQ validation (%)")
ax.grid(axis="y", color="#E2E8ED", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=9)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=14)
fig.tight_layout(pad=1.3)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"pilot_results.{ext}", dpi=220, facecolor="white")
plt.close(fig)
print("Charts saved to", OUT)

# Typeset equations with the same standard scientific renderer as the plots.
from matplotlib.mathtext import math_to_image
plt.rcParams["mathtext.fontset"] = "stix"
equations = {
    "equation_similarity": r"$S_{ij}=\max_k(q_i^\top g_{jk})/\tau$",
    "equation_baseline": r"$\mathcal{L}_{\mathrm{base}}=\frac{1}{2}[\mathrm{CE}(S,y)+\mathrm{CE}(S^\top,y)]$",
    "equation_conesep": r"$\mathcal{L}=\mathcal{L}_{\mathrm{robust}}+\kappa\mathcal{L}_{\mathrm{ul}}+\zeta\mathcal{L}_{\mathrm{intra}}$",
    "equation_transport": r"$\min_P\;\langle P,C_{\mathrm{masked}}\rangle-\epsilon H(P)$",
}
from matplotlib.font_manager import FontProperties
for name, equation in equations.items():
    for ext in ("png", "svg"):
        math_to_image(equation, OUT/f"{name}.{ext}", prop=FontProperties(size=32),
                      dpi=240, format=ext, color=NAVY)
