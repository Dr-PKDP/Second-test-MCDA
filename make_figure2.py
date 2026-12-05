#!/usr/bin/env python3
"""Draws Figure 2: expected loss reduction V(p) for four AUC values and four
loss ratios (C_FP = 1, C_FN = r). Writes figure2.svg and figure2.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from run_analysis import V_auc  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
                     "ytick.color": "black", "axes.edgecolor": "black"})

p = np.linspace(0.001, 0.999, 2000)
colors = ["#1f5fa8", "#2b8a3e", "#d08a1e", "#b8322a"]
ratios = [1, 2, 5, 10]
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.1), sharex=True)
axes = axes.ravel()
for k, (ax, auc) in enumerate(zip(axes, [0.70, 0.80, 0.90, 0.95])):
    for r, c in zip(ratios, colors):
        ax.plot(p, V_auc(p, auc, r, 1.0), color=c, lw=1.3,
                label=rf"$C_{{\mathrm{{FN}}}}/C_{{\mathrm{{FP}}}} = {r}$")
        ax.axvline(1 / (1 + r), color=c, ls=":", lw=0.9)
    ax.set_title(f"AUC = {auc:.2f}", fontsize=9, pad=3)
    ax.set_xlim(0, 1)
    if k >= 2:
        ax.set_xlabel(r"Posterior probability $p$", labelpad=1)
    if k % 2 == 0:
        ax.set_ylabel(r"Expected loss reduction $V(p)$", labelpad=2)
    ax.tick_params(labelsize=8, length=2.5, pad=1.5)
    ax.grid(alpha=0.25, lw=0.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.4)
fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.6, rect=(0, 0.05, 1, 1))
fig.savefig("figure2.svg")
fig.savefig("figure2.png", dpi=400)
