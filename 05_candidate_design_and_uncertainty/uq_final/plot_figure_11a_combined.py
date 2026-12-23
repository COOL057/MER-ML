from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
source = out.parents[2] / "08_二审意见4区间独立性核查" / "B_三项统计分析"
data = pd.read_csv(source / "01_records.csv")
targets = ["Rm", "Re", "A", "Ak"]
overall = data.groupby("target").hit_zone.mean()
navy, grey = "#0B2545", "#526D88"
sizes = {"png": (7, 1567 / 600), "tiff": (7, 1567 / 600),
         "pdf": (504.014375 / 72, 187.931875 / 72),
         "svg": (504.015781 / 72, 187.934531 / 72)}
plt.rcParams.update({"mathtext.fontset":"stix", "font.family": "Times New Roman", "font.size": 9,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": .65})


fig, axes = plt.subplots(1, 4, sharey=True)
fig.subplots_adjust(left=.073, right=.929, bottom=1-169.06/187.934531, top=1-7.2/187.934531, wspace=.225)
for i, (ax, target, limit) in enumerate(zip(axes, targets, [400, 400, 12, 48])):
    groups = data[data.target == target].groupby("zone_id")
    coverage = 100 * groups.hit_zone.mean()
    width = groups.zone.mean()
    ax.set(xlim=(-.6, 8.6), ylim=(0, 126), yticks=range(0, 101, 25))
    ax.set_xticks(range(9), [f"Z{j}" for j in range(9)])
    ax.tick_params(direction="in", top=True, colors="black", pad=2, labelsize=8, length=3)
    ax.grid(ls="--", lw=.5, color="#E9EDF2")
    ax.axvspan(5.58, 6.42, color="#F0F2F5", zorder=0)
    ax.text(6, 44, "Warning", rotation=90, color=grey, fontsize=7, va="center", ha="center")
    ax.text(.04, .953, f"Overall coverage: {overall[target]:.1%}", transform=ax.transAxes,
            color=navy, fontsize=6.6, va="top")
    ax.text(.96, .964, target, transform=ax.transAxes, weight="bold", fontsize=10,
            ha="right", va="top")
    right = ax.twinx()
    right.set(ylim=(0, 1.26 * limit), yticks=range(0, limit + 1, limit // 4))
    right.tick_params(direction="in", pad=2, colors="black", labelsize=8, length=3)
    right.spines[:].set_visible(False)
    bars = right.bar(width.index, width, width=.59, color="#C5D5E5", edgecolor=grey,
                     linewidth=.55, label="Mean half-width")
    ax.set_zorder(2)
    ax.patch.set_visible(False)
    points, = ax.plot(coverage.index, coverage, "o", ms=3.8, mfc="white", mec=navy,
                      mew=1.15, label="Coverage")
    if i == 0:
        ax.set_ylabel("Empirical coverage (%)", weight="bold", fontsize=10, color="black")
        ax.legend(handles=[points, bars], loc="upper center", bbox_to_anchor=(.5, .895),
                  ncol=2, frameon=False, fontsize=6.3, handlelength=.9, handletextpad=.28,
                  columnspacing=.8, borderaxespad=0)
    if i == 3:
        right.set_ylabel("Mean half-width", weight="bold", fontsize=10, color="black")

for ext, size in sizes.items():
    fig.set_size_inches(*size)
    fig.savefig(out / f"Figure_11a_1_combined.{ext}", dpi=600,
                **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
plt.close(fig)
