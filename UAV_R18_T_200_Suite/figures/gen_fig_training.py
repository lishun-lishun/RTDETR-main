"""Paper-ready figures, generated exclusively from validation/training data."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

STYLE = {"R18": ("#445569", "-", "o"), "T1": ("#0072B2", "--", "s"), "T8": ("#D55E00", "-.", "^")}


def traces(ax, curves, title, column, *, window=1, gap=False):
    for name, rows in curves.items():
        if gap and name == "R18":
            continue
        color, line, marker = STYLE[name]
        y = np.array([r[column] for r in rows])
        if gap:
            y = 100 * (y - np.array([r[column] for r in curves["R18"]]))
        if window > 1:
            y = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window, len(rows) + 1), y, color=color, linestyle=line, lw=1.3,
                marker=marker, markersize=3, markevery=max(1, len(rows) // 10), label=name)
    n = len(curves["R18"])
    if n >= 150:
        ax.axvline(150, color="#9BA2A8", lw=0.9, ls=":", zorder=0)
    if gap:
        ax.axhline(0, color="#445569", lw=0.9, zorder=0)
    ax.set_title(title, loc="left", pad=7)
    ax.set_xlim(1, n)
    if n == 200:
        ax.set_xticks([1, 50, 100, 150, 200])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.grid(axis="y", color="#DDE3E7", lw=0.6)
    ax.tick_params(length=2)


def export(fig, axes, out, name, title):
    fig.suptitle(title, x=0.07, y=0.985, ha="left", fontsize=13, weight="bold")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper right", bbox_to_anchor=(0.98, 0.994), frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.tight_layout(rect=(0.01, 0.01, 0.995, 0.94), h_pad=1.7, w_pad=1.3)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_curves(out, curves):
    fields = [(f"{part}/{loss}_loss", f"{label}  /  {caption}")
              for part, label in (("train", "Train"), ("val", "Validation"))
              for loss, caption in (("giou", "GIoU loss"), ("cls", "Classification loss"), ("l1", "L1 loss"))]
    fields += [("Precision", "Precision"), ("Recall", "Recall"), ("lr/pg0", "Learning rate"),
               ("AP50", "AP50"), ("AP75", "AP75"), ("AP50_95", "AP50:95")]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(4, 3, figsize=(11.4, 10))
        for ax, (key, title) in zip(axes.flat, fields):
            traces(ax, curves, title, key)
        export(fig, axes, out, "training_curves", "DUT-Anti-UAV    /    Training and validation")
        if len(curves["R18"]) < 200:
            return
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
        for i, (window, gap, title) in enumerate([(1, False, "AP50:95 by epoch"),
                                                  (20, False, "AP50:95, trailing 20 epochs"),
                                                  (1, True, "Difference from R18 (pp)"),
                                                  (20, True, "Difference from R18, trailing 20 epochs (pp)")]):
            ax = axes.flat[i]
            traces(ax, curves, title, "AP50_95", window=window, gap=gap)
            if window == 20:
                ax.set_xlim(100, 200)
                ax.set_xticks([100, 125, 150, 175, 200])
                ys = np.concatenate([line.get_ydata()[line.get_xdata() >= 100] for line in ax.lines
                                     if line.get_label() in STYLE])
                lo, hi = min(ys), max(ys)
                if gap:
                    lo, hi = min(lo, 0), max(hi, 0)
                pad = max((hi - lo) * 0.12, 0.001)
                ax.set_ylim(lo - pad, hi + pad)
        export(fig, axes, out, "convergence", "Validation    /    150 vs. 200 epochs")
