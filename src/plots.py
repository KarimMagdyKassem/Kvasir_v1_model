"""Every figure used in the notebook and in the report."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from . import config as C

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#b9bdc3", "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe2fa", "#7fb2ee", "#257de0", "#123f73"])
SHORT = ["dyed-lifted", "dyed-margins", "esophagitis", "cecum", "pylorus", "z-line", "polyps", "ulc-colitis"]
NICE = {"endovlm": "EndoVLM (ViT-B/16)", "cnn": "Custom CNN"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9.5, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e9ebee", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(C.FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    return fig


def class_distribution(df):
    """Number of images in every class."""
    n = df.groupby("label").size()
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    y = np.arange(C.NUM_CLASSES)[::-1]
    ax.barh(y, n, height=0.62, color=BLUE)
    for yi, t in zip(y, n):
        ax.text(t + 6, yi, str(t), va="center", color=INK, fontsize=8.5)
    ax.set_yticks(y, C.CLASSES)
    ax.set_xlim(0, 560), ax.set_xticks(range(0, 501, 100))
    ax.set_xlabel("number of images")
    ax.grid(axis="y", visible=False)
    return save(fig, "class_distribution")


def image_grid(rows, name, row_titles=None, col_titles=None, size=1.25, title_size=8):
    """rows: list of lists of images."""
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0 and row_titles:
                ax.set_ylabel(row_titles[r], rotation=0, ha="right", va="center", fontsize=title_size, color=INK)
            if r == 0 and col_titles:
                ax.set_title(col_titles[c], fontsize=title_size, loc="center")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    return save(fig, name)


def curves(runs, name):
    """Training vs validation loss and accuracy. runs = {title: result dict}."""
    fig, axes = plt.subplots(2, len(runs), figsize=(3.7 * len(runs), 4.8), squeeze=False, sharey="row")
    for k, (title, r) in enumerate(runs.items()):
        ep = [h["epoch"] for h in r["history"]]
        for ax, m, lab in ((axes[0, k], "loss", "loss"), (axes[1, k], "acc", "accuracy")):
            ax.plot(ep, [h[f"train_{m}"] for h in r["history"]], color=BLUE, label="training")
            ax.plot(ep, [h[f"val_{m}"] for h in r["history"]], color=ORANGE, label="validation")
            if r["config"]["patience"]:
                ax.axvline(r["kept_epoch"], color=MUTED, lw=1, ls=":")
            if k == 0:
                ax.set_ylabel(lab)
        axes[0, k].set_title(title)
        axes[1, k].set_xlabel("epoch")
    top = 1.15 * max(h["train_loss"] for r in runs.values() for h in r["history"])
    if axes[0, 0].get_ylim()[1] > top:          # a single extreme validation loss would flatten all other curves
        axes[0, 0].set_ylim(0, top)
    axes[0, 0].legend(fontsize=8.5)
    fig.tight_layout()
    return save(fig, name)


def tuning(tables, name):
    """Validation accuracy for every tested value; the selected value is blue."""
    factors = ["lr", "batch_size", "epochs", "patience"]
    titles = ["Learning rate", "Batch size", "Number of epochs", "Early stopping (patience)"]
    fig, axes = plt.subplots(len(tables), 4, figsize=(11, 2.7 * len(tables)), squeeze=False, sharey="row")
    for r, (model, t) in enumerate(tables.items()):
        for ax, f, title in zip(axes[r], factors, titles):
            d = t[t.factor == f]
            v, x = d.val_accuracy.values * 100, np.arange(len(d))
            best = np.lexsort((d.val_loss.values, -v))[0]        # a tie goes to the lower validation loss
            ax.plot(x, v, color=GRAY, lw=1.5, zorder=1)
            ax.scatter(x, v, s=60, color=[BLUE if i == best else GRAY for i in x], edgecolor="white", linewidth=1.2, zorder=3)
            for i, q in enumerate(v):
                ax.annotate(f"{q:.1f}", (i, q), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=INK,
                            fontweight="bold" if i == best else "normal")
            ax.set_xticks(x, [f"{float(q):.0e}".replace("e-0", "e-") for q in d.value] if f == "lr" else d.value)
            ax.set_xlim(-0.5, len(d) - 0.5)
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(title)
        lo, hi = t.val_accuracy.min() * 100, t.val_accuracy.max() * 100
        axes[r, 0].set_ylim(lo - 2, hi + 3)
        axes[r, 0].set_ylabel(f"{NICE[model]}\nvalidation accuracy (%)")
    fig.tight_layout()
    return save(fig, name)


def confusion(y, preds, name):
    """Confusion matrices side by side. preds = {title: predicted labels}."""
    fig, axes = plt.subplots(1, len(preds), figsize=(4.9 * len(preds), 4.6), squeeze=False)
    for k, (title, p) in enumerate(preds.items()):
        cm, ax = confusion_matrix(y, p, labels=range(C.NUM_CLASSES)), axes[0, k]
        ax.imshow(cm, cmap=BLUES)
        for i in range(C.NUM_CLASSES):
            for j in range(C.NUM_CLASSES):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8.5,
                            color="white" if cm[i, j] > cm.max() * 0.45 else INK)
        ax.set_xticks(range(C.NUM_CLASSES), SHORT, rotation=45, ha="right")
        ax.set_yticks(range(C.NUM_CLASSES), SHORT if k == 0 else [])
        ax.set_xlabel("predicted class")
        if k == 0:
            ax.set_ylabel("true class")
        ax.set_title(f"{title} (accuracy {(y == p).mean():.1%})")
        ax.grid(False)
    fig.tight_layout()
    return save(fig, name)


def bonus(tables, name):
    """One dot per seed and a line at the mean, for every version of the bonus study."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 2.9), squeeze=False)
    for ax, (model, d) in zip(axes[0], tables.items()):
        order = list(d)[::-1]
        for i, v in enumerate(order):
            s = np.array(d[v]) * 100
            col = GRAY if v.startswith("baseline") else BLUE
            ax.plot([s.mean()] * 2, [i - 0.26, i + 0.26], color=INK, lw=2)
            ax.scatter(s, [i] * len(s), color=col, s=46, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(1.01, i, f"{s.mean():.1f}", transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("test accuracy (%)")
        ax.set_title(f"{NICE[model]}: dot = one seed, line = mean")
    fig.tight_layout()
    return save(fig, name)
