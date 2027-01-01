#!/usr/bin/env python
"""Draw the dataset figures from the small files describe_line.py and describe_effects.py write.

    python scripts/figures/plot_datasets.py --data SUMMARIES --out FIGURES [--runs RUNS]

``--runs`` holds the scored K562 comparison (four JSON files already written by the k562_pair job);
without it the score half of the screen-design figure is skipped rather than typed in by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from scripts.figures.lines import LINES  # noqa: E402

INK, MUTED, HAIR, REST = "#191919", "#666666", "#e4e4e4", "#d3d3d3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# The kind of screen is the one identity that runs through every cross-line figure.
DESIGN = {"curated": AQUA, "essential": BLUE, "genome-wide": ORANGE}
DESIGN_LABEL = {
    "curated": "curated set",
    "essential": "essential-gene library",
    "genome-wide": "genome-wide library",
}
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0b2f61"]
)
KEYS = list(LINES)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.8,
    "axes.labelcolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "xtick.minor.size": 0, "ytick.major.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": HAIR, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white",
})


def compact(value, _=None) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.3g}M"
    if value >= 1e4:
        return f"{value / 1e3:.3g}K"
    return f"{value:,.0f}" if value >= 1 or value == 0 else f"{value:g}"


def wrap(note: str, width: float) -> str:
    """The caption, folded to the figure's width. Explicit breaks in it are kept."""
    import textwrap

    per_line = int(width * 16.5)
    return "\n".join(line for part in note.split("\n")
                     for line in textwrap.wrap(part, per_line) or [""])


def save(fig, out: Path, name: str, title: str, note: str) -> None:
    height = fig.get_size_inches()[1]
    note = wrap(note, fig.get_size_inches()[0])
    fig.suptitle(title, x=0.012, y=1 - 0.10 / height, ha="left", va="top", fontsize=12.5,
                 fontweight="bold")
    fig.text(0.012, 1 - 0.36 / height, note, ha="left", va="top", fontsize=8.5, color=MUTED,
             linespacing=1.4)
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(name, flush=True)


def layout(width, height, note_lines, *args, bottom=0.0, **kwargs):
    """A figure whose axes start below a title and ``note_lines`` lines of caption."""
    fig, axes = plt.subplots(*args, figsize=(width, height), layout="constrained", **kwargs)
    head = 0.48 + 0.17 * note_lines
    fig.get_layout_engine().set(rect=(0, bottom / height, 1, 1 - (head + bottom) / height))
    return fig, axes


def row_labels(ax, keys) -> None:
    ax.set_yticks(range(len(keys)), [LINES[k].label for k in keys], color=INK)
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.grid(False, axis="y")


def design_legend(fig, y=0.005) -> None:
    fig.legend(
        [Line2D([], [], marker="o", ls="", color=c, ms=7) for c in DESIGN.values()],
        [DESIGN_LABEL[d] for d in DESIGN], loc="lower left", bbox_to_anchor=(0.005, y), ncol=3,
        handletextpad=0.3, columnspacing=1.6,
    )


def spans(ax, rows, colours, log=True, fmt=compact, label=True) -> None:
    """One row each: 5th-95th percentile hairline, middle half thick, median dot and its value."""
    for y, (values, colour) in enumerate(zip(rows, colours, strict=True)):
        lo, q1, mid, q3, hi = np.nanpercentile(values, [5, 25, 50, 75, 95])
        ax.plot([lo, hi], [y, y], color=colour, lw=1.4, alpha=0.55, solid_capstyle="round")
        ax.plot([q1, q3], [y, y], color=colour, lw=6, alpha=0.45, solid_capstyle="round")
        ax.plot(mid, y, "o", color=colour, ms=8, mec="white", mew=1.5)
        if label:
            ax.annotate(fmt(mid), (mid, y), (0, 7), textcoords="offset points", ha="center",
                        fontsize=8)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
        ax.xaxis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- per-line UMAPs


def _points(ax, xy, colour, size, **kwargs):
    return ax.scatter(xy[:, 0], xy[:, 1], c=colour, s=size, lw=0, rasterized=True, **kwargs)


def _groups(ax, xy, member, colours, names, title, size) -> None:
    """Named groups in colour over everything else in grey, drawn in random order."""
    order = np.random.default_rng(0).permutation(len(xy))
    palette = np.array([REST, *colours])
    code = np.zeros(len(xy), dtype=int)
    for i, mask in enumerate(member, start=1):
        code[mask] = i
    rest = order[code[order] == 0]
    front = order[code[order] > 0]
    _points(ax, xy[rest], REST, size)
    _points(ax, xy[front], palette[code[front]], size * (1 if len(front) > 4000 else 3))
    ax.set_title(title)
    ax.legend([Line2D([], [], marker="o", ls="", color=c, ms=5.5) for c in colours], names,
              loc="upper left", bbox_to_anchor=(-0.02, 0.0), ncol=1, fontsize=7.8,
              handletextpad=0.2, labelspacing=0.25, borderaxespad=0.1)


def _least_mixed(labels, core, mixing, minimum=40):
    """The three groups whose cells sit most among their own, as (names, masks, scores, sizes).

    A small group scores high on little evidence -- 200 cells that keep to themselves beat 50,000
    that mostly do -- so the group's size is carried out with its score and ends up on the legend.
    """
    names, sizes = np.unique(labels[core], return_counts=True)
    names, sizes = names[sizes >= minimum], sizes[sizes >= minimum]
    score = np.array([np.nanmean(mixing[labels[core] == n]) for n in names])
    top = np.argsort(-score)[:3]
    return names[top], [labels == names[i] for i in top], score[top], sizes[top]


def colourbar(ax, dots):
    bar = ax.figure.colorbar(dots, cax=ax.inset_axes([0.02, -0.06, 0.7, 0.03]),
                             orientation="horizontal")
    bar.outline.set_visible(False)
    return bar


def labels_of(z, name: str) -> np.ndarray:
    """A per-cell label column, stored as codes and names where there are millions of cells."""
    if f"{name}_codes" in z:
        return z[f"{name}_names"][z[f"{name}_codes"]]
    return z[name]


def umap_figure(key: str, data: Path, out: Path) -> None:
    line = LINES[key]
    z = np.load(data / f"{key}_umap.npz")
    s = np.load(data / f"{key}_summary.npz")
    xy, core, target = z["umap"], z["core"], labels_of(z, "target")
    control = target == line.control
    whole = bool(core.all()) and len(core) == int(s["cells"].sum())
    size = float(np.clip(1.2e6 / len(xy), 0.06, 1.6))
    if whole:
        note = (
            f"EVERY cell: {len(xy):,} of them, {(~control).sum():,} perturbed and "
            f"{control.sum():,} non-targeting controls. Counts per 10,000, log1p, 2,000 variable "
            "genes, 50 principal components, 15 neighbours. The genes, the components and the "
            "cell-cycle reference set come from "
            + ("all of them" if int(z["basis_cells"]) >= len(xy)
               else f"a sample of {int(z['basis_cells']):,} and are applied to all of them")
            + ". No batch correction."
            + ("" if bool(z["seeded"]) else " Too large to embed with a fixed seed, so this "
               "layout is one of many the same data would give.")
        )
    else:
        note = (
            f"{core.sum():,} of {s['cells'].sum():,} cells, drawn at random: "
            f"{(core & ~control).sum():,} perturbed and {(core & control).sum():,} controls "
            f"(controls are {s['cells'][s['is_control']].sum() / s['cells'].sum():.1%} of the full "
            f"data), plus {(~core).sum()} extra cells of the three\nstrongest perturbations. "
            "Counts per 10,000, log1p, 2,000 variable genes, 50 principal components, 15 "
            "neighbours. No batch correction."
        )
    lines = len(wrap(note, 9.6).split("\n"))
    fig, axes = layout(9.6, 8.6 + 0.17 * max(lines - 2, 0), lines, 2, 3)
    fig.get_layout_engine().set(h_pad=0.13)
    ax = axes.ravel()

    def batches(axis, labels, mixing, noun):
        total = len(np.unique(labels))
        if total <= 3:
            names = np.unique(labels)
            _groups(axis, xy, [labels == n for n in names], [BLUE, ORANGE, AQUA][:total],
                    [str(n).title() for n in names], f"Batch (all {total})", size)
            return
        names, masks, score, sizes = _least_mixed(labels, core, mixing)
        names = [f"{noun.lower()} {n}" if n.isdigit() else n for n in names]
        _groups(axis, xy, masks, [BLUE, ORANGE, AQUA],
                [f"{n} ({compact(c)} cells): {v:.0f}x chance" if v >= 10
                 else f"{n} ({compact(c)} cells): {v:.1f}x chance"
                 for n, v, c in zip(names, score, sizes, strict=True)],
                f"{noun}: the 3 least mixed of {total}", size)

    batches(ax[0], labels_of(z, "batch"), z["mixing_batch"], "Batch")
    _groups(ax[1], xy, [~control, control], [REST, BLUE], ["perturbed", "non-targeting control"],
            "Control or perturbed", size)
    norm = LogNorm(*np.percentile(z["umi"], [1, 99]))
    dots = _points(ax[2], xy, z["umi"], size, cmap=SEQUENTIAL, norm=norm)
    ax[2].set_title("Total counts per cell")
    bar = colourbar(ax[2], dots)
    lo, hi = norm.vmin, norm.vmax
    ticks = [t for t in (1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5) if lo <= t <= hi]
    bar.set_ticks(ticks, labels=[compact(t) for t in ticks])
    bar.ax.xaxis.set_minor_formatter(NullFormatter())

    phase = z["phase"]
    _groups(ax[3], xy, [phase == p for p in ("G1", "S", "G2M")], [BLUE, ORANGE, AQUA],
            ["G1", "S", "G2/M"], "Cell cycle phase", size)
    strong = [str(g) for g in z["strong"]]
    _groups(ax[4], xy, [target == g for g in strong], [BLUE, ORANGE, AQUA],
            [f"{g} ({(target == g).sum()} cells)" for g in strong],
            "Three strongest perturbations", size)
    if "mixing_channel" in z:
        batches(ax[5], labels_of(z, "channel"), z["mixing_channel"], "Channel")
    else:
        mixing = z["mixing_batch"]
        inner = xy[core]
        order = np.argsort(np.nan_to_num(mixing))
        dots = _points(ax[5], inner[order], np.clip(mixing[order], 0, 8), size, cmap=SEQUENTIAL,
                       vmin=0, vmax=8)
        ax[5].set_title("Neighbours from own batch, x chance")
        bar = colourbar(ax[5], dots)
        bar.set_ticks([1, 4, 8], labels=["1", "4", "8+"])
    lo, hi = np.percentile(xy, [0.1, 99.9], axis=0)
    for a in ax:
        a.set(xticks=[], yticks=[], xlim=(lo[0] - 1, hi[0] + 1), ylim=(lo[1] - 1, hi[1] + 1))
        a.spines[:].set_visible(False)
        a.set_box_aspect(1)
    save(fig, out, f"umap_{key}", f"{line.label} ({line.source})", note)


# ---------------------------------------------------------------- cross-line figures


def load_summaries(data: Path) -> dict:
    return {k: dict(np.load(data / f"{k}_summary.npz")) for k in KEYS}


def available(data: Path, suffix: str) -> list[str]:
    """The lines whose files are in hand, so a figure can be drawn before every job finishes."""
    missing = [k for k in KEYS if not (data / f"{k}_{suffix}.npz").exists()]
    if missing:
        print(f"no {suffix} yet for {', '.join(missing)}", flush=True)
    return [k for k in KEYS if k not in missing]


def screen_size(summary, out: Path) -> None:
    fig, axes = layout(9.6, 4.6, 2, 1, 3, bottom=0.4, sharey=True,
                       gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    colours = [DESIGN[LINES[k].design] for k in KEYS]
    perturbed = [~summary[k]["is_control"] for k in KEYS]
    n = [p.sum() for p in perturbed]
    axes[0].barh(range(len(KEYS)), n, color=colours, height=0.5)
    for y, value in enumerate(n):
        axes[0].annotate(f"{value:,}", (value, y), (4, 0), textcoords="offset points",
                         va="center", fontsize=8)
    axes[0].set(title="Genes perturbed", xlim=(0, max(n) * 1.25))
    # One style for the whole axis: this one reaches 18K, so every tick is compact.
    thousands = FuncFormatter(lambda v, _=None: f"{v / 1e3:g}K" if v else "0")
    axes[0].xaxis.set_major_formatter(thousands)
    spans(axes[1], [summary[k]["cells"][p] for k, p in zip(KEYS, perturbed, strict=True)], colours)
    axes[1].set_title("Cells per perturbation")
    spans(axes[2], [summary[k]["batches"][p] for k, p in zip(KEYS, perturbed, strict=True)],
          colours)
    kolf = KEYS.index("kolf")
    channels = summary["kolf"]["channels"][perturbed[kolf]]
    lo, mid, hi = np.percentile(channels, [5, 50, 95])
    axes[2].plot([lo, hi], [kolf + 0.32] * 2, color=MUTED, lw=1.2)
    axes[2].plot(mid, kolf + 0.32, "o", color="white", mec=MUTED, ms=6)
    axes[2].annotate(f"{mid:.0f} channels", (hi, kolf + 0.32), (5, 0),
                     textcoords="offset points", va="center", fontsize=8, color=MUTED)
    axes[2].set_title("Batches per perturbation")
    row_labels(axes[0], KEYS)
    design_legend(fig)
    save(fig, out, "screen_size", "How each screen is laid out",
         "Every cell counted. Dot: median perturbation. Thick bar: middle half. Thin line: 5th to "
         "95th percentile.\nIn KOLF2.1J each perturbation sits in one batch, so only its channels "
         "carry replication.")


def depth(summary, out: Path) -> None:
    fig, axes = layout(9.6, 4.4, 2, 1, 2, bottom=0.4, sharey=True)
    colours = [DESIGN[LINES[k].design] for k in KEYS]
    # The stored values are 1,001 evenly spaced quantiles of all cells, so percentiles of them are
    # percentiles of the cells.
    spans(axes[0], [summary[k]["umi_q"] for k in KEYS], colours)
    axes[0].set_title("Total counts per cell")
    spans(axes[1], [summary[k]["detected_q"] for k in KEYS], colours)
    axes[1].set_title("Genes detected per cell")
    axes[1].set_xticks([1e3, 2e3, 5e3, 1e4], ["1,000", "2,000", "5,000", "10K"])
    row_labels(axes[0], KEYS)
    for y, k in enumerate(KEYS):
        axes[1].annotate(f"of {summary[k]['n_axis']:,}", (1.0, y),
                         xycoords=("axes fraction", "data"), ha="right", va="center",
                         fontsize=8, color=MUTED)
    lo, hi = axes[1].get_xlim()
    axes[1].set_xlim(lo, hi * 1.9)
    design_legend(fig)
    save(fig, out, "depth_per_cell", "How deeply each cell is sequenced",
         "Every cell counted; same marks as the screen layout figure. Genes detected is limited "
         "by how many genes each file kept (right),\nso compare it only between files with a "
         "similar number.")


def _overlap(ax, sets, title) -> None:
    n = len(KEYS)
    size = np.array([[len(sets[a] & sets[b]) for b in KEYS] for a in KEYS])
    share = size / np.array([[min(len(sets[a]), len(sets[b])) for b in KEYS] for a in KEYS])
    shown = np.where(np.tri(n, dtype=bool), share, np.nan)
    ax.imshow(shown, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for i in range(n):
        for j in range(i + 1):
            ax.text(j, i, f"{size[i, j]:,}", ha="center", va="center", fontsize=7.4,
                    fontweight="bold" if i == j else "normal",
                    color="white" if share[i, j] > 0.5 else INK)
    labels = [LINES[k].label for k in KEYS]
    ax.set_yticks(range(n), labels, color=INK)
    ax.set_xticks(range(n), labels, rotation=40, ha="right", color=INK)
    ax.set_xticks(np.arange(n - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(n - 1) + 0.5, minor=True)
    ax.grid(False)
    ax.grid(True, which="minor", color="white", lw=2)
    ax.spines[:].set_visible(False)
    ax.set_title(title)


def gene_overlap(summary, out: Path) -> None:
    fig, axes = layout(11.4, 5.6, 2, 1, 2)
    perturbed = {k: set(summary[k]["targets"][~summary[k]["is_control"]]) for k in KEYS}
    _overlap(axes[0], perturbed, "Genes perturbed in both")
    _overlap(axes[1], {k: set(summary[k]["genes"]) for k in KEYS}, "Genes measured in both")
    save(fig, out, "gene_overlap", "What the lines have in common",
         "Counts of shared gene symbols; the diagonal is each line's own total. Darker means the "
         "overlap covers more of the smaller set.\nMatched on symbol as written in each file, so "
         "renamed genes count as missing.")


def effect_sizes(data: Path, out: Path) -> None:
    z = np.load(data / "effects_summary.npz")
    colours = [DESIGN[LINES[k].design] for k in KEYS]
    fig, axes = layout(9.6, 4.6, 2, 1, 3, bottom=0.4, sharey=True)
    spans(axes[0], [z[f"{k}/shared/rms"] for k in KEYS], colours, fmt=lambda v, _=None: f"{v:.2g}")
    axes[0].set_title("Measured effect size (rms)")
    spans(axes[1], [np.sign(z[f"{k}/shared/signal"]) * np.sqrt(np.abs(z[f"{k}/shared/signal"]))
                    for k in KEYS], colours, log=False, fmt=lambda v, _=None: f"{v:.3f}")
    axes[1].set_title("Reproducible part (signed rms)")
    spans(axes[2], [z[f"{k}/shared/halves_r"] for k in KEYS], colours, log=False,
          fmt=lambda v, _=None: f"{v:.2f}")
    axes[2].set_title("Correlation between halves")
    for a in axes[1:]:
        a.axvline(0, color=MUTED, lw=0.9)
    row_labels(axes[0], KEYS)
    design_legend(fig)
    save(fig, out, "effect_sizes", "Effect sizes, and how much of each reproduces",
         f"Every perturbation, on the {len(z['shared_genes']):,} genes all nine effect files "
         "share. The reproducible part compares two halves of each perturbation's cells,\nso "
         "sampling noise averages to zero in it, while it inflates the measured size.")


def screen_design(data: Path, runs: Path | None, out: Path) -> None:
    z = np.load(data / "effects_summary.npz")
    essential = set(z["k562ess_common/targets"])
    wide = z["k562gwps/targets"]
    inside = np.array([t in essential for t in wide])
    groups = [
        ("Essential screen", z["k562ess_common/own/halves_r"], z["k562ess_common/cells"], BLUE),
        ("Genome-wide screen,\nsame essential genes", z["k562gwps/own/halves_r"][inside],
         z["k562gwps/cells"][inside], ORANGE),
        ("Genome-wide screen,\nall other genes", z["k562gwps/own/halves_r"][~inside],
         z["k562gwps/cells"][~inside], ORANGE),
    ]
    fig, axes = layout(9.6, 3.9, 2, 1, 2 if runs else 1,
                       gridspec_kw={"width_ratios": [1.15, 1]} if runs else None)
    first = axes[0] if runs else axes
    spans(first, [g[1] for g in groups], [g[3] for g in groups], log=False,
          fmt=lambda v, _=None: f"{v:.2f}")
    first.set_yticks(range(3), [f"{g[0]}\n{len(g[1]):,} genes, {np.median(g[2]):.0f} cells each"
                                for g in groups], color=INK)
    first.set_ylim(2.6, -0.6)
    first.grid(False, axis="y")
    first.axvline(0, color=MUTED, lw=0.9)
    first.set_title("Correlation between halves of each effect")
    if runs:
        ax = axes[1]
        names = ["mean effect", "STRING, linear", "limit of the data"]
        for y, screen in enumerate(("k562ess", "k562gwps")):
            scores = json.loads((runs / f"{screen}_common_string.json").read_text())["results"]
            ceiling = json.loads((runs / f"{screen}_common_ceiling.json").read_text())
            clean = next(v for k, v in scores.items() if "clean" in k)
            values = [clean["mean_effect"]["delta_pearson"], clean["linear"]["delta_pearson"],
                      ceiling["split_half_full_depth"]]
            ax.plot([values[0], values[2]], [y, y], color=REST, lw=2, zorder=1)
            for i, (value, colour) in enumerate(zip(values, (MUTED, BLUE, "white"), strict=True)):
                if i == 0:  # a tall tick, so it stays visible where the next dot covers it
                    ax.plot(value, y, "|", color=colour, ms=20, mew=2.5, zorder=3)
                    continue
                ax.plot(value, y, "o", color=colour, ms=8, mec=INK if i == 2 else "white",
                        mew=1.2, zorder=4)
            ax.annotate(f"+{values[1] - values[0]:.3f}", ((values[0] + values[1]) / 2, y),
                        (0, 13), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_yticks([0, 1], ["Essential\nscreen", "Genome-wide\nscreen"], color=INK)
        ax.set_ylim(1.6, -0.6)
        ax.set_xlim(0, 0.56)
        ax.grid(False, axis="y")
        ax.set_title("Score on 240 held-out genes (delta Pearson)")
        ax.legend([Line2D([], [], marker="|", ls="", color=MUTED, ms=10, mew=2.5),
                   Line2D([], [], marker="o", ls="", color=BLUE, ms=7),
                   Line2D([], [], marker="o", ls="", color="white", mec=INK, ms=7)], names,
                  loc="lower right", fontsize=8, handletextpad=0.2)
    save(fig, out, "screen_design", "Same cell line, two screens: the genes perturbed decide "
         "what can be measured",
         "K562 essential against K562 genome-wide (Replogle 2022), both on the same 2,295 readout "
         "genes. Dot: median perturbation. Thick bar: middle half.\nThin line: 5th to 95th "
         "percentile. Limit of the data: split-half agreement corrected to full depth.")


def drivers(data: Path, out: Path) -> None:
    columns = [("share_umi", "Counts\nper cell"), ("share_cycle", "Cell\ncycle"),
               ("share_batch", "Batch"), ("share_perturbed", "Perturbed\nor control")]
    keys = available(data, "umap")
    files = {k: np.load(data / f"{k}_umap.npz") for k in keys}
    share = np.array([[float(files[k][c]) for c, _ in columns] for k in keys])
    fig, axes = layout(9.6, 4.6, 2, 1, 2, gridspec_kw={"width_ratios": [1.1, 1]}, sharey=True)
    axes[0].imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=max(0.3, share.max()), aspect="auto")
    for (i, j), v in np.ndenumerate(share):
        axes[0].text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8.5,
                     color="white" if v > 0.5 * max(0.3, share.max()) else INK)
    axes[0].set_xticks(range(len(columns)), [c for _, c in columns], color=INK)
    axes[0].spines[:].set_visible(False)
    axes[0].set_title("Share of variation explained")
    summary = load_summaries(data)
    for y, k in enumerate(keys):
        values = files[k]["mixing_batch"]
        groups = int(summary[k]["n_batches_total"])
        axes[1].plot(np.nanmean(values), y, "o", color=BLUE, ms=9, mec="white", mew=1.5)
        axes[1].annotate(f"{np.nanmean(values):.1f} ({groups} batches)",
                         (np.nanmean(values), y), (8, 0),
                         textcoords="offset points", va="center", fontsize=8.5)
        if "mixing_channel" in files[k]:
            m = np.nanmean(files[k]["mixing_channel"])
            axes[1].plot(m, y + 0.28, "o", color="white", mec=BLUE, ms=7)
            axes[1].annotate(f"{m:.1f} (channel)", (m, y + 0.28), (8, 0),
                             textcoords="offset points", va="center", fontsize=8.5, color=MUTED)
    axes[1].axvline(1, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    axes[1].set_xlim(left=0)
    axes[1].set_title("Neighbours from own batch, x chance")
    row_labels(axes[0], keys)
    axes[0].grid(False)
    save(fig, out, "variation_drivers", "What separates cells within a line",
         "Every cell of every line. Left: share of variance across the first 50 principal "
         "components; the columns overlap, so they do not add up, and they are comparable between "
         "lines. Right: how often a cell's 15 nearest neighbours come from its own batch, against "
         "random mixing (dashed line, 1). That ratio is NOT comparable between lines: a line split "
         "into 223 batches has a far smaller share to beat than one split into 3, and a line with "
         "more cells has its own batch packed more densely around each cell. Read it within a "
         "line, and against the batch column on the left, which is comparable.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="figure names, default all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def wanted(name):
        return not args.only or name in args.only

    for key in KEYS:
        if wanted(f"umap_{key}") and (args.data / f"{key}_umap.npz").exists():
            umap_figure(key, args.data, args.out)
    if args.only and not any(not o.startswith("umap") for o in args.only):
        return 0
    if any(map(wanted, ("screen_size", "depth_per_cell", "gene_overlap"))):
        summary = load_summaries(args.data)
        for name, draw in (("screen_size", screen_size), ("depth_per_cell", depth),
                           ("gene_overlap", gene_overlap)):
            if wanted(name):
                draw(summary, args.out)
    if wanted("effect_sizes"):
        effect_sizes(args.data, args.out)
    if wanted("screen_design"):
        screen_design(args.data, args.runs, args.out)
    if wanted("variation_drivers"):
        drivers(args.data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
