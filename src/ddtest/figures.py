"""Report figures (vector PDF + PNG) from runs.jsonl and the summary produced by analyze.summarize.

Usage: python -m ddtest.figures results/cifar10_resnet18/runs.jsonl --baseline-lr 1e-4 --out report/final/figures --prefix cifar

Style: validated categorical palette (blue, orange, aqua; colorblind-separated), every series also has
its own marker and line style plus a legend, recessive grid, one y-axis per panel, single-hue ramp
for the heatmap. Sized for a 5.5 in NeurIPS text width.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import analyze

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ARMS = [  # key prefix in summary, label, color, marker, linestyle
    ("baseline", "fixed rate (paper)", BLUE, "o", "-"),
    ("tuned", "tuned per width (val)", ORANGE, "s", "--"),
    ("fit", "tuned among fitting rates", AQUA, "^", ":"),
]


def _style(plt):
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)


def _lr(lr):
    """Short learning-rate label used in every figure: 1e-4, 3e-5."""
    return f"{lr:.0e}".replace("e-0", "e-")


def _width_labels(widths):
    """Label every width, or only powers of 2 when there are too many to fit."""
    if len(widths) <= 10:
        return [str(w) for w in widths]
    return [str(w) if (int(w) & (int(w) - 1)) == 0 else "" for w in widths]


def _width_axis(ax, widths):
    ax.set_xscale("log")
    ax.set_xticks(widths, _width_labels(widths))
    ax.minorticks_off()
    ax.set_xlabel("width k")


def _arm(summ, key, field):
    names = {"baseline": {"mean": "baseline_test_mean", "std": "baseline_test_std", "train": "baseline_train_mean"},
             "tuned": {"mean": "tuned_test_mean", "std": "tuned_test_std", "train": "tuned_train_mean"},
             "fit": {"mean": "fit_test_mean", "std": "fit_test_std", "train": "fit_train_mean"}}
    return np.array(summ[names[key][field]])


def fig_main(summ, out, prefix, show_fit=False, size=(5.5, 3.4), ticks=None, crit_label="critical region (fixed rate)",
             arm_labels=None):
    """Fixed vs tuned arm. The secondary arm is off by default: where no rate fits it repeats the fixed
    rate and then jumps, which reads as a result; its numbers go in the table instead."""
    import matplotlib.pyplot as plt
    w = np.array(summ["widths"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=size, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    crit = summ["critical_widths"]
    for ax in (a1, a2):
        ax.axvspan(min(crit), max(crit), color="#efefef", lw=0, zorder=0)
    arms = ARMS if show_fit else ARMS[:2]
    for z, (key, label, c, m, ls) in zip((5, 3, 4), arms):   # fixed rate on top where curves coincide
        mu, sd = _arm(summ, key, "mean"), _arm(summ, key, "std")
        if key != "fit":   # the fit arm equals one of the others where it falls back; its band adds clutter
            a1.fill_between(w, mu - sd, mu + sd, color=c, alpha=0.15, lw=0, zorder=1)
        label = (arm_labels or {}).get(key, label)
        a1.plot(w, mu, ls=ls, marker=m, ms=4, lw=1.5, color=c, label=label, zorder=z)
        a2.plot(w, _arm(summ, key, "train"), ls=ls, marker=m, ms=3, lw=1.2, color=c, zorder=z)
    a1.set_ylabel("test error")
    h, l = a1.get_legend_handles_labels()
    a1.legend(h, l, loc="lower left" if size[0] < 4 else "upper right")
    a1.text(min(crit), a1.get_ylim()[1], " " + crit_label, va="top", ha="left", fontsize=6.5, color=INK2)
    a2.axhline(0.01, color=INK2, lw=0.6, ls="-.")
    a2.text(w[-1], 0.01, "1%", va="bottom", ha="right", fontsize=6.5, color=INK2)
    a2.set_ylabel("train error")
    _width_axis(a2, w)
    if ticks is not None:   # long width ranges: label a subset
        a2.set_xticks(ticks, [str(v) for v in ticks])
    elif size[0] < 4:   # narrow: drop the labels that collide (3, 5, 6, 7, 10)
        a2.set_xticks(w, ["" if v in (3, 5, 6, 7, 10) else str(v) for v in w])
    fig.align_ylabels((a1, a2))
    _save(fig, out, f"{prefix}_main")
    plt.close(fig)


def fig_heatmap(runs, summ, out, prefix):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    widths, lrs, seeds, A, _, _ = analyze.grid(runs)
    keep = np.isin(seeds, summ["seeds"])
    te = np.nanmean(A["test_err"][:, :, keep], 2)     # [W, L]
    tr = np.nanmean(A["train_err"][:, :, keep], 2)
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    ax.grid(False)
    im = ax.imshow(te.T, origin="lower", aspect="auto", cmap=cmap)
    vmin, vmax = np.nanmin(te), np.nanmax(te)
    for i in range(len(widths)):
        for j in range(len(lrs)):
            if not np.isfinite(te[i, j]):   # not run (follow-up widths cover only some rates)
                ax.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, fc="#f4f4f4", ec="none", hatch="////",
                                           lw=0))
                continue
            dark = (te[i, j] - vmin) / max(vmax - vmin, 1e-9) > 0.55
            ax.text(i, j, f"{te[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if dark else INK, fontweight="bold" if tr[i, j] <= 0.01 else "normal")
            if tr[i, j] <= 0.01:   # fits the noisy labels: outline the cell
                ax.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, ec=INK, lw=0.8))
    sel = [list(lrs).index(v) for v in summ["selected_lr"]]
    fsel = [list(lrs).index(v) for v in summ["fit_selected_lr"]]
    # selection markers in the top corners of the chosen cell, clear of the number
    ax.plot(np.arange(len(widths)) - 0.34, np.array(sel) + 0.3, "s", ms=3, mfc=ORANGE, mec="white", mew=0.5,
            ls="none", label="tuned (val) choice")
    ax.plot(np.arange(len(widths)) + 0.34, np.array(fsel) + 0.3, "^", ms=3.5, mfc=AQUA, mec="white", mew=0.5,
            ls="none", label="tuned among fitting rates")
    ax.set_xticks(range(len(widths)), [str(w) for w in widths], fontsize=6 if len(widths) > 10 else 7)
    ax.set_yticks(range(len(lrs)), [_lr(lr) for lr in lrs])
    ax.set_xlabel("width k")
    ax.set_ylabel("learning rate")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("test error", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=6.5,
              handles=ax.get_legend_handles_labels()[0] +
              [plt.Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=0.8)],
              labels=ax.get_legend_handles_labels()[1] + ["fits noisy labels (train err $\\leq$ 1%)"])
    _save(fig, out, f"{prefix}_heatmap")
    plt.close(fig)


def fig_per_lr(summ, out, prefix):
    """Each rate used at every width: pre-registered H and the region-free bump (left); where the bump
    sits against the 1% and 10% train-error thresholds (right)."""
    import matplotlib.pyplot as plt
    p = summ["per_lr"]
    x = np.arange(len(p))
    labels = [_lr(q["lr"]) for q in p]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.2))
    for key, ci, label, c, m, dx in (("H", "H_ci", "H (in region)", BLUE, "o", -0.1),
                                     ("bump", "bump_ci", "bump (no region)", ORANGE, "s", 0.1)):
        if not all(ci in q for q in p):
            continue
        v = np.array([q[key] for q in p])
        lo, hi = np.array([q[ci][0] for q in p]), np.array([q[ci][1] for q in p])
        a1.errorbar(x + dx, v, yerr=[v - lo, hi - v], fmt=m, ms=4, color=c, ecolor=c, elinewidth=1, capsize=2,
                    label=label)
    a1.axhline(0, color=AXIS, lw=0.8)
    a1.set_xticks(x, labels)
    a1.set_xlabel("learning rate (fixed at every width)")
    a1.set_ylabel("height (95% CI)")
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, columnspacing=1.0)
    series = [("w_star", "w* (1%)", BLUE, "o", -0.12), ("w_star_10", "10% train err.", AQUA, "^", 0.0),
              ("bump_width", "bump", ORANGE, "s", 0.12)]
    for key, label, c, m, dx in series:
        if all(key in q for q in p):
            a2.plot(x + dx, [np.nan if q[key] is None else q[key] for q in p], m, ms=4, color=c, label=label)
    a2.set_yscale("log")
    yt = [v for v in summ["widths"] if v not in summ.get("partial_widths", [])]   # keep labels readable
    a2.set_yticks(yt, [str(v) for v in yt])
    a2.minorticks_off()
    a2.set_xticks(x, labels)
    a2.set_xlabel("learning rate (fixed at every width)")
    a2.set_ylabel("width k")
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=0.8,
               handletextpad=0.2)
    fig.tight_layout(w_pad=2.5)
    _save(fig, out, f"{prefix}_per_lr")
    plt.close(fig)


def fig_long(long_runs, out, prefix, lrs=(1e-4, 1e-3), size=(5.5, 2.6)):
    """Long-training check: test error (top) and share of noisy labels memorized (bottom) against epoch,
    one column per width, seed mean with a one-standard-deviation band."""
    import matplotlib.pyplot as plt
    widths = sorted({r["config"]["width"] for r in long_runs})
    styles = {lrs[0]: (BLUE, "o", "-"), lrs[1]: (ORANGE, "s", "--")}
    fig, axes = plt.subplots(2, len(widths), figsize=size, sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1.6, 1]})
    for col, w in enumerate(widths):
        for lr in lrs:
            rs = [r for r in long_runs if r["config"]["width"] == w and np.isclose(float(r["config"]["lr"]), lr)]
            if not rs:
                continue
            ep = np.array([h["epoch"] for h in rs[0]["history"]])
            keep = ep >= 10
            c, mk, ls = styles[lr]
            for row, key in ((0, "test_err"), (1, "train_noisy_memorized")):
                v = np.array([[h[key] for h in r["history"]] for r in rs])[:, keep]
                mu, sd = v.mean(0), v.std(0)
                ax = axes[row, col]
                ax.fill_between(ep[keep], mu - sd, mu + sd, color=c, alpha=0.18, lw=0)
                ax.plot(ep[keep], mu, ls=ls, marker=mk, ms=2.5, lw=1.3, color=c, label=f"lr {_lr(lr)}")
        for row in (0, 1):
            axes[row, col].axvline(500, color=INK2, lw=0.8, ls=":")
            axes[row, col].set_xscale("log")
        axes[0, col].set_title(f"width {w}", color=INK2, pad=2)
        axes[1, col].set_xlabel("epoch")
    axes[0, 0].set_ylabel("test error")
    axes[1, 0].set_ylabel("noise memorized")
    axes[1, 0].set_ylim(0, 1.05)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(h_pad=0.4, w_pad=0.8, rect=(0, 0, 1, 0.93))
    _save(fig, out, f"{prefix}_long")
    plt.close(fig)


def fig_gap(summ, out, prefix):
    import matplotlib.pyplot as plt
    w = np.array(summ["widths"])
    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    crit = summ["critical_widths"]
    ax.axvspan(min(crit), max(crit), color="#efefef", lw=0, zorder=0)
    for key, label, c, m, ls in ARMS[1:]:
        g = summ[f"gap_{key}"]
        ax.fill_between(w, g["lo"], g["hi"], color=c, alpha=0.18, lw=0)
        ax.plot(w, g["mean"], ls=ls, marker=m, ms=4, lw=1.5, color=c, label=f"fixed minus {label}")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("test error gap")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    _width_axis(ax, w)
    _save(fig, out, f"{prefix}_gap")
    plt.close(fig)


def fig_mem_path(runs, out, prefix, widths=(8, 10), lrs=(1e-4, 1e-3), size=(5.5, 2.1), vertical=False):
    """Test error against the share of noisy labels memorized, along training (seed mean at each logged
    epoch), one panel per width. Compares rates at the same degree of interpolation."""
    import matplotlib.pyplot as plt
    styles = {lrs[0]: (BLUE, "o", "-"), lrs[1]: (ORANGE, "s", "--")}
    shape = (len(widths), 1) if vertical else (1, len(widths))
    fig, axes = plt.subplots(*shape, figsize=size, sharex=vertical, sharey=not vertical)
    for ax, w in zip(np.atleast_1d(axes), widths):
        for lr in lrs:
            pts = {}
            for r in runs:
                c = r["config"]
                if c["width"] == w and np.isclose(float(c["lr"]), lr) and not r.get("diverged"):
                    for h in r["history"]:
                        if h.get("train_noisy_memorized") is not None:
                            pts.setdefault(h["epoch"], []).append((h["train_noisy_memorized"], h["test_err"]))
            if not pts:
                continue
            eps = [e for e in sorted(pts) if e >= 20] or sorted(pts)   # skip the early, pre-memorization descent
            m = np.array([np.mean(pts[e], 0) for e in eps])
            c, mk, ls = styles[lr]
            ax.plot(m[:, 0], m[:, 1], ls=ls, marker=mk, ms=3, lw=1.3, color=c, label=f"lr {_lr(lr)}")
            for k in ((0, -1) if lr == lrs[0] else (-1,)):   # one start label keeps the corner readable
                ax.annotate(f"ep {eps[k]}", m[k], textcoords="offset points", xytext=(0, 5), ha="center",
                            fontsize=6, color=INK2)
        ax.set_title(f"width {w}", color=INK2, fontsize=7 if vertical else None, pad=2 if vertical else None)
        ax.set_xlim(0, 1.02)
        if vertical:
            ax.set_ylabel("test error")
    axs = np.atleast_1d(axes)
    for ax in (axs[-1:] if vertical else axs):
        ax.set_xlabel("share of noisy labels memorized")
    if not vertical:
        axs[0].set_ylabel("test error")
    if vertical:
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.55, 1.0), handlelength=1.8, columnspacing=1.0)
        fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.94))
    else:
        axs[0].legend(loc="lower right")
        fig.tight_layout(w_pad=1.0)
    _save(fig, out, f"{prefix}_mempath")
    plt.close(fig)


def make_all(runs, summ, out: Path, prefix: str, long_runs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    fig_main(summ, out, prefix, size=(3.3, 2.4))   # sized to sit beside the mempath figure
    fig_heatmap(runs, summ, out, prefix)
    fig_per_lr(summ, out, prefix)
    fig_gap(summ, out, prefix)
    lrs = sorted({float(r["config"]["lr"]) for r in runs})
    base = min(lrs, key=lambda v: abs(v - summ["baseline_lr"]))
    fast = max(lrs)
    if fast != base:   # the fixed rate's peak width and the next width up
        i = summ["widths"].index(summ["peak_width"])
        fig_mem_path(runs, out, prefix, widths=tuple(summ["widths"][i:i + 2]), lrs=(base, fast),
                     size=(2.4, 2.4), vertical=True)
    if long_runs:
        fig_long(long_runs, out, prefix)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline-lr", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--long", help="runs.jsonl of the long-training check (adds the long figure)")
    ap.add_argument("--summary", help="reuse an existing summary.json instead of recomputing")
    a = ap.parse_args(argv)
    runs = analyze.load_runs(a.runs)
    summ = json.loads(Path(a.summary).read_text()) if a.summary else analyze.summarize(runs, a.baseline_lr)
    long_runs = analyze.load_runs([a.long]) if a.long else None
    make_all(runs, summ, Path(a.out), a.prefix, long_runs)


if __name__ == "__main__":
    main()
