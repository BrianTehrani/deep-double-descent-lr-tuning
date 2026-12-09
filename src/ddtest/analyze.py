"""Analyze a sweep: fixed learning rate (protocol a) vs. per-width tuned learning rate (protocol b).

Pre-registered quantities (see PLAN.md). Every quantity is computed separately for each arm, so a
tuned learning rate that only *moves* the peak is not mistaken for one that removes it.
- Interpolation width w*: smallest width whose seed-mean final train error (noisy labels) is <= 1%.
- Critical region: from the valley (the width with the lowest seed-mean test error among widths
  below w*) up to 2 w*. Starting at the valley keeps underfit small widths, whose error is high for
  the classical reason, from being counted as a peak.
- Peak height H = max seed-mean test error over the critical region minus the higher of its two
  shoulders: the valley and the largest width. A curve with no bump gets H <= 0.
- Region-free bump (secondary): max over widths j of E[j] - max(min E left of j, min E right of j).
- Tuned arm: per width, the learning rate with the lowest seed-mean *validation* error (noisy labels).
  Test labels are never used for selection. Diverged runs count as validation error 1.0.
- Shrinkage S = 1 - H_tuned / H_baseline. S < 0.2 supports the paper, S >= 0.5 supports the
  alternative, otherwise inconclusive. The verdict is "firm" only if the 95% CI of S lies inside the
  same band. CI: paired bootstrap over seeds, re-selecting the learning rate in every resample.
- The test cannot discriminate if the baseline never interpolates, shows no peak (H or its CI <= 0),
  or if the tuned arm never interpolates (a smaller peak would then be under-fitting, i.e. early
  stopping in disguise).
- The alternative is only supported if the tuned arm still fits the noisy training labels (train
  error <= 1%) at the baseline's peak width. If tuning lowers the peak by picking a rate that does not
  fit the data there, that is the paper's own mechanism (the threshold moved), not ours.
- Secondary arm, declared on 2026-12-01 before any CIFAR-10 grid data ("tuned among fitting rates"):
  per width, the learning rate with the lowest seed-mean validation error among the rates whose
  seed-mean train error is <= 1% there; widths where no rate fits keep the baseline rate (corrected
  the same day, still before any CIFAR-10 grid data: the first version fell back to the main
  selection, which put a fake step at the threshold on the toy grid).
  This tests the hypothesis exactly as stated (a better rate *at interpolation* shrinks the peak), so a
  fixed epoch budget cannot make validation favor a rate that wins only by not fitting the noise. It
  gets its own H, S, bootstrap CI and decision, and is always reported next to the main arm.

Usage: python -m ddtest.analyze results/toy/runs.jsonl --baseline-lr 1e-3 --out results/toy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ("test_err", "val_err", "train_err", "test_loss", "train_noisy_memorized", "train_clean_err")
GRID_KEYS = ("width", "lr", "seed")
IGNORED_KEYS = ("device",)


def load_runs(paths) -> list[dict]:
    runs = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                runs.append(json.loads(line))
    return runs


def check_runs(runs: list[dict]) -> None:
    """All runs must share one setting (everything but width, lr, seed) and each cell must be unique."""
    fixed = {k for r in runs for k in r["config"]} - set(GRID_KEYS) - set(IGNORED_KEYS)
    for k in sorted(fixed):
        vals = {json.dumps(r["config"].get(k)) for r in runs}
        if len(vals) > 1:
            raise ValueError(f"runs mix different settings for {k!r}: {sorted(vals)}; analyze one setting at a time")
    seen = set()
    for r in runs:
        c = r["config"]
        key = (c["width"], float(c["lr"]), c["seed"])
        if key in seen:
            raise ValueError(f"duplicate run for width={key[0]} lr={key[1]} seed={key[2]}")
        seen.add(key)


def grid(runs: list[dict]):
    """Return widths, lrs, seeds, metric arrays [width, lr, seed], and present/diverged masks.

    Diverged runs keep NaN in every metric (their argmax predictions are meaningless)."""
    widths = sorted({r["config"]["width"] for r in runs})
    lrs = sorted({float(r["config"]["lr"]) for r in runs})
    seeds = sorted({r["config"]["seed"] for r in runs})
    shape = (len(widths), len(lrs), len(seeds))
    arr = {m: np.full(shape, np.nan) for m in METRICS}
    present, diverged = np.zeros(shape, bool), np.zeros(shape, bool)
    for r in runs:
        c = r["config"]
        i, j, k = widths.index(c["width"]), lrs.index(float(c["lr"])), seeds.index(c["seed"])
        present[i, j, k] = True
        bad = bool(r.get("diverged")) or not np.isfinite(r["final"].get("train_loss", 0.0))
        diverged[i, j, k] = bad
        if not bad:
            for m in METRICS:
                v = r["final"].get(m)
                arr[m][i, j, k] = np.nan if v is None else v
    return np.array(widths), np.array(lrs), np.array(seeds), arr, present, diverged


def select_lr(val_err: np.ndarray, diverged: np.ndarray) -> np.ndarray:
    """Best learning rate index per width by seed-mean validation error; diverged runs count as 1.0."""
    v = np.where(diverged, 1.0, val_err)
    with np.errstate(all="ignore"):
        mean = np.nanmean(v, axis=2)
    return np.where(np.isnan(mean), np.inf, mean).argmin(axis=1)


def select_lr_fitting(val_err: np.ndarray, train_err: np.ndarray, diverged: np.ndarray, baseline: int,
                      thr=0.01) -> np.ndarray:
    """Secondary arm: best rate by validation error among rates that fit the noisy labels (seed-mean
    train error <= thr) at that width. Widths where no rate fits keep the baseline rate, so this arm
    differs from the baseline only where a fitting rate exists. (Falling back to the main selection
    instead mixes an early-stopped rate below the threshold with fitting rates above it, which creates
    a step that looks like a peak; found on the toy grid before any CIFAR-10 grid data.)"""
    v = np.where(diverged, 1.0, val_err)
    tr = np.where(diverged, np.inf, train_err)
    with np.errstate(all="ignore"):
        vmean, trmean = np.nanmean(v, axis=2), np.nanmean(tr, axis=2)
    fits = np.nan_to_num(trmean, nan=np.inf) <= thr
    restricted = np.where(fits, np.nan_to_num(vmean, nan=np.inf), np.inf).argmin(axis=1)
    return np.where(fits.any(axis=1), restricted, baseline)


def interp_width(widths, train_err_mean, thr=0.01):
    ok = np.where(train_err_mean <= thr)[0]
    return None if len(ok) == 0 else int(widths[ok[0]])


def critical_mask(widths, w_star, test_mean):
    """Widths from the pre-threshold valley up to 2 w* (all widths from the valley on if w* is None)."""
    below = widths < w_star if w_star is not None else np.ones(len(widths), dtype=bool)
    valley = int(np.nanargmin(np.where(below, test_mean, np.nan))) if below.any() else 0
    upper = (widths <= 2 * w_star) if w_star is not None else np.ones(len(widths), dtype=bool)
    return (np.arange(len(widths)) >= valley) & upper


def peak_height(curve, mask):
    """Height of the bump above the higher shoulder (valley = first critical width, or the largest width)."""
    valley = int(np.argmax(mask))
    return float(np.nanmax(curve[mask]) - max(curve[valley], curve[-1]))


def bump(curve):
    """Region-free bump: largest rise above both the lowest point to its left and to its right."""
    best = -np.inf
    for j in range(1, len(curve) - 1):
        best = max(best, curve[j] - max(np.nanmin(curve[:j]), np.nanmin(curve[j + 1:])))
    return float(best)


def bump_width(widths, curve):
    """Width where the region-free bump is largest."""
    j = max(range(1, len(curve) - 1), key=lambda k: curve[k] - max(np.nanmin(curve[:k]), np.nanmin(curve[k + 1:])))
    return int(widths[j])


def arm_stats(widths, test, train):
    """Per-arm quantities from [W, S] arrays."""
    tm, trm = np.nanmean(test, 1), np.nanmean(train, 1)
    w_star = interp_width(widths, trm)
    mask = critical_mask(widths, w_star, tm)
    return {"w_star": w_star, "mask": mask, "H": peak_height(tm, mask), "bump": bump(tm),
            "peak_width": int(widths[mask][np.nanargmax(tm[mask])])}


def decide(s, s_ci, hb, hb_lo, w_base, w_tuned, tuned_train_at_peak=0.0, peak_width=None):
    if w_base is None:
        return "the baseline never interpolates (train error > 1% at every width): the test cannot discriminate"
    if not np.isfinite(hb) or hb <= 0 or hb_lo <= 0:
        return "no clear peak under the baseline learning rate: the test cannot discriminate"
    if w_tuned is None:
        return ("the tuned arm never interpolates, so a smaller peak would be under-fitting "
                "(early stopping in disguise): the test cannot discriminate")
    if s >= 0.2 and tuned_train_at_peak > 0.01:
        return (f"does not support the alternative: the tuned rate lowers the peak only by not fitting the noisy "
                f"labels at width {peak_width} (train error {tuned_train_at_peak:.3f}), which the paper's account predicts")
    bands = [(-np.inf, 0.2, "supports the paper (peak survives learning-rate tuning)"),
             (0.5, np.inf, "supports the alternative (tuning removes most of the peak)"),
             (0.2, 0.5, "inconclusive (shrinkage between 20% and 50%)")]
    for lo, hi, text in bands:
        if lo <= s < hi:
            firm = np.isfinite(s_ci[0]) and lo <= s_ci[0] and s_ci[1] < hi
            return text + ("; firm (CI inside the band)" if firm else
                           f"; not firm (95% CI {s_ci[0]:.0%} to {s_ci[1]:.0%} crosses a threshold)")
    return "shrinkage undefined"


def summarize(runs, baseline_lr, n_boot=2000, rng_seed=0) -> dict:
    check_runs(runs)
    widths, lrs, seeds, A, present, diverged = grid(runs)
    jb = int(np.argmin(np.abs(lrs - baseline_lr)))
    if not np.isclose(lrs[jb], baseline_lr):
        raise ValueError(f"baseline lr {baseline_lr} not in sweep lrs {lrs.tolist()}")

    # Pairing: keep only seeds that have every (width, lr) cell that was run at all, so both arms average
    # the same seeds. A cell nobody ran (e.g. a follow-up width run at only some rates) stays NaN and is
    # never selected; the baseline rate must be present at every width.
    ran = present.any(axis=2)
    if not ran[:, jb].all():
        raise ValueError(f"baseline lr {baseline_lr} missing at widths {widths[~ran[:, jb]].tolist()}")
    complete = (present | ~ran[:, :, None]).all(axis=(0, 1))
    if not complete.any():
        raise ValueError("no seed has a complete grid")
    dropped = seeds[~complete].tolist()
    seeds = seeds[complete]
    A = {m: a[:, :, complete] for m, a in A.items()}
    diverged = diverged[:, :, complete]
    W = np.arange(len(widths))

    def arms(idx):
        val, tr, dv = A["val_err"][:, :, idx], A["train_err"][:, :, idx], diverged[:, :, idx]
        sel, self_ = select_lr(val, dv), select_lr_fitting(val, tr, dv, jb)
        b = arm_stats(widths, A["test_err"][:, jb][:, idx], A["train_err"][:, jb][:, idx])
        t = arm_stats(widths, A["test_err"][W, sel][:, idx], A["train_err"][W, sel][:, idx])
        f = arm_stats(widths, A["test_err"][W, self_][:, idx], A["train_err"][W, self_][:, idx])
        return sel, self_, b, t, f

    def shrink(hb, ht):
        return 1 - ht / hb if hb > 0 else float("nan")

    sel, self_, b, t, f = arms(np.arange(len(seeds)))
    s, s_f = shrink(b["H"], t["H"]), shrink(b["H"], f["H"])

    rng = np.random.default_rng(rng_seed)
    boots = []
    for _ in range(n_boot):
        _, _, bb, tt, ff = arms(rng.integers(0, len(seeds), len(seeds)))  # paired, re-selecting the lr each time
        boots.append((bb["H"], tt["H"], shrink(bb["H"], tt["H"]), ff["H"], shrink(bb["H"], ff["H"])))
    boots = np.array(boots, dtype=float)

    def ci(col):
        v = boots[:, col][np.isfinite(boots[:, col])]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2

    hb_ci, ht_ci, s_ci, hf_ci, sf_ci = ci(0), ci(1), ci(2), ci(3), ci(4)

    # Descriptive: every learning rate as its own fixed arm. The paper predicts each rate has a peak
    # that follows its own threshold; the alternative predicts some fitting rate with little or no peak.
    # Descriptive extras use their own generator so the pre-registered numbers above and below are unchanged.
    rng2 = np.random.default_rng(rng_seed + 1)

    def bump_ci(test):
        v = [bump(np.nanmean(test[:, rng2.integers(0, test.shape[1], test.shape[1])], 1)) for _ in range(n_boot)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    per_lr = []
    for j, lr in enumerate(lrs):
        ok = ran[:, j]   # this rate's own widths
        wj, te, tr = widths[ok], A["test_err"][ok, j], A["train_err"][ok, j]
        st = arm_stats(wj, te, tr)
        hs = [arm_stats(wj, te[:, ix], tr[:, ix])["H"]
              for ix in (rng.integers(0, len(seeds), len(seeds)) for _ in range(n_boot))]
        hs = np.array(hs)[np.isfinite(hs)]
        per_lr.append({"lr": float(lr), "widths": wj.tolist(), "w_star": st["w_star"], "peak_width": st["peak_width"],
                       "H": st["H"],
                       "H_ci": [float(np.percentile(hs, 2.5)), float(np.percentile(hs, 97.5))] if len(hs) else [float("nan")] * 2,
                       "bump": st["bump"], "bump_ci": bump_ci(te), "bump_width": bump_width(wj, np.nanmean(te, 1)),
                       "w_star_10": interp_width(wj, np.nanmean(tr, 1), thr=0.10), "n_diverged": int(diverged[ok, j].sum()),
                       "test_mean": np.nanmean(te, 1).tolist(), "test_std": np.nanstd(te, 1).tolist(),
                       "train_mean": np.nanmean(tr, 1).tolist(),
                       "memorized_mean": np.nanmean(A["train_noisy_memorized"][ok, j], 1).tolist()})

    # Paired per-seed gaps (fixed minus each tuned arm), with a bootstrap CI of the seed mean.
    def gap_ci(g):
        means = np.array([np.nanmean(g[:, rng.integers(0, g.shape[1], g.shape[1])], 1) for _ in range(n_boot)])
        return np.nanmean(g, 1).tolist(), np.percentile(means, 2.5, 0).tolist(), np.percentile(means, 97.5, 0).tolist()

    # Region-free bump of the tuned arm, re-selecting the rate in each resample (own generator).
    tuned_bumps = []
    for _ in range(n_boot):
        ix = rng2.integers(0, len(seeds), len(seeds))
        sl = select_lr(A["val_err"][:, :, ix], diverged[:, :, ix])
        tuned_bumps.append(bump(np.nanmean(A["test_err"][W, sl][:, ix], 1)))
    gap_t = gap_ci(A["test_err"][:, jb] - A["test_err"][W, sel])
    gap_f = gap_ci(A["test_err"][:, jb] - A["test_err"][W, self_])
    base_test, tuned_test, fit_test = A["test_err"][:, jb], A["test_err"][W, sel], A["test_err"][W, self_]
    tuned_train_mean = np.nanmean(A["train_err"][W, sel], 1)
    fit_train_mean = np.nanmean(A["train_err"][W, self_], 1)
    peak_i = list(widths).index(b["peak_width"])
    tuned_train_at_peak = float(tuned_train_mean[peak_i])
    fit_train_at_peak = float(fit_train_mean[peak_i])
    return {
        "widths": widths.tolist(), "lrs": lrs.tolist(), "seeds": seeds.tolist(), "dropped_seeds": dropped,
        "partial_widths": widths[~ran.all(axis=1)].tolist(),
        "n_runs": len(runs), "n_diverged": int(diverged.sum()),
        "diverged_cells": [[int(widths[i]), float(lrs[j]), int(seeds[k])] for i, j, k in zip(*np.nonzero(diverged))],
        "bootstrap_note": "3 seeds give only 10 distinct resamples; CIs are rough" if len(seeds) <= 3 else "",
        "baseline_lr": float(lrs[jb]), "selected_lr": [float(lrs[i]) for i in sel],
        "interp_width": b["w_star"], "interp_width_tuned": t["w_star"],
        "critical_widths": widths[b["mask"]].tolist(), "critical_widths_tuned": widths[t["mask"]].tolist(),
        "peak_width": b["peak_width"], "peak_width_tuned": t["peak_width"],
        "peak_height_baseline": b["H"], "peak_height_baseline_ci": hb_ci,
        "peak_height_tuned": t["H"], "peak_height_tuned_ci": ht_ci,
        "bump_baseline": b["bump"], "bump_tuned": t["bump"],
        "bump_tuned_ci": [float(np.percentile(tuned_bumps, 2.5)), float(np.percentile(tuned_bumps, 97.5))],
        "shrinkage": s, "shrinkage_ci": s_ci,
        "tuned_train_at_baseline_peak": tuned_train_at_peak,
        "decision": decide(s, s_ci, b["H"], hb_ci[0], b["w_star"], t["w_star"], tuned_train_at_peak, b["peak_width"]),
        "baseline_test_mean": np.nanmean(base_test, 1).tolist(), "baseline_test_std": np.nanstd(base_test, 1).tolist(),
        "tuned_test_mean": np.nanmean(tuned_test, 1).tolist(), "tuned_test_std": np.nanstd(tuned_test, 1).tolist(),
        "baseline_train_mean": np.nanmean(A["train_err"][:, jb], 1).tolist(),
        "tuned_train_mean": tuned_train_mean.tolist(),
        "baseline_memorized_mean": np.nanmean(A["train_noisy_memorized"][:, jb], 1).tolist(),
        "tuned_memorized_mean": np.nanmean(A["train_noisy_memorized"][W, sel], 1).tolist(),
        # Secondary arm: tuned among rates that fit the noisy labels (declared before the CIFAR-10 data).
        "fit_selected_lr": [float(lrs[i]) for i in self_],
        "fit_interp_width": f["w_star"], "fit_critical_widths": widths[f["mask"]].tolist(),
        "fit_peak_width": f["peak_width"], "fit_peak_height": f["H"], "fit_peak_height_ci": hf_ci,
        "fit_bump": f["bump"], "fit_shrinkage": s_f, "fit_shrinkage_ci": sf_ci,
        "fit_train_at_baseline_peak": fit_train_at_peak,
        "fit_decision": decide(s_f, sf_ci, b["H"], hb_ci[0], b["w_star"], f["w_star"], fit_train_at_peak, b["peak_width"]),
        "fit_test_mean": np.nanmean(fit_test, 1).tolist(), "fit_test_std": np.nanstd(fit_test, 1).tolist(),
        "fit_train_mean": fit_train_mean.tolist(),
        "per_lr": per_lr,
        "gap_tuned": {"mean": gap_t[0], "lo": gap_t[1], "hi": gap_t[2]},
        "gap_fit": {"mean": gap_f[0], "lo": gap_f[1], "hi": gap_f[2]},
    }


def plots(runs, summ, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    widths, lrs, seeds, A, _, div = grid(runs)
    keep = np.isin(seeds, summ["seeds"])
    A = {m: a[:, :, keep] for m, a in A.items()}
    jb = lrs.tolist().index(summ["baseline_lr"])
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(lrs)))
    crit = summ["critical_widths"]

    crit_t = summ["critical_widths_tuned"]

    def shade(ax):
        if crit:
            ax.axvspan(min(crit), max(crit), color="tab:orange", alpha=0.12, lw=0, label="critical region (baseline)")
        if crit_t:
            ax.axvspan(min(crit_t), max(crit_t), fill=False, ec="crimson", ls=":", lw=1, label="critical region (tuned)")

    # 1. Test and train error vs width, per learning rate, plus tuned curve.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for j, lr in enumerate(lrs):
        m, sd = np.nanmean(A["test_err"][:, j], 1), np.nanstd(A["test_err"][:, j], 1)
        lab = f"lr={lr:g}" + (" (baseline)" if j == jb else "")
        a1.plot(widths, m, "-o", ms=3, color=colors[j], lw=2.2 if j == jb else 1.2, label=lab)
        a1.fill_between(widths, m - sd, m + sd, color=colors[j], alpha=0.15)
        a2.plot(widths, np.nanmean(A["train_err"][:, j], 1), "--", color=colors[j])
    tm, ts = np.array(summ["tuned_test_mean"]), np.array(summ["tuned_test_std"])
    a1.plot(widths, tm, "-s", ms=4, color="crimson", lw=2, label="tuned per width (val)")
    a1.fill_between(widths, tm - ts, tm + ts, color="crimson", alpha=0.12)
    a2.plot(widths, summ["tuned_train_mean"], "-s", ms=3, color="crimson")
    fm, fs = np.array(summ["fit_test_mean"]), np.array(summ["fit_test_std"])
    a1.plot(widths, fm, "--^", ms=4, color="darkorange", lw=1.6, label="tuned among fitting rates")
    a1.fill_between(widths, fm - fs, fm + fs, color="darkorange", alpha=0.10)
    a2.plot(widths, summ["fit_train_mean"], "--^", ms=3, color="darkorange")
    shade(a1)
    a1.set_ylabel("test error (clean labels)")
    a1.legend(fontsize=8)
    a1.set_title(f"Peak height: baseline {summ['peak_height_baseline']:.3f}, tuned {summ['peak_height_tuned']:.3f}"
                 f"  (shrinkage {summ['shrinkage']:.0%})", fontsize=10)
    a2.set_ylabel("train error (noisy)")
    a2.set_xlabel("width")
    a2.set_xscale("log")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig1_test_vs_width.png", dpi=150)
    plt.close(fig)

    # 2. Paired gap (baseline - tuned) by width.
    W = np.arange(len(widths))
    sel = [lrs.tolist().index(v) for v in summ["selected_lr"]]
    gap = A["test_err"][:, jb, :] - A["test_err"][W, sel, :]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(widths, np.nanmean(gap, 1), yerr=np.nanstd(gap, 1), fmt="-o", ms=3, capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    shade(ax)
    ax.set_xscale("log")
    ax.set_xlabel("width")
    ax.set_ylabel("test error: baseline - tuned")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig2_gap_vs_width.png", dpi=150)
    plt.close(fig)

    # 3. Epoch-wise: test error over width x epoch for the baseline lr (seed mean).
    hist = {}
    for r in runs:
        c = r["config"]
        if np.isclose(float(c["lr"]), summ["baseline_lr"]) and c["seed"] in summ["seeds"] and not r.get("diverged"):
            for h in r["history"]:
                hist.setdefault((c["width"], h["epoch"]), []).append(h["test_err"])
    epochs = sorted({e for (_, e) in hist})
    M = np.array([[np.mean(hist.get((w, e), [np.nan])) for e in epochs] for w in widths])
    fig, ax = plt.subplots(figsize=(7, 4))
    pc = ax.pcolormesh(np.arange(len(widths)), np.arange(len(epochs)), M.T, shading="nearest", cmap="magma")
    ax.set_xticks(np.arange(len(widths)), [str(w) for w in widths], rotation=60, fontsize=7)
    yt = np.linspace(0, len(epochs) - 1, 6).astype(int)
    ax.set_yticks(yt, [str(epochs[i]) for i in yt])
    ax.set_xlabel("width")
    ax.set_ylabel("epoch (log-spaced)")
    fig.colorbar(pc, label="test error")
    ax.set_title(f"Test error over width x epochs (lr={summ['baseline_lr']:g})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig3_epochwise_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Epoch-wise curves for three widths (below, at, above the peak).
    pick = sorted({int(widths[0]), summ["peak_width"], int(widths[-1])})
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for w in pick:
        ax.plot(epochs, [np.mean(hist.get((w, e), [np.nan])) for e in epochs], label=f"width {w}")
    ax.set_xscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig4_epoch_curves.png", dpi=150)
    plt.close(fig)

    # 5. Memorization of noisy labels vs width, per lr.
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for j, lr in enumerate(lrs):
        ax.plot(widths, np.nanmean(A["train_noisy_memorized"][:, j], 1), "-o", ms=3, color=colors[j], label=f"lr={lr:g}")
    shade(ax)
    ax.set_xscale("log")
    ax.set_xlabel("width")
    ax.set_ylabel("share of noisy labels fit")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig5_memorization.png", dpi=150)
    plt.close(fig)


def write_markdown(summ, out: Path):
    lines = ["# Sweep summary", "",
             f"- Runs: {summ['n_runs']}; widths {summ['widths']}; learning rates {summ['lrs']}; seeds {summ['seeds']}",
             f"- Baseline learning rate: {summ['baseline_lr']:g}",
             f"- Seeds used (complete grid): {summ['seeds']}; dropped: {summ['dropped_seeds']}; diverged runs: {summ['n_diverged']} {summ['diverged_cells']}",
             f"- Interpolation width w* (train error <= 1%): baseline {summ['interp_width']}, tuned {summ['interp_width_tuned']}",
             f"- Critical widths: baseline {summ['critical_widths']} (peak at {summ['peak_width']}); tuned {summ['critical_widths_tuned']} (peak at {summ['peak_width_tuned']})",
             f"- Region-free bump: baseline {summ['bump_baseline']:.4f}, tuned {summ['bump_tuned']:.4f}",
             f"- Peak height, baseline: {summ['peak_height_baseline']:.4f} (95% CI {summ['peak_height_baseline_ci'][0]:.4f} to {summ['peak_height_baseline_ci'][1]:.4f})",
             f"- Peak height, tuned: {summ['peak_height_tuned']:.4f} (95% CI {summ['peak_height_tuned_ci'][0]:.4f} to {summ['peak_height_tuned_ci'][1]:.4f})",
             f"- Shrinkage: {summ['shrinkage']:.1%} (95% CI {summ['shrinkage_ci'][0]:.1%} to {summ['shrinkage_ci'][1]:.1%})",
             f"- **Decision: {summ['decision']}**",
             f"- Secondary arm (tuned among rates that fit the noisy labels): w* {summ['fit_interp_width']}, "
             f"peak at {summ['fit_peak_width']}, peak height {summ['fit_peak_height']:.4f} "
             f"(95% CI {summ['fit_peak_height_ci'][0]:.4f} to {summ['fit_peak_height_ci'][1]:.4f}), "
             f"shrinkage {summ['fit_shrinkage']:.1%} (95% CI {summ['fit_shrinkage_ci'][0]:.1%} to {summ['fit_shrinkage_ci'][1]:.1%}), "
             f"selected lr {summ['fit_selected_lr']}",
             f"- **Secondary decision: {summ['fit_decision']}**",
             "", "Each learning rate as its own fixed arm (descriptive):", "",
             "| lr | w* | peak width | peak height H (95% CI) | region-free bump | diverged runs |",
             "|---|---|---|---|---|---|",
             *[f"| {p['lr']:g} | {p['w_star']} | {p['peak_width']} | {p['H']:.4f} ({p['H_ci'][0]:.4f} to {p['H_ci'][1]:.4f}) | "
               f"{p['bump']:.4f} | {p['n_diverged']} |" for p in summ["per_lr"]],
             f"- Note: {summ['bootstrap_note']}" if summ['bootstrap_note'] else "", "",
             "| width | baseline test err | tuned test err | selected lr | baseline train err | tuned train err | tuned noisy labels fit |",
             "|---|---|---|---|---|---|---|"]
    for i, w in enumerate(summ["widths"]):
        lines.append(f"| {w} | {summ['baseline_test_mean'][i]:.3f} ± {summ['baseline_test_std'][i]:.3f} | "
                     f"{summ['tuned_test_mean'][i]:.3f} ± {summ['tuned_test_std'][i]:.3f} | {summ['selected_lr'][i]:g} | "
                     f"{summ['baseline_train_mean'][i]:.3f} | {summ['tuned_train_mean'][i]:.3f} | {summ['tuned_memorized_mean'][i]:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline-lr", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs)
    summ = summarize(runs, a.baseline_lr)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    write_markdown(summ, out)
    plots(runs, summ, out)
    print(json.dumps({k: summ[k] for k in ("interp_width", "interp_width_tuned", "peak_width", "peak_width_tuned",
                                            "peak_height_baseline", "peak_height_tuned", "shrinkage",
                                            "shrinkage_ci", "n_diverged", "decision")}, indent=2))


if __name__ == "__main__":
    main()
