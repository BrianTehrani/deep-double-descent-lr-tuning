"""Follow-up analysis (added after the 5-seed results; not part of the pre-registered test).

Merges the main grid with the width 3, 5, 7 runs for lr 1e-4 and 1e-3 and asks:
  1. Does 1e-3 (the rate validation picks) have its own bump near its 10% train-error threshold,
     which the coarse grid (widths 2, 4, 6) could have missed?
  2. On the denser grid, how large and how stable is the fixed rate's bump?
  3. Do laptop runs match the A100 runs (hardware check at widths 4 and 6, seed 0)?
Writes results/cifar10_resnet18_fill/summary.json and report/final/figures/cifar_fill.{pdf,png}.

Usage: python scripts/analyze_fill.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from ddtest import analyze, figures  # noqa: E402

MAIN = "results/cifar10_resnet18/runs.jsonl"
FILL = "results/cifar10_resnet18_fill/runs.jsonl"
HW = "results/cifar10_resnet18_fill/hwcheck.jsonl"
OUT = Path("results/cifar10_resnet18_fill")
LRS = (1e-4, 1e-3)
N_BOOT = 2000


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def table(runs, lr):
    """{width: {seed: final}} for one learning rate."""
    t = {}
    for r in runs:
        c = r["config"]
        if np.isclose(c["lr"], lr) and not r.get("diverged"):
            t.setdefault(c["width"], {})[c["seed"]] = r["final"]
    return t


def curves(t, seeds, key):
    widths = sorted(w for w in t if all(s in t[w] for s in seeds))
    return np.array(widths), np.array([[t[w][s][key] for s in seeds] for w in widths])


def bump_stats(widths, te, rng):
    m = te.mean(1)
    b = analyze.bump(m)
    bw = analyze.bump_width(widths, m)
    boots = [analyze.bump(te[:, rng.integers(0, te.shape[1], te.shape[1])].mean(1)) for _ in range(N_BOOT)]
    return b, bw, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main():
    main_runs, fill_runs, hw_runs = load(MAIN), load(FILL), load(HW)
    rng = np.random.default_rng(7)
    seeds = sorted({r["config"]["seed"] for r in fill_runs}) or [0]
    out = {"n_fill_runs": len(fill_runs), "n_hw_runs": len(hw_runs), "seeds": seeds, "per_lr": {}}
    dense = {}
    for lr in LRS:
        t = table(main_runs + fill_runs, lr)
        widths, te = curves(t, seeds, "test_err")
        _, tr = curves(t, seeds, "train_err")
        _, mem = curves(t, seeds, "train_noisy_memorized")
        b, bw, bci = bump_stats(widths, te, rng)
        tm, trm = te.mean(1), tr.mean(1)
        w10 = analyze.interp_width(widths, trm, thr=0.10)
        w1 = analyze.interp_width(widths, trm)
        H = analyze.peak_height(tm, analyze.critical_mask(widths, w1, tm)) if w1 else float("nan")
        Hb = []
        for _ in range(N_BOOT):
            ix = rng.integers(0, te.shape[1], te.shape[1])
            tmb, trb = te[:, ix].mean(1), tr[:, ix].mean(1)
            w1b = analyze.interp_width(widths, trb)
            Hb.append(analyze.peak_height(tmb, analyze.critical_mask(widths, w1b, tmb)) if w1b else np.nan)
        Hb = np.array(Hb)[np.isfinite(Hb)]
        out["per_lr"][f"{lr:g}"] = {
            "widths": widths.tolist(), "test_mean": tm.tolist(), "test_std": te.std(1).tolist(),
            "train_mean": trm.tolist(), "memorized_mean": mem.mean(1).tolist(),
            "bump": b, "bump_width": bw, "bump_ci": bci, "w_star": w1, "w_star_10": w10,
            "H_dense": H, "H_dense_ci": [float(np.percentile(Hb, 2.5)), float(np.percentile(Hb, 97.5))] if len(Hb) else None,
            "valley_per_seed": [int(widths[np.argmin(np.where(widths < (w1 or 1e9), te[:, k], np.inf))]) for k in range(te.shape[1])],
        }
        dense[lr] = (widths, te, tr)
    # paired gap fixed minus fast at every width (same seeds)
    wa, tea, _ = dense[LRS[0]]
    wb, teb, _ = dense[LRS[1]]
    common = [w for w in wa if w in set(wb)]
    gap = np.array([tea[list(wa).index(w)] - teb[list(wb).index(w)] for w in common])
    out["gap_fixed_minus_fast"] = {"widths": [int(w) for w in common], "mean": gap.mean(1).tolist(),
                                   "min_seed": gap.min(1).tolist()}
    # paired bootstrap (same seeds for both rates) of how much the fast rate shrinks the bump
    ba, bb = analyze.bump(tea.mean(1)), analyze.bump(teb.mean(1))
    red = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, tea.shape[1], tea.shape[1])
        x, y = analyze.bump(tea[:, ix].mean(1)), analyze.bump(teb[:, ix].mean(1))
        red.append((x - y, 1 - y / x if x > 0 else np.nan))
    red = np.array(red)
    out["bump_reduction"] = {"diff": ba - bb, "diff_ci": np.percentile(red[:, 0], [2.5, 97.5]).tolist(),
                             "frac": 1 - bb / ba, "frac_ci": np.nanpercentile(red[:, 1], [2.5, 97.5]).tolist()}
    # which of the two rates validation picks at each width (seed-mean validation error)
    ta, tb = table(main_runs + fill_runs, LRS[0]), table(main_runs + fill_runs, LRS[1])
    out["val_pick_2rates"] = {int(w): (f"{LRS[0]:g}" if np.mean([ta[w][s]["val_err"] for s in seeds])
                                      < np.mean([tb[w][s]["val_err"] for s in seeds]) else f"{LRS[1]:g}")
                              for w in common}
    # hardware check: laptop vs A100, same seed and settings
    hw = []
    a100 = {(r["config"]["width"], r["config"]["lr"], r["config"]["seed"]): r["final"] for r in main_runs}
    for r in hw_runs:
        c = r["config"]; k = (c["width"], c["lr"], c["seed"])
        if k in a100:
            hw.append({"width": c["width"], "lr": c["lr"], "seed": c["seed"],
                       "laptop_test": r["final"]["test_err"], "a100_test": a100[k]["test_err"],
                       "laptop_train": r["final"]["train_err"], "a100_train": a100[k]["train_err"]})
    out["hardware_check"] = hw
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))

    for lr, d in out["per_lr"].items():
        print(f"lr {lr}: widths {d['widths']}")
        print("   test ", np.round(d["test_mean"], 3).tolist())
        print("   train", np.round(d["train_mean"], 3).tolist())
        print(f"   bump {d['bump']:.4f} at k={d['bump_width']} CI {np.round(d['bump_ci'], 3).tolist()}; "
              f"w*={d['w_star']} w10={d['w_star_10']}; H(dense) {d['H_dense']:.4f} CI {d['H_dense_ci'] and np.round(d['H_dense_ci'], 3).tolist()}; "
              f"valley per seed {d['valley_per_seed']}")
    g = out["gap_fixed_minus_fast"]
    print("gap fixed-fast", dict(zip(g["widths"], np.round(g["mean"], 3).tolist())))
    print("gap min seed  ", dict(zip(g["widths"], np.round(g["min_seed"], 3).tolist())))
    print("bump reduction", {k: np.round(v, 3).tolist() for k, v in out["bump_reduction"].items()})
    print("val pick (2 rates)", out["val_pick_2rates"])
    for h in hw:
        print("hw", h)
    if fill_runs:
        plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures._style(plt)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.5, 3.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    styles = {"0.0001": (figures.BLUE, "o", "-", "lr 1e-4 (paper)"), "0.001": (figures.ORANGE, "s", "--", "lr 1e-3 (validation pick)")}
    fill_w = {3, 5, 7}
    for lr, d in out["per_lr"].items():
        c, m, ls, label = styles[lr]
        w, mu, sd = np.array(d["widths"]), np.array(d["test_mean"]), np.array(d["test_std"])
        a1.fill_between(w, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        a1.plot(w, mu, ls=ls, marker=m, ms=4, lw=1.5, color=c, label=label)
        new = np.isin(w, list(fill_w))
        a1.plot(w[new], mu[new], m, ms=7, mfc="none", mec=figures.INK, mew=0.8)
        a2.plot(w, d["train_mean"], ls=ls, marker=m, ms=3, lw=1.2, color=c)
        if d["w_star_10"]:
            a2.axvline(d["w_star_10"], color=c, lw=0.8, ls=":")
    a1.plot([], [], "o", ms=7, mfc="none", mec=figures.INK, mew=0.8, label="new widths 3, 5, 7")
    a1.set_ylabel("test error")
    a1.legend(loc="upper right")
    a2.axhline(0.10, color=figures.INK2, lw=0.6, ls="-.")
    a2.text(64, 0.10, "10%", va="bottom", ha="right", fontsize=6.5, color=figures.INK2)
    a2.set_ylabel("train error")
    ws = out["per_lr"]["0.0001"]["widths"]
    figures._width_axis(a2, np.array(ws))
    fig.align_ylabels((a1, a2))
    figures._save(fig, Path("report/final/figures"), "cifar_fill")
    plt.close(fig)


if __name__ == "__main__":
    main()
