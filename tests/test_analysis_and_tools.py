import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ddtest import analyze, sweep, train

REPO = Path(__file__).resolve().parents[1]
WIDTHS = (2, 4, 8, 16, 32, 64)
BASE = [0.30, 0.20, 0.35, 0.28, 0.22, 0.20]   # valley at 4, peak at 8 (= w*), height 0.15
FIT_AT_8 = [0.3, 0.3, 0.0, 0.0, 0.0, 0.0]


def fake_runs(base, tuned, base_train=FIT_AT_8, tuned_train=FIT_AT_8, val_prefers_tuned=True,
              seeds=(0, 1, 2), diverge=(), drop=()):
    """lr 1e-3 is the baseline; lr 3e-3 the alternative. diverge/drop: (width, lr, seed) cells."""
    rng = np.random.default_rng(0)
    runs = []
    for s in seeds:
        for i, w in enumerate(WIDTHS):
            for lr, curve, tr in ((1e-3, base, base_train), (3e-3, tuned, tuned_train)):
                if (w, lr, s) in drop:
                    continue
                te = curve[i] + rng.normal(0, 0.002)
                ve = te if val_prefers_tuned else (base[i] if lr == 3e-3 else tuned[i])
                bad = (w, lr, s) in diverge
                runs.append({"config": {"width": w, "lr": lr, "seed": s, "epochs": 10},
                             "final": {"test_err": 0.9 if bad else te, "val_err": 0.9 if bad else ve,
                                       "train_err": tr[i], "train_loss": float("nan") if bad else 0.1,
                                       "test_loss": 1.0, "train_noisy_memorized": 1.0, "train_clean_err": 0.0},
                             "diverged": bad, "history": [{"epoch": 1, "test_err": te}]})
    return runs


def summ(runs):
    return analyze.summarize(runs, baseline_lr=1e-3, n_boot=200)


def test_interp_width_and_peak_height():
    s = summ(fake_runs(BASE, BASE))
    assert s["interp_width"] == 8 and s["peak_width"] == 8
    assert s["peak_height_baseline"] == pytest.approx(0.15, abs=0.01)
    assert 2 not in s["critical_widths"]          # underfit width is not part of the peak


def test_decision_alternative_when_tuning_removes_peak():
    s = summ(fake_runs(BASE, [0.30, 0.20, 0.21, 0.21, 0.20, 0.19]))
    assert s["shrinkage"] > 0.5
    assert s["decision"].startswith("supports the alternative")


def test_decision_paper_when_peak_survives():
    s = summ(fake_runs(BASE, [b + 0.01 for b in BASE]))
    assert s["shrinkage"] < 0.2
    assert s["decision"].startswith("supports the paper")


def test_moved_peak_is_not_counted_as_removed():
    # The other rate fits later (train error 0 only from width 32), so at width 8 it "wins" by not
    # fitting the noisy labels. Per-width selection hides the peak, but that is the paper's mechanism.
    moved = [0.30, 0.20, 0.21, 0.22, 0.36, 0.20]
    s = summ(fake_runs(BASE, moved, tuned_train=[0.3, 0.3, 0.2, 0.1, 0.0, 0.0]))
    assert s["tuned_train_at_baseline_peak"] > 0.01
    assert s["decision"].startswith("does not support the alternative")


def test_moved_peak_without_selection_help_keeps_its_height():
    # Here the other rate is worse everywhere it peaks, so the tuned arm keeps the baseline's peak.
    s = summ(fake_runs(BASE, [b + 0.05 for b in BASE], tuned_train=[0.3, 0.3, 0.2, 0.1, 0.0, 0.0]))
    assert s["shrinkage"] < 0.2


def test_fitting_arm_ignores_rates_that_win_by_not_fitting():
    # Same moved-peak case: the main arm picks the non-fitting rate at width 8. The secondary arm may
    # only pick rates that fit there, so it keeps the baseline's peak and supports the paper.
    moved = [0.30, 0.20, 0.21, 0.22, 0.36, 0.20]
    s = summ(fake_runs(BASE, moved, tuned_train=[0.3, 0.3, 0.2, 0.1, 0.0, 0.0]))
    i8 = s["widths"].index(8)
    assert s["selected_lr"][i8] == 3e-3 and s["fit_selected_lr"][i8] == 1e-3
    assert s["fit_train_at_baseline_peak"] <= 0.01
    assert s["fit_shrinkage"] < 0.2 and s["fit_decision"].startswith("supports the paper")


def test_fitting_arm_supports_alternative_when_a_fitting_rate_removes_peak():
    s = summ(fake_runs(BASE, [0.30, 0.20, 0.21, 0.21, 0.20, 0.19]))   # both rates fit from width 8
    assert s["fit_shrinkage"] > 0.5 and s["fit_decision"].startswith("supports the alternative")


def test_select_lr_fitting_falls_back_and_skips_diverged():
    val = np.array([[[0.5], [0.4]], [[0.3], [0.2]], [[0.3], [0.1]]])      # [width, lr, seed]
    tr = np.array([[[0.5], [0.5]], [[0.0], [0.2]], [[0.0], [0.0]]])
    dv = np.zeros_like(val, bool)
    dv[2, 1, 0] = True                                                     # best-val rate diverged at width 2
    sel = analyze.select_lr_fitting(val, tr, dv, baseline=0)
    assert sel[0] == 0                                      # nothing fits: keep the baseline rate
    assert sel[1] == 0                                      # only rate 0 fits, though rate 1 has lower val
    assert sel[2] == 0                                      # rate 1 diverged, so it cannot be chosen


def test_fitting_arm_has_no_fake_step_when_low_rate_never_fits():
    # A slow rate wins validation everywhere by never fitting (early stopping in disguise). The
    # secondary arm must not mix it in below the threshold: it equals the baseline there.
    slow = [0.15, 0.12, 0.12, 0.12, 0.12, 0.12]
    s = summ(fake_runs(BASE, slow, tuned_train=[0.3] * 6))
    assert s["fit_test_mean"] == pytest.approx(s["baseline_test_mean"])
    assert s["fit_peak_height"] == pytest.approx(s["peak_height_baseline"])


def test_per_lr_stats_and_gaps():
    moved = [0.30, 0.20, 0.21, 0.22, 0.36, 0.20]
    s = summ(fake_runs(BASE, moved, tuned_train=[0.3, 0.3, 0.2, 0.1, 0.0, 0.0]))
    p = {q["lr"]: q for q in s["per_lr"]}
    assert p[1e-3]["w_star"] == 8 and p[1e-3]["H"] == pytest.approx(s["peak_height_baseline"])
    assert p[3e-3]["w_star"] == 32 and p[3e-3]["peak_width"] == 32     # its own peak, at its own threshold
    assert p[1e-3]["H_ci"][0] <= p[1e-3]["H"] <= p[1e-3]["H_ci"][1]
    i8 = s["widths"].index(8)
    assert s["gap_tuned"]["mean"][i8] == pytest.approx(0.35 - 0.21, abs=0.01)
    assert s["gap_fit"]["mean"][i8] == pytest.approx(0.0, abs=1e-9)


def test_report_figures_render(tmp_path):
    from ddtest import figures
    runs = fake_runs(BASE, [0.30, 0.20, 0.21, 0.21, 0.20, 0.19])
    figures.make_all(runs, summ(runs), tmp_path, "t")
    for name in ("main", "heatmap", "per_lr", "gap"):
        assert (tmp_path / f"t_{name}.pdf").stat().st_size > 1000


def test_tuned_arm_that_never_interpolates_cannot_discriminate():
    flat = [0.30, 0.20, 0.21, 0.21, 0.20, 0.19]
    s = summ(fake_runs(BASE, flat, tuned_train=[0.3] * 6))
    assert "tuned arm never interpolates" in s["decision"]


def test_baseline_that_never_interpolates_cannot_discriminate():
    s = summ(fake_runs(BASE, BASE, base_train=[0.3] * 6))
    assert "baseline never interpolates" in s["decision"]


def test_selection_uses_validation_not_test():
    s = summ(fake_runs(BASE, [0.30, 0.20, 0.21, 0.21, 0.20, 0.19], val_prefers_tuned=False))
    assert all(lr == 1e-3 for lr in s["selected_lr"])


def test_no_peak_cannot_discriminate():
    flat = [0.30, 0.25, 0.22, 0.21, 0.20, 0.19]
    assert summ(fake_runs(flat, flat))["decision"].startswith("no clear peak")


def test_diverged_runs_are_excluded_and_never_selected():
    # lr 3e-3 diverges at width 8 for one seed: its 0.9 error must not enter the means or win selection.
    tuned = [0.30, 0.20, 0.21, 0.21, 0.20, 0.19]
    s = summ(fake_runs(BASE, tuned, diverge={(8, 3e-3, 0)}))
    assert s["n_diverged"] == 1
    assert s["selected_lr"][WIDTHS.index(8)] == 1e-3   # diverged seed counts as val error 1.0
    assert max(s["baseline_test_mean"]) < 0.4


def test_incomplete_seed_is_dropped_for_pairing():
    s = summ(fake_runs(BASE, BASE, drop={(16, 3e-3, 2)}))
    assert s["seeds"] == [0, 1] and s["dropped_seeds"] == [2]


def test_cell_never_run_keeps_seeds_and_is_never_selected():
    # A follow-up width run at only some rates: the missing cell is absent for every seed.
    tuned = [0.30, 0.20, 0.21, 0.21, 0.20, 0.19]
    s = summ(fake_runs(BASE, tuned, drop={(8, 3e-3, k) for k in (0, 1, 2)}))
    assert s["seeds"] == [0, 1, 2] and s["dropped_seeds"] == [] and s["partial_widths"] == [8]
    assert s["selected_lr"][WIDTHS.index(8)] == 1e-3
    q = next(p for p in s["per_lr"] if p["lr"] == 3e-3)
    assert 8 not in q["widths"] and len(q["test_mean"]) == len(WIDTHS) - 1
    full = summ(fake_runs(BASE, tuned))
    # (fake_runs draws noise in order, so dropping cells shifts later noise slightly)
    assert full["partial_widths"] == [] and full["peak_height_baseline"] == pytest.approx(s["peak_height_baseline"], abs=0.01)
    with pytest.raises(ValueError, match="baseline lr"):
        summ(fake_runs(BASE, tuned, drop={(8, 1e-3, k) for k in (0, 1, 2)}))


def test_mixed_settings_and_duplicates_are_rejected():
    runs = fake_runs(BASE, BASE)
    runs[0]["config"]["epochs"] = 20
    with pytest.raises(ValueError, match="mix different settings"):
        summ(runs)
    runs = fake_runs(BASE, BASE)
    with pytest.raises(ValueError, match="duplicate"):
        summ(runs + runs[:1])


def test_bump_width_and_per_lr_extras():
    assert analyze.bump_width(np.array([2, 4, 8, 16, 32]), np.array([0.3, 0.2, 0.35, 0.25, 0.2])) == 8
    moved = [0.30, 0.20, 0.21, 0.22, 0.36, 0.20]
    s = summ(fake_runs(BASE, moved, tuned_train=[0.3, 0.3, 0.2, 0.1, 0.0, 0.0]))
    for q in s["per_lr"]:
        assert q["bump_ci"][0] <= q["bump"] + 1e-9 and "bump_width" in q and "w_star_10" in q
    assert s["bump_tuned_ci"][0] <= s["bump_tuned_ci"][1]


def test_bump_is_region_free():
    assert analyze.bump(np.array([0.3, 0.2, 0.35, 0.25, 0.2])) == pytest.approx(0.15)
    assert analyze.bump(np.array([0.3, 0.25, 0.2, 0.15])) <= 0


# ---------- pairing across learning rates ----------

def test_init_and_batch_order_do_not_depend_on_lr():
    # With tiny learning rates the weights barely move, so if init and batch order are shared the
    # two runs end almost identical; if either depended on lr they would differ by far more.
    kw = dict(dataset="synthetic", model="mlp", width=16, seed=1, epochs=2, n_train=200, n_val=50,
              noise=0.2, n_evals=1, device="cpu")
    a = train.run(train.RunConfig(lr=1e-9, **kw))["final"]
    b = train.run(train.RunConfig(lr=2e-9, **kw))["final"]
    assert a["train_loss"] == pytest.approx(b["train_loss"], rel=1e-5)
    c = train.run(train.RunConfig(lr=1e-9, **{**kw, "seed": 2}))["final"]
    assert abs(a["train_loss"] - c["train_loss"]) > 1e-4   # a different seed does change things


# ---------- sweep resume ----------

def test_sweep_resume_skips_done_runs_but_not_changed_settings(tmp_path, capsys):
    out = tmp_path / "runs.jsonl"
    args = ["--dataset", "synthetic", "--model", "mlp", "--widths", "4", "--lrs", "1e-3", "--seeds", "0",
            "--epochs", "2", "--n-train", "100", "--n-val", "20", "--device", "cpu", "--out", str(out)]
    sweep.main(args)
    sweep.main(args)
    assert "1 already done, 0 to run" in capsys.readouterr().out
    sweep.main(args + ["--batch-size", "64"])
    assert "0 already done, 1 to run" in capsys.readouterr().out
    assert len(out.read_text().splitlines()) == 2


# ---------- cloud.py secret scan ----------

def _load_cloud():
    spec = importlib.util.spec_from_file_location("cloud", REPO / "scripts" / "cloud.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_secret_scan_flags_credentials(tmp_path, monkeypatch):
    cloud = _load_cloud()
    monkeypatch.setattr(cloud, "REPO", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("x = 1")
    assert cloud.secret_scan() == []
    (tmp_path / "clouds.yaml").write_text("secret")
    (tmp_path / "id_ed25519").write_text("key")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "clouds.yaml").write_text("ignored, not pushed")
    assert sorted(cloud.secret_scan()) == ["clouds.yaml", "id_ed25519"]


def test_repo_itself_has_no_secrets():
    assert _load_cloud().secret_scan() == []


def test_remote_command_building_runs_in_a_shell():
    import subprocess
    cloud = _load_cloud()
    assert cloud.join_command(["echo a; echo b"]) == "echo a; echo b"
    assert cloud.join_command(["python", "-c", "print(1)"]) == "python -c 'print(1)'"
    # The full line, as the instance would get it, must parse and run in bash (folder made first).
    line = cloud.remote_script("echo ok; echo two").replace(cloud.REMOTE_DIR, "/tmp/ddtest_remote_check")
    out = subprocess.run(["bash", "-lc", line], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.split() == ["ok", "two"]
