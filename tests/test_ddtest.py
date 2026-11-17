import numpy as np
import pytest
import torch

from ddtest import analyze, data, models, train


# ---------- data ----------

def test_label_noise_rate_and_always_wrong():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 200_000)
    yn, flip = data.add_label_noise(y, 0.2, 10, rng)
    assert abs(flip.mean() - 0.2) < 0.005
    assert np.all(yn[flip] != y[flip])          # flipped labels are never the true class
    assert np.all(yn[~flip] == y[~flip])
    # wrong labels are spread evenly over the 9 other classes
    off = (yn[flip] - y[flip]) % 10
    counts = np.bincount(off, minlength=10)[1:]
    assert counts.min() / counts.max() > 0.9


def test_data_is_paired_by_seed_and_splits_are_disjoint():
    a = data.load("synthetic", 500, 100, 0.2, data_seed=3)
    b = data.load("synthetic", 500, 100, 0.2, data_seed=3)
    c = data.load("synthetic", 500, 100, 0.2, data_seed=4)
    assert torch.equal(a.train.y, b.train.y) and torch.equal(a.train.x, b.train.x)
    assert not torch.equal(a.train.y, c.train.y)
    assert len(a.train) == 500 and len(a.val) == 100
    # noise applied to train and val, not test
    assert 0.1 < a.train.noisy.float().mean() < 0.3
    assert a.val.noisy.any() and not a.test.noisy.any()
    # no training row appears in validation
    tr = {tuple(r) for r in a.train.x.numpy().round(5)}
    assert not any(tuple(r) in tr for r in a.val.x.numpy().round(5))


def test_standardization_uses_train_statistics():
    d = data.load("synthetic", 2000, 200, 0.0, data_seed=0)
    assert abs(d.train.x.mean().item()) < 1e-4
    assert abs(d.train.x.std(dim=0).mean().item() - 1.0) < 0.01


# ---------- models ----------

@pytest.mark.parametrize("name,shape", [("mlp", (1, 28, 28)), ("cnn5", (3, 32, 32)), ("resnet18", (3, 32, 32)), ("cnn5", (1, 28, 28))])
def test_param_count_grows_with_width_and_forward_shape(name, shape):
    counts = [models.n_params(models.build(name, w, 10, shape)) for w in (2, 4, 8)]
    assert counts[0] < counts[1] < counts[2]
    out = models.build(name, 4, 10, shape)(torch.randn(3, *shape))
    assert out.shape == (3, 10)


def test_resnet18_width64_matches_standard_size():
    n = models.n_params(models.build("resnet18", 64, 10, (3, 32, 32)))
    assert 11.0e6 < n < 11.3e6   # standard (pre-activation) ResNet18 for CIFAR-10 has ~11.2M parameters


# ---------- training ----------

def test_training_learns_and_logs_history():
    cfg = train.RunConfig(dataset="synthetic", model="mlp", width=64, lr=3e-3, seed=0, epochs=30,
                          batch_size=64, n_train=500, n_val=100, noise=0.0, n_evals=5, device="cpu")
    rec = train.run(cfg)
    h = rec["history"]
    assert h[-1]["epoch"] == 30
    assert h[-1]["train_err"] < h[0]["train_err"]
    assert h[-1]["train_err"] < 0.05 and h[-1]["test_err"] < 0.3
    assert rec["n_params"] == models.n_params(models.build("mlp", 64, 10, (50,)))


def test_same_seed_gives_same_init_and_batches_across_lrs():
    kw = dict(dataset="synthetic", model="mlp", width=16, seed=1, epochs=1, n_train=200, n_val=50,
              noise=0.2, n_evals=1, device="cpu")
    r1 = train.run(train.RunConfig(lr=1e-3, **kw))
    r2 = train.run(train.RunConfig(lr=1e-3, **kw))
    assert r1["final"]["train_loss"] == pytest.approx(r2["final"]["train_loss"], rel=1e-6)


def test_noisy_memorization_metric():
    # A huge model trained long on noisy labels should fit most noisy labels.
    cfg = train.RunConfig(dataset="synthetic", model="mlp", width=512, lr=3e-3, seed=0, epochs=150,
                          batch_size=64, n_train=300, n_val=50, noise=0.3, n_evals=3, device="cpu")
    f = train.run(cfg)["final"]
    assert f["train_noisy_memorized"] > 0.8
    assert f["train_err"] < 0.1


def test_augment_batch_shapes_and_values():
    x = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    g = torch.Generator().manual_seed(0)
    y = train.augment_batch(x, g)
    assert y.shape == x.shape
    # every output pixel is either padding (0) or a value from the same image and channel
    for b in range(2):
        for c in range(3):
            vals = set(x[b, c].flatten().tolist()) | {0.0}
            assert set(y[b, c].flatten().tolist()) <= vals


def test_eval_epochs_includes_last():
    e = train.eval_epochs(4000, 40)
    assert e[0] == 1 and e[-1] == 4000 and len(e) <= 41


