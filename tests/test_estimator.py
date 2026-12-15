"""End-to-end fits of the LMMNN estimator on simulated data."""
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

from lmmnn import LMMNN

FAST = dict(hidden_units=(32, 16), epochs=60, patience=10, random_state=1)


def f(X):
    return np.cos(2 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]


@pytest.fixture(scope="module")
def intercepts_fit():
    rng = np.random.default_rng(0)
    n, q = 5000, 100
    X = rng.uniform(-1, 1, (n, 3))
    labels = np.array(["s%03d" % i for i in range(q)])
    g = rng.integers(0, q, n)
    b = rng.normal(0, np.sqrt(2), q)
    y = f(X) + b[g] + rng.normal(0, 1, n)
    tr = np.arange(n) < 4000
    groups = pd.DataFrame({"site": labels[g]})
    m = LMMNN(**FAST).fit(X[tr], y[tr], groups=groups[tr])
    return m, X, y, groups, tr, b, labels


def test_intercepts_recovers_variance_components(intercepts_fit):
    m = intercepts_fit[0]
    vc = m.variance_components_
    assert set(vc) == {"residual", "site"}
    assert vc["residual"] == pytest.approx(1.0, abs=0.3)
    assert 0.8 < vc["site"] < 4.0


def test_intercepts_blup_and_prediction(intercepts_fit):
    m, X, y, groups, tr, b, labels = intercepts_fit
    re = m.random_effects_.reindex(labels).to_numpy()
    assert np.corrcoef(re, b)[0, 1] > 0.95
    pred = m.predict(X[~tr], groups=groups[~tr])
    pred_fixed = m.predict(X[~tr], groups=groups[~tr], include_random_effects=False)
    mse, mse_fixed = np.mean((pred - y[~tr]) ** 2), np.mean((pred_fixed - y[~tr]) ** 2)
    assert mse < 1.3 and mse < 0.6 * mse_fixed


def test_unseen_group_gets_zero_random_effect(intercepts_fit):
    m, X = intercepts_fit[0], intercepts_fit[1]
    new = pd.DataFrame({"site": ["never-seen"] * 5})
    np.testing.assert_allclose(m.predict(X[:5], groups=new),
                               m.predict(X[:5], groups=new, include_random_effects=False))


def test_two_crossed_factors():
    rng = np.random.default_rng(2)
    n = 4000
    X = rng.uniform(-1, 1, (n, 3))
    g = np.column_stack([rng.integers(0, 50, n), rng.integers(0, 30, n)])
    b0, b1 = rng.normal(0, 1, 50), rng.normal(0, np.sqrt(0.5), 30)
    y = f(X) + b0[g[:, 0]] + b1[g[:, 1]] + rng.normal(0, 0.5, n)
    m = LMMNN(**FAST).fit(X, y, groups=g)
    assert set(m.random_effects_) == {"group0", "group1"}
    assert np.corrcoef(m.random_effects_["group0"].to_numpy(), b0)[0, 1] > 0.9
    assert np.corrcoef(m.random_effects_["group1"].to_numpy(), b1)[0, 1] > 0.9
    assert m.variance_components_["residual"] == pytest.approx(0.25, abs=0.1)


def test_slopes():
    rng = np.random.default_rng(3)
    n, q = 4000, 80
    X = rng.uniform(-1, 1, (n, 3))
    g, t = rng.integers(0, q, n), rng.uniform(0, 1, n)
    B = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 0.5]], q)
    y = f(X) + B[g, 0] + B[g, 1] * t + rng.normal(0, 0.5, n)
    m = LMMNN("slopes", estimate_cors=["01"], **FAST).fit(X, y, groups=g, time=t)
    assert list(m.random_effects_.columns) == ["intercept", "time"]
    assert np.corrcoef(m.random_effects_["intercept"], B[:, 0])[0, 1] > 0.95
    assert np.corrcoef(m.random_effects_["time"], B[:, 1])[0, 1] > 0.85
    assert m.variance_components_["residual"] == pytest.approx(0.25, abs=0.1)
    assert -1 <= m.rho_["01"] <= 1
    assert m.predict(X[:10], groups=g[:10], time=t[:10]).shape == (10,)


def test_spatial_kriging_at_new_locations():
    rng = np.random.default_rng(4)
    q = 60
    locs = rng.uniform(-5, 5, (q, 2))
    bs = rng.multivariate_normal(np.zeros(q), 1.5 * np.exp(-cdist(locs, locs, "sqeuclidean") / 4.0))
    n = 4000
    X = rng.uniform(-1, 1, (n, 3))
    li = rng.integers(0, q, n)
    y = f(X) + bs[li] + rng.normal(0, 0.5, n)
    m = LMMNN("spatial", **FAST).fit(X, y, coords=locs[li])
    assert m.variance_components_["residual"] == pytest.approx(0.25, abs=0.1)
    # at training locations kriging equals the stored BLUP
    re = m.random_effects_
    np.testing.assert_allclose(m.predict_random_effects(coords=re[["coord0", "coord1"]].to_numpy()), re["b"], rtol=1e-6, atol=1e-8)
    assert np.corrcoef(m.predict_random_effects(coords=locs), bs)[0, 1] > 0.95
    # a point next to a training location gets nearly its effect
    near = locs[:1] + 1e-3
    assert m.predict_random_effects(coords=near)[0] == pytest.approx(m.predict_random_effects(coords=locs[:1])[0], abs=0.01)


def test_glmm():
    rng = np.random.default_rng(5)
    n, q = 5000, 100
    X = rng.uniform(-1, 1, (n, 3))
    g = rng.integers(0, q, n)
    b = rng.normal(0, 1, q)
    y = rng.binomial(1, 1 / (1 + np.exp(-(f(X) - 1 + b[g]))))
    m = LMMNN("glmm", **FAST).fit(X[:4000], y[:4000], groups=g[:4000])
    assert m.sigma2_e_ is None and 0.3 < m.sigma2_b_["group0"] < 3
    p = m.predict(X[4000:], groups=g[4000:])
    assert np.all((p > 0) & (p < 1))
    p_fixed = m.predict(X[4000:], groups=g[4000:], include_random_effects=False)
    assert roc_auc_score(y[4000:], p) > roc_auc_score(y[4000:], p_fixed) + 0.03


@pytest.mark.parametrize("mode, kwargs, msg", [
    ("intercepts", {}, "requires `groups`"),
    ("slopes", {"groups": np.zeros(10)}, "requires `time`"),
    ("spatial", {}, "requires `coords`"),
    ("glmm", {"groups": np.zeros(10)}, "0/1 response"),
    ("nope", {}, "mode must be one of"),
])
def test_input_validation(mode, kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        LMMNN(mode, epochs=1).fit(np.zeros((10, 2)), np.arange(10.0), **kwargs)


# --- BLUPs against independent dense formulas, in the caller's row order ------

def _onehot(codes, q):
    Z = np.zeros((len(codes), q))
    Z[np.arange(len(codes)), codes] = 1
    return Z


def _shuffled_data(seed, n=600):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 3))
    return rng, X


QUICK = dict(hidden_units=(8,), epochs=3, patience=None, random_state=0)


def test_blup_crossed_intercepts_matches_dense_formula():
    rng, X = _shuffled_data(10)
    n = len(X)
    # string labels in random order, so the internal sorting/encoding is exercised
    g = pd.DataFrame({"a": rng.choice(["k", "b", "x", "m", "c"], n), "b": rng.choice(list("ZYXWVU"), n)})
    y = f(X) + rng.normal(size=n)
    m = LMMNN(**QUICK).fit(X, y, groups=g)
    r = y - m.predict(X, include_random_effects=False)
    cats = [np.sort(g[c].unique()) for c in g]
    Zs = [_onehot(pd.Index(c).get_indexer(g[name]), len(c)) for c, name in zip(cats, g)]
    Z = np.hstack(Zs)
    d = np.concatenate([np.full(len(c), m.sigma2_b_[name]) for c, name in zip(cats, g)])
    V = (Z * d) @ Z.T + m.sigma2_e_ * np.eye(n)
    b = d * (Z.T @ np.linalg.solve(V, r))
    got = np.concatenate([m.random_effects_[name].reindex(c).to_numpy() for c, name in zip(cats, g)])
    np.testing.assert_allclose(got, b, rtol=1e-3, atol=1e-4)  # library solves with conjugate gradients


def test_blup_single_intercept_matches_dense_formula():
    rng, X = _shuffled_data(11)
    n = len(X)
    g = rng.choice(["u", "a", "q", "e"], n)
    y = f(X) + rng.normal(size=n)
    m = LMMNN(**QUICK).fit(X, y, groups=g)
    r = y - m.predict(X, include_random_effects=False)
    cats = np.sort(np.unique(g))
    Z = _onehot(pd.Index(cats).get_indexer(g), len(cats))
    s2b = m.sigma2_b_["group0"]
    b = s2b * Z.T @ np.linalg.solve(s2b * Z @ Z.T + m.sigma2_e_ * np.eye(n), r)
    np.testing.assert_allclose(m.random_effects_.reindex(cats).to_numpy(), b, rtol=1e-6, atol=1e-8)
    # and predict() adds exactly Z b
    np.testing.assert_allclose(m.predict(X, groups=g) - m.predict(X, groups=g, include_random_effects=False), Z @ b,
                               rtol=1e-6, atol=1e-6)


def test_blup_slopes_matches_dense_formula():
    rng, X = _shuffled_data(12)
    n = len(X)
    g, t = rng.integers(0, 7, n) * 3 + 100, rng.uniform(0, 1, n)  # non-contiguous integer labels
    y = f(X) + rng.normal(size=n)
    m = LMMNN("slopes", slope_degree=2, estimate_cors=["01"], **QUICK).fit(X, y, groups=g, time=t)
    r = y - m.predict(X, include_random_effects=False)
    cats = np.sort(np.unique(g))
    Z0 = _onehot(pd.Index(cats).get_indexer(g), len(cats))
    Z = np.hstack([Z0, t[:, None] * Z0, t[:, None] ** 2 * Z0])
    s = list(m.sigma2_b_.values())
    rho = m.rho_["01"]
    C = np.diag(s)
    C[0, 1] = C[1, 0] = rho * np.sqrt(s[0] * s[1])
    D = np.kron(C, np.eye(len(cats)))
    b = D @ Z.T @ np.linalg.solve(Z @ D @ Z.T + m.sigma2_e_ * np.eye(n), r)
    got = m.random_effects_.reindex(cats)[["intercept", "time", "time^2"]].to_numpy().T.ravel()
    np.testing.assert_allclose(got, b, rtol=1e-3, atol=1e-4)


def test_blup_spatial_matches_dense_formula():
    rng, X = _shuffled_data(13)
    n = len(X)
    locs = rng.uniform(-2, 2, (15, 2))
    coords = locs[rng.integers(0, 15, n)]
    y = f(X) + rng.normal(size=n)
    m = LMMNN("spatial", **QUICK).fit(X, y, coords=coords)
    r = y - m.predict(X, include_random_effects=False)
    p = m.spatial_params_
    K = p["sigma2"] * np.exp(-cdist(coords, locs, "sqeuclidean") / (2 * p["lengthscale2"]))
    Kcc = p["sigma2"] * np.exp(-cdist(coords, coords, "sqeuclidean") / (2 * p["lengthscale2"]))
    b = K.T @ np.linalg.solve(Kcc + m.sigma2_e_ * np.eye(n), r)
    np.testing.assert_allclose(m.predict_random_effects(coords=locs), b, rtol=1e-5, atol=1e-7)


def test_blup_glmm_matches_quadrature_posterior_mean():
    rng, X = _shuffled_data(14)
    n = len(X)
    g = rng.choice(["p", "d", "z", "a", "h", "k"], n)
    y = rng.integers(0, 2, n)
    m = LMMNN("glmm", **QUICK).fit(X, y, groups=g)
    eta = np.log(1 / (1 / m.predict(X, groups=g, include_random_effects=False) - 1))  # f(X)
    s2b = m.sigma2_b_["group0"]
    x_ks, w_ks = np.polynomial.hermite.hermgauss(5)
    cats = np.sort(np.unique(g))
    expected = []
    for c in cats:  # E[b | y_i] with the same 5-point Gauss-Hermite rule, in log space
        y_i, f_i = y[g == c], eta[g == c]
        bs = np.sqrt(2 * s2b) * x_ks
        logw = y_i @ f_i + y_i.sum() * bs - np.logaddexp(0, f_i[:, None] + bs[None, :]).sum(0) + np.log(w_ks)
        w = np.exp(logw - logw.max())
        expected.append(np.sum(w * bs) / np.sum(w))
    np.testing.assert_allclose(m.random_effects_.reindex(cats).to_numpy(), expected, rtol=1e-5, atol=1e-6)
