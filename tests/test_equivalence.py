"""The rewritten NLL layer against the original (pre-Keras-3) implementation.

The original layer cannot be constructed under Keras 3, so its loss methods are
bound to a plain object holding tf.Variables with the same values, and run
eagerly. Losses and gradients (w.r.t. every variance parameter and y_pred) must
agree on random minibatches, including awkward random-effect layouts: clusters
not contiguous, gaps in cluster ids, singleton clusters, one cluster only.
"""
import itertools

import numpy as np
import pytest
import tensorflow as tf
from scipy.spatial.distance import pdist, squareform

from lmmnn.layers import NLL
from tests.reference import original_layers as orig

LAYOUTS = ['sorted', 'unsorted', 'gaps', 'singletons', 'one_cluster']


class _LenVar:
    """tf.Variable that also supports len() (the original code calls len(self.sig2bs))."""

    def __init__(self, var):
        self.var = var

    def __len__(self):
        return int(self.var.shape[0])

    def __getitem__(self, i):
        return self.var[i]


class _Ref:
    """Original NLL methods on a plain object (no Keras Layer machinery)."""
    getZ = orig.NLL.getZ
    getD = orig.NLL.getD
    get_indices = orig.NLL.get_indices
    custom_loss_lm = orig.NLL.custom_loss_lm
    custom_loss_glm = orig.NLL.custom_loss_glm
    custom_loss_survival = orig.NLL.custom_loss_survival

    def __init__(self, mode, sig2e=None, sig2bs=None, rhos=None, est_cors=(), weibull=None,
                 Z_non_linear=False, dist_matrix=None):
        self.mode, self.Z_non_linear, self.est_cors = mode, Z_non_linear, list(est_cors)
        self.sig2bs = _LenVar(tf.Variable(np.asarray(sig2bs, np.float32)))
        self.sig2e = None if sig2e is None else tf.Variable(np.float32(sig2e))
        if rhos is not None:
            self.rhos = tf.Variable(np.asarray(rhos, np.float32))
        if weibull is not None:
            self.weibull_lambda = tf.Variable(np.float32(weibull[0]))
            self.weibull_nu = tf.Variable(np.float32(weibull[1]))
        self.dist_matrix = dist_matrix
        if mode == 'glmm':
            self.nGQ = 5
            self.x_ks, self.w_ks = np.polynomial.hermite.hermgauss(5)

    def variables(self):
        names = ['sig2e', 'sig2bs', 'rhos', 'weibull_lambda', 'weibull_nu']
        out = {k: getattr(self, k) for k in names if getattr(self, k, None) is not None}
        out['sig2bs'] = self.sig2bs.var
        return out


def _new_vars(layer):
    names = ['sig2e', 'sig2bs', 'rhos', 'weibull_lambda', 'weibull_nu']
    return {k: getattr(layer, k) for k in names if hasattr(layer, k)}


def _cluster_ids(rng, n, layout, q=8):
    if layout == 'one_cluster':
        return np.full(n, 5)
    if layout == 'singletons':
        z = np.concatenate([np.arange(10, 10 + n // 2), rng.integers(10, 10 + n // 2, n - n // 2)])
        return np.sort(z)
    if layout == 'gaps':  # ids 3, 7, 20, 21, 40 only: empty clusters inside the range
        return np.sort(rng.choice([3, 7, 20, 21, 40], n))
    z = rng.integers(2, 2 + q, n)
    return np.sort(z) if layout == 'sorted' else z


def _col(a, dtype=tf.float32):
    return tf.constant(np.asarray(a).reshape(-1, 1), dtype=dtype)


def _loss_and_grads(fn, variables, y, f, Zs):
    f = tf.Variable(f)
    with tf.GradientTape() as tape:
        loss = tf.reshape(fn(y, f, Zs), [])
    keys = sorted(variables)
    grads = tape.gradient(loss, [variables[k] for k in keys] + [f])
    return float(loss), {k: g.numpy() for k, g in zip(keys + ['y_pred'], grads)}


def _assert_same(new, ref, rtol, atol=1e-6, grad_rtol=None, grad_atol=None):
    (l_new, g_new), (l_ref, g_ref) = new, ref
    assert np.isfinite(l_ref)
    np.testing.assert_allclose(l_new, l_ref, rtol=rtol, atol=atol)
    assert set(g_new) == set(g_ref)
    for k in g_ref:
        r = (grad_rtol or {}).get(k, rtol)
        a = (grad_atol or {}).get(k, atol)
        np.testing.assert_allclose(g_new[k], g_ref[k], rtol=r, atol=a, err_msg=k)


def _intercept_case(layout, n_factors, seed, n=60):
    rng = np.random.default_rng(seed)
    Zs = [_cluster_ids(rng, n, layout)] + [rng.integers(0, 6, n) for _ in range(n_factors - 1)]
    sig2bs = rng.uniform(0.2, 2.0, n_factors).astype(np.float32)
    return rng, Zs, sig2bs, np.float32(rng.uniform(0.3, 1.5))


@pytest.mark.parametrize('layout, n_factors, seed', itertools.product(LAYOUTS, [1, 2, 3], range(3)))
def test_intercepts(layout, n_factors, seed):
    rng, Zs, sig2bs, sig2e = _intercept_case(layout, n_factors, seed)
    n = len(Zs[0])
    y, f = _col(rng.normal(size=n)), rng.normal(size=(n, 1)).astype(np.float32)
    Zt = [_col(z, tf.int64) for z in Zs]
    new = NLL('intercepts', sig2e, sig2bs)
    ref = _Ref('intercepts', sig2e, sig2bs)
    _assert_same(_loss_and_grads(new.custom_loss_lm, _new_vars(new), y, f, Zt),
                 _loss_and_grads(ref.custom_loss_lm, ref.variables(), y, f, Zt), rtol=1e-5)


@pytest.mark.parametrize('seed', range(3))
def test_intercepts_nonlinear_embedding(seed):
    rng = np.random.default_rng(seed)
    n, l = 50, 4
    gZ = [tf.constant(rng.normal(size=(n, l)), tf.float32)]
    sig2bs, sig2e = np.array([0.8], np.float32), np.float32(0.6)
    y, f = _col(rng.normal(size=n)), rng.normal(size=(n, 1)).astype(np.float32)
    new = NLL('intercepts', sig2e, sig2bs, Z_non_linear=True)
    ref = _Ref('intercepts', sig2e, sig2bs, Z_non_linear=True)
    _assert_same(_loss_and_grads(new.custom_loss_lm, _new_vars(new), y, f, gZ),
                 _loss_and_grads(ref.custom_loss_lm, ref.variables(), y, f, gZ), rtol=1e-4)


@pytest.mark.parametrize('layout, degree, est_cors, seed',
                         [(lay, d, c, s) for lay in LAYOUTS for d, c in [(1, []), (1, ['01']), (2, ['01', '02', '12'])]
                          for s in range(2)])
def test_slopes(layout, degree, est_cors, seed):
    rng = np.random.default_rng(seed)
    n = 60
    z, t = _cluster_ids(rng, n, layout), rng.uniform(0, 1, n)
    sig2bs = rng.uniform(0.3, 1.5, degree + 1).astype(np.float32)
    rhos = rng.uniform(-0.3, 0.3, len(est_cors)).astype(np.float32)
    sig2e = np.float32(0.7)
    y, f = _col(rng.normal(size=n)), rng.normal(size=(n, 1)).astype(np.float32)
    Zt = [_col(z, tf.int64), _col(t)]
    new = NLL('slopes', sig2e, sig2bs, rhos=rhos, est_cors=est_cors)
    ref = _Ref('slopes', sig2e, sig2bs, rhos=rhos if est_cors else None, est_cors=est_cors)
    _assert_same(_loss_and_grads(new.custom_loss_lm, _new_vars(new), y, f, Zt),
                 _loss_and_grads(ref.custom_loss_lm, ref.variables(), y, f, Zt), rtol=1e-4)


@pytest.mark.parametrize('layout, seed', itertools.product(LAYOUTS, range(3)))
def test_spatial(layout, seed):
    rng = np.random.default_rng(seed)
    n, q = 60, 45
    coords = rng.uniform(-3, 3, (q, 2))
    dist = squareform(pdist(coords)) ** 2
    z = _cluster_ids(rng, n, layout)
    sig2bs, sig2e = np.array([1.3, 1.7], np.float32), np.float32(0.5)
    y, f = _col(rng.normal(size=n)), rng.normal(size=(n, 1)).astype(np.float32)
    Zt = [_col(z, tf.int64)]
    new = NLL('spatial', sig2e, sig2bs, dist_matrix=dist)
    ref = _Ref('spatial', sig2e, sig2bs, dist_matrix=dist)
    _assert_same(_loss_and_grads(new.custom_loss_lm, _new_vars(new), y, f, Zt),
                 _loss_and_grads(ref.custom_loss_lm, ref.variables(), y, f, Zt), rtol=1e-4)


def _glmm_numpy64(y, f, z, sig2b):
    """Original quadrature loop, in float64 NumPy."""
    x_ks, w_ks = np.polynomial.hermite.hermgauss(5)
    total = 0.0
    for i in np.unique(z):
        y_i, f_i = y[z == i], f[z == i]
        s = np.sqrt(2 * sig2b) * x_ks
        k_sum = sum(np.exp(y_i @ f_i + y_i.sum() * s[k] - np.sum(np.log1p(np.exp(f_i + s[k])))) * w_ks[k] / np.sqrt(np.pi)
                    for k in range(5))
        total -= np.log(k_sum)
    return total


@pytest.mark.parametrize('layout, sig2b, seed', itertools.product(LAYOUTS, [0.1, 1.0, 4.0], range(4)))
def test_glmm(layout, sig2b, seed):
    rng = np.random.default_rng(seed)
    n = 60
    z = _cluster_ids(rng, n, layout)
    f = rng.normal(scale=0.7, size=n).astype(np.float32)
    y = rng.integers(0, 2, n).astype(np.float32)
    Zt = [_col(z, tf.int64)]
    sig2bs = np.array([sig2b], np.float32)
    new = NLL('glmm', None, sig2bs)
    ref = _Ref('glmm', None, sig2bs)
    res_new = _loss_and_grads(new.custom_loss_glm, _new_vars(new), _col(y), f.reshape(-1, 1), Zt)
    res_ref = _loss_and_grads(ref.custom_loss_glm, ref.variables(), _col(y), f.reshape(-1, 1), Zt)
    # Tight tolerances: worst observed float32 discrepancies over these cases were
    # loss 1.8e-7, d/dy_pred 3.9e-7, d/dsig2b 8.9e-6 (the sig2b gradient sums
    # cancelling terms, so float32 rounding is amplified there in both versions;
    # each is within 1.2e-5 of a float64 gradient).
    _assert_same(res_new, res_ref, rtol=1e-6, atol=1e-7, grad_rtol={'y_pred': 2e-6, 'sig2bs': 3e-5})
    # and the loss against a float64 evaluation of the original formula
    np.testing.assert_allclose(res_new[0], _glmm_numpy64(y.astype(float), f.astype(float), z, sig2b), rtol=1e-6)


def test_glmm_large_clusters_stay_finite():
    """The original formula exponentiates per-cluster sums and under/overflows for
    big clusters; the log-space rewrite stays finite and matches float64."""
    rng = np.random.default_rng(0)
    n = 600
    z = np.sort(rng.integers(0, 2, n))  # two clusters of ~300
    f = rng.normal(loc=-1.0, scale=0.5, size=n).astype(np.float32)
    y = (rng.uniform(size=n) < 0.8).astype(np.float32)
    sig2bs = np.array([1.0], np.float32)
    ref = _Ref('glmm', None, sig2bs)
    loss_ref = float(tf.reshape(ref.custom_loss_glm(_col(y), tf.constant(f.reshape(-1, 1)), [_col(z, tf.int64)]), []))
    new = NLL('glmm', None, sig2bs)
    loss_new = float(tf.reshape(new.custom_loss_glm(_col(y), f.reshape(-1, 1), [_col(z, tf.int64)]), []))
    assert not np.isfinite(loss_ref)
    assert np.isfinite(loss_new)
    # float64 log-space reference
    x_ks, w_ks = np.polynomial.hermite.hermgauss(5)
    expected = 0.0
    for i in np.unique(z):
        y_i, f_i = y[z == i].astype(float), f[z == i].astype(float)
        s = np.sqrt(2.0) * x_ks
        terms = y_i @ f_i + y_i.sum() * s - np.logaddexp(0, f_i[:, None] + s[None, :]).sum(0) + np.log(w_ks / np.sqrt(np.pi))
        expected -= np.logaddexp.reduce(terms)
    np.testing.assert_allclose(loss_new, expected, rtol=1e-5)


@pytest.mark.parametrize('layout, seed', itertools.product(['sorted', 'gaps', 'singletons', 'one_cluster'], range(3)))
def test_survival(layout, seed):
    # the original uses tf.math.segment_sum, which requires sorted ids, so only sorted layouts
    rng = np.random.default_rng(seed)
    n = 60
    z = _cluster_ids(rng, n, layout)
    y = (rng.exponential(size=n) + 0.05).astype(np.float32)
    f = rng.normal(scale=0.3, size=(n, 1)).astype(np.float32)
    event = rng.integers(0, 2, n)
    sig2bs, weibull = np.array([0.6], np.float32), np.array([1.1, 1.3], np.float32)
    Zt = [_col(z, tf.int64), _col(event)]
    new = NLL('survival', None, sig2bs, weibull_init=weibull)
    ref = _Ref('survival', None, sig2bs, weibull=weibull)
    # d/dsig2b sums cancelling float32 lgamma terms of order 1-10: both versions are
    # up to 2.6e-4 (relative) from a float64 gradient but within 1.4e-5 of each other;
    # when the gradient itself is near 0 the float32 noise is ~1e-6..1e-5 absolute
    # (observed 3.8e-6 on TF 2.22), hence also an absolute tolerance.
    _assert_same(_loss_and_grads(new.custom_loss_survival, _new_vars(new), _col(y), f, Zt),
                 _loss_and_grads(ref.custom_loss_survival, ref.variables(), _col(y), f, Zt), rtol=1e-5,
                 grad_rtol={'sig2bs': 5e-5}, grad_atol={'sig2bs': 2e-5})
