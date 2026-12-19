"""Logistic GLMM with several crossed random intercepts (issue #14).

Reference values come from lme4::glmer(nAGQ = 1) evaluated at fixed variance
components with the network output as an offset; see
tests/reference/glmer_laplace.R (which regenerates glmer_laplace_cases.json).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from lmmnn.calc_b_hat import glmm_conditional_modes, glmm_laplace_nll_full, glmm_refit_variances
from lmmnn.layers import NLL, glmm_laplace_nll
from lmmnn.nn import reg_nn_lmm
from lmmnn.utils import generate_data

HERE = os.path.dirname(__file__)
CASES = json.load(open(os.path.join(HERE, 'reference', 'glmer_laplace_cases.json')))
IDS = [c['id'] for c in CASES]


def _col(a, dtype=tf.float32):
    return tf.constant(np.asarray(a).reshape(-1, 1), dtype=dtype)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_laplace_nll_matches_glmer(case):
    y, f, Zs = np.array(case['y'], float), np.array(case['f'], float), [np.array(z) for z in case['z']]
    nll = glmm_laplace_nll(tf.constant(y), tf.constant(f), [tf.constant(z, tf.int64) for z in Zs],
                           tf.constant(case['sig2bs'], tf.float64))
    # glmer's PIRLS was run to tolPwrss = 1e-13; observed |diff| <= 1.5e-7
    np.testing.assert_allclose(float(nll), case['nll_glmer_laplace'], rtol=1e-7)


@pytest.mark.parametrize('case', [c for c in CASES if len(c['z']) > 1], ids=[c['id'] for c in CASES if len(c['z']) > 1])
def test_layer_uses_laplace_for_crossed_effects(case):
    y, f, Zs = np.array(case['y']), np.array(case['f']), [np.array(z) for z in case['z']]
    layer = NLL('glmm', None, np.array(case['sig2bs'], np.float32))
    loss = layer.custom_loss_glm(_col(y), _col(f), [_col(z, tf.int64) for z in Zs])
    # float32 inputs and variances: relative error ~1e-7
    np.testing.assert_allclose(float(tf.reshape(loss, [])), case['nll_glmer_laplace'], rtol=1e-6)


@pytest.mark.parametrize('case', [CASES[i] for i in (2, 5, 8)], ids=[IDS[i] for i in (2, 5, 8)])
def test_laplace_gradients_match_finite_differences(case):
    y, Zs = tf.constant(case['y'], tf.float64), [tf.constant(z, tf.int64) for z in case['z']]
    s2 = tf.Variable(case['sig2bs'], dtype=tf.float64)
    f = tf.Variable(case['f'], dtype=tf.float64)
    with tf.GradientTape() as tape:
        loss = _laplace64(y, f, Zs, s2)
    g_s2, g_f = tape.gradient(loss, [s2, f])
    h = 1e-6
    for k in range(len(case['sig2bs'])):
        e = np.zeros(len(case['sig2bs'])); e[k] = h
        fd = (float(_laplace64(y, f, Zs, s2 + e)) - float(_laplace64(y, f, Zs, s2 - e))) / (2 * h)
        np.testing.assert_allclose(g_s2.numpy()[k], fd, rtol=1e-5, atol=1e-7)
    for i in [0, 7, len(case['f']) - 1]:
        e = np.zeros(len(case['f'])); e[i] = h
        fd = (float(_laplace64(y, f + e, Zs, s2)) - float(_laplace64(y, f - e, Zs, s2))) / (2 * h)
        np.testing.assert_allclose(g_f.numpy()[i], fd, rtol=1e-5, atol=1e-7)


def _laplace64(y, f, Zs, s2):
    return glmm_laplace_nll(y, f, Zs, s2, out_dtype=tf.float64)


@pytest.mark.parametrize('case', [c for c in CASES if len(c['z']) > 1], ids=[c['id'] for c in CASES if len(c['z']) > 1])
def test_conditional_modes_match_glmer(case):
    y, f, Zs = np.array(case['y'], float), np.array(case['f'], float), [np.array(z) for z in case['z']]
    qs = [z.max() + 1 for z in Zs]
    b = glmm_conditional_modes(Zs, qs, y, f, case['sig2bs'])
    start = 0
    for k, q in enumerate(qs):
        ref = case['b_modes']['g%d' % (k + 1)]
        expected = np.array([ref[str(level)] for level in range(q) if str(level) in ref])
        present = [level for level in range(q) if str(level) in ref]
        np.testing.assert_allclose(b[start:start + q][present], expected, rtol=1e-6, atol=1e-8)
        start += q


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_full_data_laplace_nll_matches_glmer(case):
    Zs = [np.array(z) for z in case['z']]
    nll = glmm_laplace_nll_full(Zs, [z.max() + 1 for z in Zs], case['y'], case['f'], case['sig2bs'])
    np.testing.assert_allclose(nll, case['nll_glmer_laplace'], rtol=1e-7)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_refit_variances_matches_glmer_mle(case):
    """Post-training refit = glmer's ML variance components with f as offset."""
    Zs = [np.array(z) for z in case['z']]
    s2, nll = glmm_refit_variances(Zs, [z.max() + 1 for z in Zs], case['y'], case['f'], np.ones(len(Zs)))
    np.testing.assert_allclose(nll, case['glmer_mle_nll'], rtol=1e-7, atol=1e-5)
    for ours, ref in zip(s2, np.atleast_1d(case['glmer_mle_sig2bs'])):  # R writes length-1 as scalar
        if ref < 1e-4:  # glmer at the boundary (variance 0); we stop at the lower bound
            assert ours < 1e-3
        else:
            np.testing.assert_allclose(ours, ref, rtol=2e-3)


def _params(qs, sig2bs, N=4000):
    return dict(n_fixed_effects=5, fixed_intercept=0, X_non_linear=True, Z_non_linear=False, n_per_cat=10,
                Z_embed_dim_pct=10, test_size=0.2, estimated_cors=[]), qs, sig2bs, N


def test_issue_14_reg_nn_lmm_glmm_two_categoricals():
    """The scenario from issue #14: mode='glmm' with two categorical features used
    to fail with 'dimension mismatch' (b_hat only covered z0)."""
    np.random.seed(0)
    tf.random.set_seed(0)
    params, qs, sig2bs, N = _params([60, 40], [1.0, 2.0])
    X_train, X_test, y_train, y_test, x_cols, _, _ = generate_data(
        'glmm', qs, 1.0, sig2bs, [], None, N, [], None, params)
    y_pred, sigmas, _, _, n_epochs = reg_nn_lmm(
        X_train, X_test, y_train, y_test, qs, None, x_cols, 100, 30, 5, [16, 8], None, 'relu',
        'glmm', len(qs), 0, [], None, None)
    assert y_pred.shape == y_test.shape
    assert np.all((y_pred > 0) & (y_pred < 1))
    assert len(sigmas[1]) == 2
    assert 0.3 < sigmas[1][0] < 3.0 and 0.6 < sigmas[1][1] < 5.0  # true 1.0, 2.0; refit after training
    assert roc_auc_score(y_test, y_pred) > 0.7


def test_estimator_glmm_crossed_recovers_and_helps():
    from lmmnn import LMMNN
    rng = np.random.default_rng(1)
    n, q1, q2 = 6000, 80, 50
    X = rng.uniform(-1, 1, (n, 3))
    g = np.column_stack([rng.integers(0, q1, n), rng.integers(0, q2, n)])
    b1, b2 = rng.normal(0, 1.0, q1), rng.normal(0, np.sqrt(2.0), q2)
    eta = np.cos(2 * X[:, 0]) + X[:, 1] ** 2 - 0.5 + b1[g[:, 0]] + b2[g[:, 1]]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    tr = np.arange(n) < 5000
    kw = dict(hidden_units=(32, 16), epochs=60, patience=10, random_state=1)
    groups = pd.DataFrame({'a': g[:, 0], 'b': g[:, 1]})
    m = LMMNN('glmm', **kw).fit(X[tr], y[tr], groups=groups[tr])
    assert set(m.random_effects_) == {'a', 'b'}
    # sample variances of the true effects: 0.76 and 2.15; glmer with the true f as
    # offset gives 0.83 and 2.09; the minibatch estimates alone are biased low
    assert 0.6 < m.sigma2_b_['a'] < 1.1 and 1.6 < m.sigma2_b_['b'] < 2.7
    assert m.sigma2_b_['a'] > m.sigma2_b_minibatch_['a'] and m.sigma2_b_['b'] > m.sigma2_b_minibatch_['b']
    assert np.corrcoef(m.random_effects_['a'].to_numpy(), b1)[0, 1] > 0.8
    assert np.corrcoef(m.random_effects_['b'].to_numpy(), b2)[0, 1] > 0.8
    auc_both = roc_auc_score(y[~tr], m.predict(X[~tr], groups=groups[~tr]))
    m1 = LMMNN('glmm', **kw).fit(X[tr], y[tr], groups=groups[['a']][tr])
    auc_one = roc_auc_score(y[~tr], m1.predict(X[~tr], groups=groups[['a']][~tr]))
    assert auc_both > auc_one + 0.03
