"""Scikit-learn style interface to LMMNN (Simchoni & Rosset, JMLR 2023)."""
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.base import BaseEstimator
from tensorflow import keras
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input

from lmmnn.calc_b_hat import calc_b_hat, glmm_refit_variances
from lmmnn.layers import NLL
from lmmnn.nn import _as_input, add_layers_functional
from lmmnn.utils import get_dummies

MODES = ('intercepts', 'slopes', 'spatial', 'glmm')


def _as_2d_frame(a, prefix):
    if isinstance(a, pd.Series):
        return a.to_frame(name=a.name if a.name is not None else prefix + '0')
    if isinstance(a, pd.DataFrame):
        return a
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return pd.DataFrame(a, columns=[prefix + str(k) for k in range(a.shape[1])])


class LMMNN(BaseEstimator):
    """Deep neural network with random effects, trained by minimising the
    mixed-model negative log-likelihood (LMMNN).

    The response is modelled as ``y = f(X) + Z b + e`` where ``f`` is a dense
    network, ``b ~ N(0, D)`` are random effects and ``e ~ N(0, sigma2_e I)``.
    ``f``'s weights and the variance components are fit jointly with SGD on the
    minibatch NLL; after training the random effects are predicted by their
    BLUP, ``b_hat = D Z' V^-1 (y - f(X))``.

    Parameters
    ----------
    mode : {'intercepts', 'slopes', 'spatial', 'glmm'}
        * ``'intercepts'``: one or more crossed random intercepts (``groups``).
        * ``'slopes'``: longitudinal data; a random intercept per group plus random
          coefficients on ``time, time**2, ..., time**slope_degree``.
        * ``'spatial'``: Gaussian-process random effect over 2-D ``coords`` with
          kernel ``sigma2_b0 * exp(-d**2 / (2 * sigma2_b1))``.
        * ``'glmm'``: binary response, logistic link, one or more (crossed) random
          intercepts. With one, the loss uses Gauss-Hermite quadrature and the
          random effects are posterior means; with several, the loss is the
          Laplace approximation (as in ``lme4::glmer``) and the random effects
          are conditional modes.
    hidden_units : sequence of int
        Sizes of the hidden layers of ``f``.
    dropout : float or sequence of float or None
        Dropout after each hidden layer (a float is used for every layer).
    activation : str
    slope_degree : int
        ``'slopes'`` mode only: highest power of time with a random coefficient.
    estimate_cors : sequence of str
        ``'slopes'`` mode only: which correlations between random coefficients to
        estimate, e.g. ``['01']`` for intercept-slope. Others are fixed at 0.
    batch_size, epochs, patience, learning_rate, validation_split
        Training settings. Training data are sorted by group so each minibatch
        holds whole clusters (as in the paper), so the validation split is the
        last groups in that order. ``patience=None`` disables early stopping.
    max_n_blup : int
        In ``'spatial'`` mode, the BLUP uses a random subsample of at most this
        many training rows (it needs a dense n x n solve).
    refit_variances : bool
        ``'glmm'`` mode with several grouping variables only: after training,
        re-estimate the variance components on the full training data with
        ``f(X)`` held fixed, by maximising the Laplace likelihood (as
        ``lme4::glmer`` does with ``f(X)`` as an offset), then predict the random
        effects with them. The minibatch loss alone biases these variances
        downward. The minibatch estimates are kept in ``sigma2_b_minibatch_``.
    random_state : int or None
        Seed for Keras / NumPy / TensorFlow.
    verbose : int
        Passed to Keras ``fit``.

    Attributes
    ----------
    sigma2_e_ : float or None (None for 'glmm')
    sigma2_b_ : dict mapping a random-effect name to its variance
    sigma2_b_minibatch_ : the variances as estimated by the minibatch loss
        (equal to ``sigma2_b_`` unless ``refit_variances`` applied)
    rho_ : dict of estimated correlations ('slopes' mode)
    spatial_params_ : dict with 'sigma2' and 'lengthscale2' ('spatial' mode)
    random_effects_ : predicted random effects (Series / DataFrame per mode)
    model_ : the Keras training model (includes the NLL layer)
    fixed_model_ : the Keras model for ``f(X)`` alone
    history_ : Keras History
    """

    def __init__(self, mode='intercepts', hidden_units=(100, 50, 25, 12), dropout=None,
                 activation='relu', slope_degree=1, estimate_cors=(), batch_size=100,
                 epochs=100, patience=10, learning_rate=0.001, validation_split=0.1,
                 max_n_blup=10000, refit_variances=True, random_state=None, verbose=0):
        self.mode = mode
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.activation = activation
        self.slope_degree = slope_degree
        self.estimate_cors = estimate_cors
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.validation_split = validation_split
        self.max_n_blup = max_n_blup
        self.refit_variances = refit_variances
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ inputs
    def _check_X(self, X):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.to_numpy()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def _encode_groups(self, groups, n, fit):
        if groups is None:
            raise ValueError("mode=%r requires `groups`" % self.mode)
        G = _as_2d_frame(groups, 'group')
        if G.shape[0] != n:
            raise ValueError("`groups` has %d rows, X has %d" % (G.shape[0], n))
        if fit:
            if self.mode == 'slopes' and G.shape[1] != 1:
                raise ValueError("mode=%r supports a single grouping variable" % self.mode)
            self.group_names_ = [str(c) for c in G.columns]
            self.categories_ = [pd.Index(pd.unique(G.iloc[:, k])).sort_values() for k in range(G.shape[1])]
        elif G.shape[1] != len(self.categories_):
            raise ValueError("`groups` must have %d columns" % len(self.categories_))
        # unseen levels -> -1
        return np.column_stack([self.categories_[k].get_indexer(G.iloc[:, k]) for k in range(G.shape[1])])

    def _check_time(self, time, n):
        if time is None:
            raise ValueError("mode='slopes' requires `time`")
        t = np.asarray(time, dtype=np.float64).reshape(-1)
        if t.shape[0] != n:
            raise ValueError("`time` has %d rows, X has %d" % (t.shape[0], n))
        return t

    def _check_coords(self, coords, n):
        if coords is None:
            raise ValueError("mode='spatial' requires `coords`")
        C = np.asarray(coords, dtype=np.float64)
        if C.ndim != 2 or C.shape[0] != n:
            raise ValueError("`coords` must be an (n_samples, n_dims) array")
        return C

    def _dropout_list(self):
        if self.dropout is None:
            return None
        if np.isscalar(self.dropout):
            return [float(self.dropout)] * len(self.hidden_units)
        return list(self.dropout)

    # --------------------------------------------------------------------- fit
    def fit(self, X, y, groups=None, time=None, coords=None):
        """Fit f and the variance components, then predict the random effects.

        X : (n, p) fixed-effect features. y : (n,) response (0/1 for 'glmm').
        groups : (n,) or (n, k) cluster labels ('intercepts', 'slopes', 'glmm').
        time : (n,) measurement times ('slopes'). coords : (n, 2) locations ('spatial').
        """
        if self.mode not in MODES:
            raise ValueError("mode must be one of %s" % (MODES,))
        if self.random_state is not None:
            keras.utils.set_random_seed(self.random_state)
        X = self._check_X(X)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n = X.shape[0]
        if y.shape[0] != n:
            raise ValueError("X and y have different numbers of rows")
        if self.mode == 'glmm' and not np.isin(y, [0, 1]).all():
            raise ValueError("mode='glmm' needs a 0/1 response")
        est_cors = list(self.estimate_cors) if self.mode == 'slopes' else []

        dist_matrix = None
        if self.mode == 'spatial':
            C = self._check_coords(coords, n)
            self.locations_, loc_idx = np.unique(C, axis=0, return_inverse=True)
            codes = loc_idx.reshape(-1, 1)
            dist_matrix = squareform(pdist(self.locations_)) ** 2
            n_sig2bs = 2
        else:
            codes = self._encode_groups(groups, n, fit=True)
            n_sig2bs = self.slope_degree + 1 if self.mode == 'slopes' else codes.shape[1]
        t = self._check_time(time, n) if self.mode == 'slopes' else None
        qs = [len(c) for c in self.categories_] if self.mode != 'spatial' else [len(self.locations_)]

        # sort so that clusters are contiguous within minibatches
        keys = [codes[:, k] for k in range(codes.shape[1])]
        if t is not None:
            keys.append(t)
        order = np.lexsort(keys[::-1])
        X, y, codes = X[order], y[order], codes[order]
        if t is not None:
            t = t[order]

        # network
        p = X.shape[1]
        X_input = Input(shape=(p,), name='X')
        y_input = Input(shape=(1,), name='y')
        Z_inputs = [Input(shape=(1,), dtype='int64', name='z%d' % k) for k in range(codes.shape[1])]
        if t is not None:
            Z_inputs.append(Input(shape=(1,), name='t'))
        hidden = add_layers_functional(X_input, list(self.hidden_units), self._dropout_list(), self.activation, p)
        f_out = Dense(1, name='f')(hidden)
        nll = NLL(self.mode, 1.0, np.ones(n_sig2bs, dtype=np.float32),
                  np.zeros(len(est_cors), dtype=np.float32), [], est_cors, False, dist_matrix,
                  name='nll')(y_input, f_out, Z_inputs)
        model = Model(inputs=[X_input, y_input] + Z_inputs, outputs=nll)
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), jit_compile=False)
        self.fixed_model_ = Model(inputs=X_input, outputs=f_out)

        inputs = [_as_input(X), _as_input(y, np.float32)] + [_as_input(codes[:, k], np.int64) for k in range(codes.shape[1])]
        if t is not None:
            inputs.append(_as_input(t, np.float32))
        callbacks = []
        if self.patience is not None:
            monitor = 'val_loss' if self.validation_split else 'loss'
            callbacks.append(EarlyStopping(monitor=monitor, patience=self.patience))
        self.history_ = model.fit(inputs, None, batch_size=self.batch_size, epochs=self.epochs,
                                  validation_split=self.validation_split, callbacks=callbacks,
                                  shuffle=False, verbose=self.verbose)
        self.model_ = model
        self.n_epochs_ = len(self.history_.history['loss'])

        # variance components
        sig2e, sig2bs, rhos, _ = model.get_layer('nll').get_vars()
        sig2bs = np.asarray(sig2bs, dtype=np.float64)
        self.sigma2_e_ = None if sig2e is None else float(sig2e)
        self.rho_ = {}
        if self.mode == 'spatial':
            self.sigma2_b_ = {}
            self.spatial_params_ = {'sigma2': float(sig2bs[0]), 'lengthscale2': float(sig2bs[1])}
        elif self.mode == 'slopes':
            g = self.group_names_[0]
            names = [g] + ['%s:time%s' % (g, '' if j == 1 else '^%d' % j) for j in range(1, n_sig2bs)]
            self.sigma2_b_ = dict(zip(names, sig2bs.tolist()))
            self.rho_ = {c: float(r) for c, r in zip(est_cors, np.atleast_1d(rhos))}
        else:
            self.sigma2_b_ = dict(zip(self.group_names_, sig2bs.tolist()))

        # BLUP of the random effects
        f_tr = self._f(X)
        self.sigma2_b_minibatch_ = dict(self.sigma2_b_)
        if self.mode == 'glmm' and codes.shape[1] > 1 and self.refit_variances:
            sig2bs, _ = glmm_refit_variances([codes[:, k] for k in range(codes.shape[1])], qs, y, f_tr, sig2bs)
            self.sigma2_b_ = dict(zip(self.group_names_, sig2bs.tolist()))
        if self.mode == 'spatial':
            self._fit_spatial_blup(codes[:, 0], y - f_tr, dist_matrix, sig2bs)
        else:
            X_df = pd.DataFrame({'z%d' % k: codes[:, k] for k in range(codes.shape[1])})
            if t is not None:
                X_df['t'] = t
            b_hat = calc_b_hat(X_df, pd.Series(y), f_tr, qs, None, sig2e, sig2bs, [], False, None,
                               None, self.mode, np.atleast_1d(rhos) if est_cors else [], est_cors, None, [],
                               self.max_n_blup)
            self._set_random_effects(np.asarray(b_hat, dtype=np.float64).reshape(-1), qs)
        return self

    def _fit_spatial_blup(self, loc_idx, resid, dist_matrix, sig2bs):
        n = resid.shape[0]
        rng = np.random.default_rng(self.random_state)
        samp = np.sort(rng.choice(n, self.max_n_blup, replace=False)) if n > self.max_n_blup else np.arange(n)
        q = len(self.locations_)
        Z = get_dummies(loc_idx[samp], q)
        D = sig2bs[0] * np.exp(-dist_matrix / (2 * sig2bs[1]))
        V = (Z @ (Z @ D).T).T + np.eye(len(samp)) * self.sigma2_e_
        # u = Z' V^-1 r; b(s) = k(s, locations) u, which equals D u at the training locations
        self._spatial_u = Z.T @ np.linalg.solve(V, resid[samp])
        self.random_effects_ = pd.DataFrame(self.locations_, columns=['coord%d' % k for k in range(self.locations_.shape[1])])
        self.random_effects_['b'] = D @ self._spatial_u

    def _set_random_effects(self, b_hat, qs):
        if self.mode == 'slopes':
            q = qs[0]
            cols = ['intercept'] + ['time' if j == 1 else 'time^%d' % j for j in range(1, self.slope_degree + 1)]
            self.random_effects_ = pd.DataFrame(b_hat.reshape((len(cols), q)).T, index=self.categories_[0], columns=cols)
        else:
            out, start = {}, 0
            for name, cats, q in zip(self.group_names_, self.categories_, qs):
                out[name] = pd.Series(b_hat[start:start + q], index=cats, name=name)
                start += q
            self.random_effects_ = out[self.group_names_[0]] if len(out) == 1 else out

    # ----------------------------------------------------------------- predict
    def _f(self, X):
        return self.fixed_model_.predict(_as_input(X), batch_size=max(self.batch_size, 1024), verbose=0).reshape(-1)

    def predict_random_effects(self, X=None, groups=None, time=None, coords=None):
        """Z b_hat for new rows (unseen groups get 0)."""
        if X is not None:
            n = self._check_X(X).shape[0]
        elif self.mode == 'spatial':
            n = np.asarray(coords).shape[0]
        else:
            n = _as_2d_frame(groups, 'group').shape[0]
        if self.mode == 'spatial':
            C = self._check_coords(coords, n)
            K = self.spatial_params_['sigma2'] * np.exp(-cdist(C, self.locations_, 'sqeuclidean') / (2 * self.spatial_params_['lengthscale2']))
            return K @ self._spatial_u
        codes = self._encode_groups(groups, n, fit=False)
        if self.mode == 'slopes':
            t = self._check_time(time, n)
            B = self.random_effects_.to_numpy()
            seen = codes[:, 0] >= 0
            out = np.zeros(n)
            powers = np.vstack([t ** j for j in range(B.shape[1])]).T
            out[seen] = np.sum(B[codes[seen, 0]] * powers[seen], axis=1)
            return out
        effects = self.random_effects_ if isinstance(self.random_effects_, dict) else {self.group_names_[0]: self.random_effects_}
        out = np.zeros(n)
        for k, name in enumerate(self.group_names_):
            b = effects[name].to_numpy()
            seen = codes[:, k] >= 0
            out[seen] += b[codes[seen, k]]
        return out

    def predict(self, X, groups=None, time=None, coords=None, include_random_effects=True):
        """Predict f(X) + Z b_hat (for 'glmm': the probability that y = 1)."""
        X = self._check_X(X)
        eta = self._f(X)
        if include_random_effects:
            eta = eta + self.predict_random_effects(X, groups=groups, time=time, coords=coords)
        if self.mode == 'glmm':
            return 1.0 / (1.0 + np.exp(-eta))
        return eta

    @property
    def variance_components_(self):
        out = {}
        if self.sigma2_e_ is not None:
            out['residual'] = self.sigma2_e_
        out.update(self.sigma2_b_)
        if self.mode == 'spatial':
            out.update({'spatial_sigma2': self.spatial_params_['sigma2'],
                        'spatial_lengthscale2': self.spatial_params_['lengthscale2']})
        out.update({'rho_' + k: v for k, v in self.rho_.items()})
        return out
