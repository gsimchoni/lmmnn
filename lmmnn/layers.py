import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Layer


class _Clip(keras.constraints.Constraint):
    """Clip a weight to ``[min_value, max_value]``.

    Keras 3 releases before 3.13 accept only ``Constraint`` instances (not
    plain callables) as weight constraints; 3.12 is the newest Keras that
    supports Python 3.10.
    """

    def __init__(self, min_value, max_value=np.inf):
        self.min_value = min_value
        self.max_value = max_value

    def __call__(self, w):
        return tf.clip_by_value(w, self.min_value, self.max_value)

    def get_config(self):
        return {"min_value": self.min_value, "max_value": self.max_value}


def _clip_min(min_value):
    return _Clip(min_value)


def glmm_laplace_nll(y_true, y_pred, Z_idxs, sig2bs, n_iter=20, out_dtype=tf.float32):
    """Laplace approximation to the negative log-likelihood of a logistic GLMM
    with one or more (possibly crossed) random intercepts, for one minibatch.

    eta = y_pred + sum_k Z_k b_k, b_k ~ N(0, sig2bs[k] I). The random part
    a = Z b ~ N(0, Sigma), Sigma = sum_k sig2bs[k] Z_k Z_k', is integrated out
    with the Laplace approximation, found by Newton's method in observation space
    (Rasmussen & Williams 2006, Algorithm 3.1), so neither D^-1 nor a per-level
    design is needed. The Newton iterations are unrolled, so gradients include
    the dependence of the mode on f and the variance components. This is the
    quantity lme4::glmer(nAGQ = 1) evaluates (its deviance / 2). Computed in
    float64 and returned as ``out_dtype``.
    """
    dtype = tf.float64
    y = tf.reshape(tf.cast(y_true, dtype), [-1])
    f = tf.reshape(tf.cast(y_pred, dtype), [-1])
    n = tf.shape(y)[0]
    Sigma = tf.zeros([n, n], dtype)
    for k, Z_idx in enumerate(Z_idxs):
        z = tf.reshape(Z_idx, [-1])
        same = tf.cast(tf.equal(z[:, None], z[None, :]), dtype)
        Sigma += tf.cast(sig2bs[k], dtype) * same
    eye = tf.eye(n, dtype=dtype)

    def factor(a):
        p = tf.sigmoid(f + a)
        W = p * (1 - p)
        sW = tf.sqrt(W)
        L = tf.linalg.cholesky(eye + sW[:, None] * Sigma * sW[None, :])
        return p, W, sW, L

    a = tf.zeros([n], dtype)
    alpha = tf.zeros([n], dtype)
    for _ in range(n_iter):
        p, W, sW, L = factor(a)
        b = W * a + (y - p)
        v = tf.linalg.triangular_solve(L, (sW * tf.linalg.matvec(Sigma, b))[:, None], lower=True)
        alpha = b - sW * tf.reshape(tf.linalg.triangular_solve(L, v, lower=True, adjoint=True), [-1])
        a = tf.linalg.matvec(Sigma, alpha)
    _, _, _, L = factor(a)
    eta = f + a
    nll = (0.5 * tf.reduce_sum(alpha * a)
           - tf.reduce_sum(y * eta - tf.math.softplus(eta))
           + tf.reduce_sum(tf.math.log(tf.linalg.diag_part(L))))
    return tf.cast(nll, out_dtype)


class NLL(Layer):
    """Negative Log Likelihood Loss Layer.

    Takes ``(y_true, y_pred, Z_idxs)``, adds the mixed-model negative log
    likelihood of the minibatch as a loss and returns ``y_pred`` unchanged.
    Variance components (and correlations / Weibull parameters) are trainable
    weights of this layer.
    """

    def __init__(self, mode, sig2e, sig2bs, rhos=[], weibull_init=[], est_cors=[],
                 Z_non_linear=False, dist_matrix=None, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.Z_non_linear = Z_non_linear
        self.est_cors = list(est_cors)
        self.sig2bs = self._weight('sig2bs', sig2bs, _clip_min(1e-18))
        if self.mode in ['intercepts', 'slopes', 'spatial', 'spatial_embedded', 'spatial_and_categoricals']:
            self.sig2e = self._weight('sig2e', sig2e, _clip_min(1e-18))
            if self.mode in ['spatial', 'spatial_and_categoricals']:
                self.dist_matrix = tf.constant(dist_matrix, dtype=tf.float32)
                self.max_loc = dist_matrix.shape[1] - 1
                self.spatial_delta = int(0.0 * dist_matrix.shape[1])
        if self.mode == 'slopes' and len(self.est_cors) > 0:
            self.rhos = self._weight('rhos', rhos, _Clip(-1.0, 1.0))
        if self.mode == 'glmm':
            # one random intercept: 5-point Gauss-Hermite quadrature (as in the paper);
            # several (crossed) random intercepts: Laplace approximation
            self.nGQ = 5
            self.x_ks, self.w_ks = np.polynomial.hermite.hermgauss(self.nGQ)
            self.laplace_iters = 20
        if self.mode == 'survival':
            self.weibull_lambda = self._weight('weibull_lambda', weibull_init[0], _clip_min(1e-5))
            self.weibull_nu = self._weight('weibull_nu', weibull_init[1], _clip_min(1e-5))

    def _weight(self, name, value, constraint):
        value = np.asarray(value, dtype=np.float32)
        return self.add_weight(name=name, shape=value.shape,
                               initializer=keras.initializers.Constant(value),
                               constraint=constraint, trainable=True)

    def get_vars(self):
        if self.mode in ['intercepts', 'spatial', 'spatial_embedded', 'spatial_and_categoricals']:
            return self.sig2e.numpy(), self.sig2bs.numpy(), [], []
        if self.mode == 'glmm':
            return None, self.sig2bs.numpy(), [], []
        if self.mode == 'survival':
            return None, self.sig2bs.numpy(), [], [self.weibull_lambda.numpy(), self.weibull_nu.numpy()]
        if hasattr(self, 'rhos'):
            return self.sig2e.numpy(), self.sig2bs.numpy(), self.rhos.numpy(), []
        return self.sig2e.numpy(), self.sig2bs.numpy(), [], []

    def getZ(self, N, Z_idx, min_Z, max_Z):
        """Dense one-hot Z for the minibatch, columns min_Z..max_Z."""
        if self.Z_non_linear:
            return Z_idx
        Z_idx = tf.reshape(tf.cast(Z_idx, tf.int64), [-1])
        return tf.one_hot(Z_idx - min_Z, tf.cast(max_Z - min_Z + 1, tf.int32), dtype=tf.float32)

    def getD(self, min_Z, max_Z):
        idx = tf.range(min_Z, max_Z + 1)
        M = tf.gather(tf.gather(self.dist_matrix, idx, axis=0), idx, axis=1)
        return self.sig2bs[0] * tf.math.exp(-M / (2 * self.sig2bs[1]))

    def custom_loss_lm(self, y_true, y_pred, Z_idxs):
        N = tf.shape(y_true)[0]
        V = self.sig2e * tf.eye(N)
        if self.mode in ['intercepts', 'spatial_embedded', 'spatial_and_categoricals']:
            categoricals_loc = 1 if self.mode == 'spatial_and_categoricals' else 0
            for k, Z_idx in enumerate(Z_idxs[categoricals_loc:]):
                min_Z = tf.reduce_min(Z_idx)
                max_Z = tf.reduce_max(Z_idx)
                Z = self.getZ(N, Z_idx, min_Z, max_Z)
                sig2bs_loc = k
                if self.mode == 'spatial_and_categoricals':  # first 2 sig2bs go to kernel
                    sig2bs_loc += 2
                V += self.sig2bs[sig2bs_loc] * tf.matmul(Z, Z, transpose_b=True)
        if self.mode == 'slopes':
            min_Z = tf.reduce_min(Z_idxs[0])
            max_Z = tf.reduce_max(Z_idxs[0])
            Z0 = self.getZ(N, Z_idxs[0], min_Z, max_Z)
            t = tf.reshape(tf.cast(Z_idxs[1], tf.float32), [-1, 1])
            n_sig2bs = self.sig2bs.shape[0]
            Z_list = [Z0] + [(t ** k) * Z0 for k in range(1, n_sig2bs)]
            for k in range(n_sig2bs):
                for j in range(n_sig2bs):
                    if k == j:
                        sig = self.sig2bs[k]
                    else:
                        rho_symbol = ''.join(map(str, sorted([k, j])))
                        if rho_symbol not in self.est_cors:
                            continue
                        rho = self.rhos[self.est_cors.index(rho_symbol)]
                        sig = rho * tf.math.sqrt(self.sig2bs[k]) * tf.math.sqrt(self.sig2bs[j])
                    V += sig * tf.matmul(Z_list[j], Z_list[k], transpose_b=True)
        if self.mode in ['spatial', 'spatial_and_categoricals']:
            min_Z = tf.reduce_min(Z_idxs[0])
            max_Z = tf.reduce_max(Z_idxs[0])
            D = self.getD(min_Z, max_Z)
            Z = self.getZ(N, Z_idxs[0], min_Z, max_Z)
            V += tf.matmul(Z, tf.matmul(D, Z, transpose_b=True))
        resid = y_true - y_pred
        if self.Z_non_linear:
            V_inv_y = tf.matmul(tf.linalg.inv(V), resid)
        else:
            V_inv_y = tf.linalg.solve(V, resid)
        loss2 = tf.matmul(resid, V_inv_y, transpose_a=True)
        _, loss1 = tf.linalg.slogdet(V)
        return 0.5 * tf.cast(N, tf.float32) * np.log(2 * np.pi) + 0.5 * loss1 + 0.5 * loss2

    def custom_loss_glm(self, y_true, y_pred, Z_idxs):
        """Logistic random-intercept NLL. One random intercept: Gauss-Hermite
        quadrature per cluster in the minibatch, in log space with segment sums.
        Several crossed random intercepts: Laplace approximation."""
        if len(Z_idxs) > 1:
            return glmm_laplace_nll(y_true, y_pred, Z_idxs, self.sig2bs, self.laplace_iters)
        Z_idx = tf.reshape(tf.cast(Z_idxs[0], tf.int64), [-1])
        seg = Z_idx - tf.reduce_min(Z_idx)
        n_seg = tf.cast(tf.reduce_max(seg) + 1, tf.int32)
        y = tf.reshape(y_true, [-1])
        f = tf.reshape(y_pred, [-1])
        yf = tf.math.unsorted_segment_sum(y * f, seg, n_seg)            # (q,)
        ysum = tf.math.unsorted_segment_sum(y, seg, n_seg)              # (q,)
        s = np.sqrt(2.0) * tf.sqrt(self.sig2bs[0]) * tf.constant(self.x_ks, tf.float32)  # (nGQ,)
        log_gamma = tf.math.unsorted_segment_sum(tf.math.softplus(f[:, None] + s[None, :]), seg, n_seg)  # (q, nGQ)
        log_w = tf.constant(np.log(self.w_ks / np.sqrt(np.pi)), tf.float32)
        terms = yf[:, None] + ysum[:, None] * s[None, :] - log_gamma + log_w[None, :]
        # clusters absent from the batch contribute log(sum(w)/sqrt(pi)) = 0
        return -tf.reduce_sum(tf.reduce_logsumexp(terms, axis=1))

    def custom_loss_survival(self, y_true, y_pred, Z_idxs):
        N = tf.shape(y_true)[0]
        min_Z = tf.reduce_min(Z_idxs[0])
        max_Z = tf.reduce_max(Z_idxs[0])
        Z = self.getZ(N, Z_idxs[0], min_Z, max_Z)
        event = tf.cast(Z_idxs[1], tf.float32)
        Z_idx = tf.reshape(tf.cast(Z_idxs[0], tf.int64), [-1])
        event_sums = tf.math.unsorted_segment_sum(event, Z_idx - min_Z, tf.cast(max_Z - min_Z + 1, tf.int32))
        Hs = self.weibull_lambda * tf.math.pow(y_true, self.weibull_nu)
        hs = self.weibull_lambda * self.weibull_nu * tf.math.pow(y_true, self.weibull_nu - 1)
        sum_exps = tf.matmul(Z, Hs * tf.math.exp(y_pred), transpose_a=True)
        sig2b = self.sig2bs[0]
        l1 = tf.reduce_sum(event_sums * tf.math.log(sig2b) - tf.math.lgamma(1 / sig2b) + tf.math.lgamma(1 / sig2b + event_sums))
        l2 = tf.reduce_sum(-(1 / sig2b + event_sums) * tf.math.log(sum_exps * sig2b + 1))
        l3 = tf.reduce_sum(tf.matmul(Z, (y_pred + tf.math.log(hs)) * event, transpose_a=True))
        return -(l1 + l2 + l3)

    def compute_output_shape(self, *args, **kwargs):
        return (None, 1)

    def call(self, y_true, y_pred, Z_idxs):
        y_true = tf.cast(y_true, tf.float32)
        if self.mode == 'glmm':
            loss = self.custom_loss_glm(y_true, y_pred, Z_idxs)
        elif self.mode == 'survival':
            loss = self.custom_loss_survival(y_true, y_pred, Z_idxs)
        else:
            loss = self.custom_loss_lm(y_true, y_pred, Z_idxs)
        self.add_loss(tf.reshape(loss, []))
        return y_pred
