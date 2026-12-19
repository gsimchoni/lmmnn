import numpy as np
import pandas as pd
from scipy import sparse
import scipy.sparse.linalg  # noqa: F401  (sparse.linalg)

from tensorflow.keras import Model

from lmmnn.utils import NNResult, get_cov_mat, get_dummies


def get_D_est(qs, sig2bs):
    D_hat = sparse.eye(np.sum(qs))
    D_hat.setdiag(np.repeat(sig2bs, qs))
    return D_hat

def _crossed_design(Z_idxs, qs):
    return sparse.hstack([get_dummies(np.asarray(z), q) for z, q in zip(Z_idxs, qs)]).tocsr().astype(np.float64)


def _glmm_modes(Z, y, f, d, b0=None, max_iter=100, tol=1e-10):
    """Newton's method (sparse Hessian, step halving) for the conditional modes;
    d holds each column's prior variance."""
    d_inv = 1.0 / d

    def objective(b):
        eta = f + Z @ b
        return np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(d_inv * b ** 2)

    b = np.zeros(Z.shape[1]) if b0 is None else b0.copy()
    obj = objective(b)
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(f + Z @ b)))
        grad = Z.T @ (y - p) - d_inv * b
        H = (Z.T @ sparse.diags(p * (1 - p)) @ Z + sparse.diags(d_inv)).tocsc()
        step = sparse.linalg.spsolve(H, grad)
        t = 1.0
        while t > 1e-8:
            new_obj = objective(b + t * step)
            if new_obj >= obj - 1e-12 * abs(obj):
                break
            t /= 2
        b, obj = b + t * step, new_obj
        if np.max(np.abs(t * step)) < tol:
            break
    return b


def glmm_conditional_modes(Z_idxs, qs, y, f, sig2bs, max_iter=100, tol=1e-10):
    """Conditional modes of crossed logistic random intercepts (what
    lme4::ranef returns for glmer): maximise
    sum_i [y_i eta_i - log(1 + exp(eta_i))] - sum_k |b_k|^2 / (2 sig2bs[k]),
    eta = f + sum_k Z_k b_k, by Newton's method with sparse Hessians and step
    halving. Returns b stacked as [b_0 (qs[0]), b_1 (qs[1]), ...]."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_modes(_crossed_design(Z_idxs, qs), y, f, d, max_iter=max_iter, tol=tol)


def _glmm_laplace_nll_full(Z, y, f, d, b0=None):
    """Full-data Laplace NLL of the logistic GLMM with f as offset, and the modes:
    -l(b) + b' D^-1 b / 2 + log|I + D^1/2 Z' W Z D^1/2| / 2 (lme4's deviance / 2)."""
    b = _glmm_modes(Z, y, f, d, b0)
    eta = f + Z @ b
    p = 1.0 / (1.0 + np.exp(-eta))
    sD = sparse.diags(np.sqrt(d))
    M = (sparse.identity(Z.shape[1]) + sD @ Z.T @ sparse.diags(p * (1 - p)) @ Z @ sD).tocsc()
    logdet = np.sum(np.log(np.abs(sparse.linalg.splu(M).U.diagonal())))  # M is SPD
    nll = -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * np.sum(b ** 2 / d) + 0.5 * logdet
    return nll, b


def glmm_laplace_nll_full(Z_idxs, qs, y, f, sig2bs):
    """Full-data Laplace NLL (lme4::glmer(nAGQ = 1)'s deviance / 2) at given
    variance components, with f as an offset."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_laplace_nll_full(_crossed_design(Z_idxs, qs), y, f, d)[0]


def glmm_refit_variances(Z_idxs, qs, y, f, sig2bs_init, min_sig2=1e-6, max_sig2=1e3):
    """Re-estimate crossed logistic random-intercept variances after training:
    holding the network output f fixed as an offset, maximise the full-data
    Laplace likelihood over the variances (what lme4::glmer(nAGQ = 1) does with
    f as an offset). The minibatch loss alone biases these downward when levels
    are spread thinly across batches. Optimises log-variances with bounded
    Nelder-Mead from sig2bs_init. Returns (sig2bs, nll)."""
    from scipy.optimize import minimize
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    Z = _crossed_design(Z_idxs, qs)
    qs = np.asarray(qs)
    state = {'b': None}

    def nll(log_s2):
        d = np.repeat(np.exp(log_s2), qs)
        value, state['b'] = _glmm_laplace_nll_full(Z, y, f, d, state['b'])
        return value

    x0 = np.log(np.clip(np.asarray(sig2bs_init, dtype=np.float64), min_sig2 * 10, max_sig2 / 10))
    bounds = [(np.log(min_sig2), np.log(max_sig2))] * len(x0)
    res = minimize(nll, x0, method='Nelder-Mead', bounds=bounds,
                   options={'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 400 * len(x0), 'maxfev': 800 * len(x0)})
    return np.exp(res.x), float(res.fun)


def calc_b_hat(X_train, y_train, y_pred_tr, qs, q_spatial, sig2e, sig2bs, sig2bs_spatial,
    Z_non_linear, model, ls, mode, rhos, est_cors, dist_matrix, weibull_ests, sample_n_train=10000):
    experimental = False
    if mode in ['intercepts', 'spatial_and_categoricals']:
        if Z_non_linear or len(qs) > 1 or mode == 'spatial_and_categoricals':
            delta_loc = 0
            if mode == 'spatial_and_categoricals':
                delta_loc = 1
            gZ_trains = []
            for k in range(len(sig2bs)):
                gZ_train = get_dummies(X_train['z' + str(k + delta_loc)].values, qs[k])
                if Z_non_linear:
                    W_est = model.get_layer('Z_embed' + str(k)).get_weights()[0]
                    gZ_train = gZ_train @ W_est
                gZ_trains.append(gZ_train)
            if Z_non_linear:
                if X_train.shape[0] > 10000:
                    samp = np.random.choice(X_train.shape[0], 10000, replace=False)
                else:
                    samp = np.arange(X_train.shape[0])
                gZ_train = np.hstack(gZ_trains)
                gZ_train = gZ_train[samp]
                n_cats = ls
            else:
                gZ_train = sparse.hstack(gZ_trains)
                n_cats = qs
                samp = np.arange(X_train.shape[0])
                if not experimental:
                    # in spatial_and_categoricals increase this as you can
                    if mode == 'spatial_and_categoricals' and X_train.shape[0] > sample_n_train:
                        samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
                    elif X_train.shape[0] > 100000:
                        # Z linear, multiple categoricals, V is relatively sparse, will solve with sparse.linalg.cg
                        # consider sampling or "inducing points" approach if matrix is huge
                        # samp = np.random.choice(X_train.shape[0], 100000, replace=False)
                        pass
                gZ_train = gZ_train.tocsr()[samp]
            if not experimental:
                D = get_D_est(n_cats, sig2bs)
                V = gZ_train @ D @ gZ_train.T + sparse.eye(gZ_train.shape[0]) * sig2e
                if mode == 'spatial_and_categoricals':
                    gZ_train_spatial = get_dummies(X_train['z0'].values, q_spatial)
                    D_spatial = sig2bs_spatial[0] * np.exp(-dist_matrix / (2 * sig2bs_spatial[1]))
                    gZ_train_spatial = gZ_train_spatial[samp]
                    V += gZ_train_spatial @ D_spatial @ gZ_train_spatial.T
                    gZ_train = sparse.hstack([gZ_train, gZ_train_spatial])
                    D = sparse.block_diag((D, D_spatial))
                    V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
                else:
                    if Z_non_linear:
                        V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
                    else:
                        V_inv_y = sparse.linalg.cg(V, y_train.values[samp] - y_pred_tr[samp])[0]
                b_hat = D @ gZ_train.T @ V_inv_y
            else:
                if mode == 'spatial_and_categoricals':
                    raise ValueError('experimental inverse not yet implemented in this mode')
                D_inv = get_D_est(n_cats, 1 / sig2bs)
                A = gZ_train.T @ gZ_train / sig2e + D_inv
                b_hat = np.linalg.inv(A.toarray()) @ gZ_train.T / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
                b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
        else:
            b_hat = single_random_intercept_b_hat(X_train, y_train, y_pred_tr, qs, sig2e, sig2bs)
    elif mode == 'slopes':
        q = qs[0]
        Z0 = get_dummies(X_train['z0'], q)
        t = X_train['t'].values
        N = X_train.shape[0]
        Z_list = [Z0]
        for k in range(1, len(sig2bs)):
            Z_list.append(sparse.spdiags(t ** k, 0, N, N) @ Z0)
        gZ_train = sparse.hstack(Z_list)
        cov_mat = get_cov_mat(sig2bs, rhos, est_cors)
        if not experimental:
            D = sparse.kron(cov_mat, sparse.eye(q))
            V = gZ_train @ D @ gZ_train.T + sparse.eye(gZ_train.shape[0]) * sig2e
            V_inv_y = sparse.linalg.cg(V, y_train.values - y_pred_tr)[0]
            b_hat = D @ gZ_train.T @ V_inv_y
        else:
            D = sparse.kron(cov_mat, np.eye(q))
            D_inv = np.linalg.inv(D)
            A = gZ_train.T @ gZ_train / sig2e + D_inv
            b_hat = np.linalg.inv(A) @ gZ_train.T / sig2e @ (y_train.values - y_pred_tr)
            b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'glmm' and len(qs) > 1:
        # crossed random intercepts: conditional modes (posterior mean is intractable)
        Z_idxs = [X_train['z' + str(k)].values for k in range(len(qs))]
        b_hat = glmm_conditional_modes(Z_idxs, qs, y_train.values, y_pred_tr, sig2bs)
    elif mode == 'glmm':
        nGQ = 5
        x_ks, w_ks = np.polynomial.hermite.hermgauss(nGQ)
        a = np.unique(X_train['z0'])
        b_hat_numerators = []
        b_hat_denominators = []
        q = qs[0]
        for i in range(q):
            if i in a:
                i_vec = X_train['z0'] == i
                y_i = y_train.values[i_vec]
                f_i = y_pred_tr[i_vec]
                yf = np.dot(y_i, f_i)
                k_sum_num = 0
                k_sum_den = 0
                for k in range(nGQ):
                    sqrt2_sigb_xk = np.sqrt(2) * np.sqrt(sig2bs[0]) * x_ks[k]
                    y_sum_x = y_i.sum() * sqrt2_sigb_xk
                    log_gamma_sum = np.sum(np.log(1 + np.exp(f_i + sqrt2_sigb_xk)))
                    k_exp = np.exp(yf + y_sum_x - log_gamma_sum) * w_ks[k] / np.sqrt(np.pi)
                    k_sum_num = k_sum_num + sqrt2_sigb_xk * k_exp
                    k_sum_den = k_sum_den + k_exp
                b_hat_numerators.append(k_sum_num)
                if k_sum_den == 0.0:
                    b_hat_denominators.append(1)
                else:
                    b_hat_denominators.append(k_sum_den)
            else:
                b_hat_numerators.append(0)
                b_hat_denominators.append(1)
        b_hat = np.array(b_hat_numerators) / np.array(b_hat_denominators)
    elif mode == 'spatial':
        gZ_train = get_dummies(X_train['z0'].values, q_spatial)
        D = sig2bs_spatial[0] * np.exp(-dist_matrix / (2 * sig2bs_spatial[1]))
        N = gZ_train.shape[0]
        # increase this as you can
        if X_train.shape[0] > sample_n_train:
            samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
        else:
            samp = np.arange(X_train.shape[0])
        gZ_train = gZ_train[samp]
        V = gZ_train @ D @ gZ_train.T + np.eye(gZ_train.shape[0]) * sig2e
        V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
        b_hat = D @ gZ_train.T @ V_inv_y
        # A = gZ_train.T @ gZ_train / sig2e + D_inv
        # A_inv_Zt = np.linalg.inv(A) @ gZ_train.T
        # b_hat = A_inv_Zt / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
        # b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'spatial_embedded':
        loc_df = X_train[['D1', 'D2']]
        last_layer = Model(inputs = model.input[2], outputs = model.layers[-2].output)
        gZ_train = last_layer.predict([loc_df])
        if X_train.shape[0] > sample_n_train:
            samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
        else:
            samp = np.arange(X_train.shape[0])
        gZ_train = gZ_train[samp]
        n_cats = ls
        D_inv = get_D_est(n_cats, 1 / sig2bs_spatial)
        A = gZ_train.T @ gZ_train / sig2e + D_inv
        b_hat = np.linalg.inv(A) @ gZ_train.T / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
        b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'survival':
        Hs = weibull_ests[0] * (y_train ** weibull_ests[1])
        b_hat = []
        for i in range(qs[0]):
            i_vec = X_train['z0'] == i
            D_i = X_train['C0'][i_vec].sum()
            A_i = 1 / sig2bs[0] + D_i
            C_i = 1 / sig2bs[0] + np.sum(Hs[i_vec] * np.exp(y_pred_tr[i_vec]))
            b_i = A_i / C_i
            b_hat.append(b_i)
        b_hat = np.array(b_hat)
    return b_hat

def single_random_intercept_b_hat(X_train, y_train, y_pred_tr, qs, sig2e, sig2bs):
    pred_df = pd.DataFrame({'z0': X_train['z0'], 'true': y_train, 'pred': y_pred_tr})
    y_train_bar = pred_df.groupby('z0')['true'].mean()
    y_pred_bar = pred_df.groupby('z0')['pred'].mean()
    ns = pred_df.groupby('z0').size()
    y_train_bar = y_train_bar.reindex(np.arange(qs[0]), fill_value=0)
    y_pred_bar = y_pred_bar.reindex(np.arange(qs[0]), fill_value=0)
    ns = ns.reindex(np.arange(qs[0]), fill_value=0)
    b_hat = ns * sig2bs[0] * (y_train_bar - y_pred_bar) / (sig2e + ns * sig2bs[0])
    b_hat = np.array(b_hat)
    return b_hat

