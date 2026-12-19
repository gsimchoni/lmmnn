# LMMNN

## Integrating Random Effects in Deep Neural Networks

This is the working directory for our [JMLR 2023](https://jmlr.org/papers/v24/22-0501.html) and [NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/d35b05a832e2bb91f110d54e34e2da79-Abstract.html) papaers.

For full implementation details see the papers and supplemental material.

## Installation

```
pip install git+https://github.com/gsimchoni/lmmnn
pip install "lmmnn[baselines,sim] @ git+https://github.com/gsimchoni/lmmnn"   # + competitor methods and simulate.py
```

## Usage

```python
from lmmnn import LMMNN

# random intercepts (one or more crossed grouping variables)
m = LMMNN(mode="intercepts", hidden_units=(100, 50, 25, 12), dropout=0.25, epochs=100)
m.fit(X_train, y_train, groups=df_train[["school", "teacher"]])
m.variance_components_          # {'residual': ..., 'school': ..., 'teacher': ...}
m.random_effects_               # BLUPs, one pandas Series per grouping variable
y_hat = m.predict(X_test, groups=df_test[["school", "teacher"]])   # unseen levels get b = 0

# longitudinal: random intercept + random slope on time, with their correlation
LMMNN(mode="slopes", slope_degree=1, estimate_cors=["01"]).fit(X, y, groups=subject, time=t)

# spatial Gaussian-process random effect; predict() kriges to new coordinates
LMMNN(mode="spatial").fit(X, y, coords=lonlat)

# binary outcome, logistic random intercepts; predict() returns P(y = 1)
LMMNN(mode="glmm").fit(X, y01, groups=cluster)
LMMNN(mode="glmm").fit(X, y01, groups=df[["school", "teacher"]])   # crossed: Laplace approximation
```

With one grouping variable the GLMM loss uses Gauss-Hermite quadrature as in the paper. With several crossed
grouping variables it uses the Laplace approximation (the quantity `lme4::glmer(nAGQ = 1)` maximises; tested
against glmer) and the random effects are conditional modes. Because the loss is evaluated per minibatch, its
variance estimates are biased downward when a level has few observations in any one batch, so by default
(`refit_variances=True`) the variances are re-estimated after training on the full training data with f(X) held
fixed, by maximising the Laplace likelihood (what glmer does with f(X) as an offset), and the random effects are
then predicted with them. In a simulation with true variances 0.76 and 2.15 (glmer with the true f: 0.83, 2.09),
the minibatch estimates were 0.64 and 1.22 and the refit gave 0.83 and 2.08; test AUC was 0.82 either way, versus
0.66 when only one random effect was modelled.

`LMMNN` wraps the `NLL` Keras layer (`from lmmnn import NLL`), which can also be used directly in custom
architectures. The research functions used for the papers (`lmmnn.nn.reg_nn_lmm`, also covering the
`survival`, `spatial_embedded` and `spatial_and_categoricals` modes and non-linear g(Z), plus the competitor
methods) are unchanged.

## Reproducing the papers

For running the simulations use the `simulate.py` file, like so:

```
python simulate.py --conf conf_files/conf_random_intercepts.yaml --out res.csv
```

The `--conf` attribute accepts a yaml file such as `conf_random_intercepts.yaml` which you can change.

To run various real data experiments see the jupyter notebooks in the notebooks folder. We cannot unfortunately attach the actual datasets, see papers for details.

For using LMMNN with your own data use the `NLL` loss layer as shown in notebooks and simulation.

## Requirements and tests

Tested with TensorFlow 2.15 (Keras 2) through current TensorFlow releases (Keras 3), NumPy 1.x and 2.x, pandas 1.x and 2.x.
Core dependencies: `tensorflow`, `numpy`, `scipy`, `pandas`, `scikit-learn`; extras `[sim]` (`pyyaml`) for `simulate.py`,
`[baselines]` (`torch`, `gpytorch`, `lifelines`) for the DKL/SVDKL baselines and the survival C-index, `[test]` (`pytest`).

```
pytest                              # unit tests, incl. equivalence with the original NLL layer
python tools/smoke_configs.py       # every conf_files/*.yaml and method at a small scale
```
