# LMMNN

## Integrating Random Effects in Deep Neural Networks

This is the working directory for our [JMLR 2023](https://jmlr.org/papers/v24/22-0501.html) and [NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/d35b05a832e2bb91f110d54e34e2da79-Abstract.html) papaers.

For full implementation details see the papers and supplemental material.

## Installation

```
pip install git+https://github.com/gsimchoni/lmmnn
pip install "lmmnn[baselines,sim] @ git+https://github.com/gsimchoni/lmmnn"   # + competitor methods and simulate.py
```

```python
from lmmnn import NLL          # the LMMNN loss layer
```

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
