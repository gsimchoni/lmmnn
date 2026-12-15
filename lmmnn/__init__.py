"""LMMNN: integrating random effects in deep neural networks.

Simchoni & Rosset (2023), "Integrating Random Effects in Deep Neural Networks",
JMLR 24(156):1-57.
"""
from lmmnn.estimator import LMMNN
from lmmnn.layers import NLL

__version__ = "0.1.0"
__all__ = ["LMMNN", "NLL", "__version__"]
