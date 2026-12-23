# pylint: disable=unused-argument
# pylint: disable=arguments-differ
#   Copyright 2022 The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

import warnings
from multiprocessing import Manager

import numpy as np
import numpy.typing as npt
import pytensor.tensor as pt
from pandas import DataFrame, Series
from pymc.distributions.distribution import Distribution, _support_point
from pymc.logprob.abstract import _logprob
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.sharedvar import TensorSharedVariable
from pytensor.tensor.variable import TensorVariable

from .utils import TensorLike, _get_posterior_sampler, _sample_posterior

__all__ = ["BART"]


class BARTRV(RandomVariable):
    """Base class for BART."""

    name: str = "BART"
    signature = "(m,n),(m),(),(),() -> (m)"
    dtype: str = "floatX"
    _print_name: tuple[str, str] = ("BART", "\\operatorname{BART}")

    def _supp_shape_from_params(self, dist_params, rep_param_idx=1, param_shapes=None):  # pylint: disable=arguments-renamed
        idx = dist_params[0].ndim - 2
        return [dist_params[0].shape[idx]]

    @classmethod
    def rng_fn(  # pylint: disable=W0237
        cls, rng=None, X=None, Y=None, m=None, alpha=None, beta=None, size=None
    ):
        if not size:
            size = None

        if not hasattr(cls, "all_trees") or not cls.all_trees:
            if isinstance(cls.Y, (TensorSharedVariable, TensorVariable)):
                Y = cls.Y.eval()
            else:
                Y = cls.Y

            if size is not None:
                return np.full((size[0], Y.shape[0]), Y.mean())
            else:
                return np.full(Y.shape[0], Y.mean())
        else:
            sampler = _get_posterior_sampler(cls)
            # X is broadcast along the batch (output) dimensions, keep a single copy
            X = X[(0,) * (X.ndim - 2)]
            # A single posterior draw with shape (n_obs, n_outputs)
            pred = _sample_posterior(sampler, X, rng=rng)
            return pred[:, 0] if size is None else pred.T


bart = BARTRV()


class BART(Distribution):
    r"""
    Bayesian Additive Regression Tree distribution.

    Distribution representing a sum over trees

    Parameters
    ----------
    X : PyTensor Variable, Pandas/Polars DataFrame or Numpy array
        The covariate matrix. Must be 2-dimensional with shape (n_observations, n_features).
    Y : PyTensor Variable, Pandas/Polars DataFrame/Series, or Numpy array
        An initialization vector for the leaf-node values. Must be 1-dimensional with shape
        (n_observations,). ``Y`` is not treated as an observed variable. Its mean initializes the
        sum of trees, and its standard deviation sets the initial leaf-node standard deviation to
        ``Y.std() / sqrt(m)``. Binary ``Y`` is a special case that uses ``3 / sqrt(m)`` instead.
        Therefore, ``Y`` should be on the same scale as the BART variable. For a BART variable
        used as a likelihood's location parameter, the observed response (transformed to the
        BART variable's scale when necessary) is usually a good choice.

        When multiple BART variables model different likelihood parameters, each one should
        receive a separate initialization vector representing plausible values for that parameter
        on the BART variable's scale. In particular, passing the raw response to a BART variable
        that models log standard deviation can substantially overestimate its initial leaf-node
        scale. Instead, pass a length-n vector of plausible log-standard-deviation values, for
        example estimates based on residual or domain knowledge. This vector is used only for
        initialization; the likelihood determines the posterior.
    m : int
        Number of trees.
    response : str
        How the leaf_node values are computed. Available options are ``constant``, ``linear`` or
        ``mix``. Defaults to ``constant``. Options ``linear`` and ``mix`` are still experimental.
    alpha : float
        Controls the prior probability over the depth of the trees.
        Should be in the (0, 1) interval.
    beta : float
        Controls the prior probability over the number of leaves of the trees.
        Should be positive.
    split_prior : Optional[list[float]], default None.
        List of positive numbers, one per column in input data.
        Defaults to None, all covariates have the same prior probability to be selected.
    split_rules : Optional[list[str]], default None
        List of SplitRule objects, one per column in input data.
        Allows using different split rules for different columns. Default is ContinuousSplitRule.
        Other options are OneHotSplitRule and SubsetSplitRule, both meant for categorical variables.

    Notes
    -----
    The parameters ``alpha`` and ``beta`` parametrize the probability that a node at
    depth :math:`d \: (= 0, 1, 2,...)` is non-terminal, given by :math:`\alpha(1 + d)^{-\beta}`.
    The default values are :math:`\alpha = 0.95` and :math:`\beta = 2`.

    This is the recommend prior by Chipman Et al. BART: Bayesian additive regression trees,
    `link <https://doi.org/10.1214/09-AOAS285>`__
    """

    def __new__(
        cls,
        name: str,
        X: TensorLike,
        Y: TensorLike,
        m: int = 50,
        alpha: float = 0.95,
        beta: float = 2.0,
        response: str = "constant",
        split_rules: list[str] | None = None,
        split_prior: npt.NDArray[np.float64] | None = None,
        **kwargs,
    ):
        if response in ["linear", "mix"]:
            warnings.warn(
                "Options linear and mix are experimental and still not well tested\n"
                + "Use with caution."
            )
        # Create a unique manager list for each BART instance
        manager = Manager()
        instance_all_trees = manager.list()

        # Casting integer pm.Data to float can turn the shared variable into a symbolic expression.
        original_X = X
        X, Y = preprocess_xy(X, Y)

        split_prior = np.array([]) if split_prior is None else np.asarray(split_prior)
        if isinstance(original_X, TensorSharedVariable):
            n_features = original_X.get_value(borrow=True).shape[1]
        elif isinstance(X, TensorVariable):
            n_features = X.type.shape[1]
        else:
            n_features = X.shape[1]
        if isinstance(n_features, int):
            if split_prior.size and split_prior.size != n_features:
                raise ValueError(
                    f"split_prior must have one value per column of X ({n_features}), "
                    f"but got {split_prior.size}."
                )
            if split_rules and len(split_rules) != n_features:
                raise ValueError(
                    f"split_rules must have one rule per column of X ({n_features}), "
                    f"but got {len(split_rules)}."
                )

        bart_op_type = type(
            f"BART_{name}",
            (BARTRV,),
            {
                "name": "BART",
                "all_trees": instance_all_trees,
                "inplace": False,
                "initval": Y.mean(),
                "X": X,
                "Y": Y,
                "m": m,
                "response": response,
                "alpha": alpha,
                "beta": beta,
                "split_prior": split_prior,
                "split_rules": split_rules,
            },
        )

        bart_op = bart_op_type()

        Distribution.register(BARTRV)
        Distribution.register(bart_op_type)

        cls.rv_op = bart_op
        params = [X, Y, m, alpha, beta]
        return super().__new__(cls, name, *params, **kwargs)

    @classmethod
    def dist(cls, *params, **kwargs):
        return super().dist(params, **kwargs)

    def logp(self, x, *inputs):
        """Calculate log probability.

        Parameters
        ----------
        x: numeric, TensorVariable
            Value for which log-probability is calculated.

        Returns
        -------
        TensorVariable
        """
        return pt.zeros_like(x)

    @classmethod
    def get_moment(cls, rv, size, *rv_inputs):
        mean = pt.fill(size, rv.Y.mean())
        return mean


def preprocess_xy(X: TensorLike, Y: TensorLike) -> tuple[npt.NDArray, npt.NDArray]:
    if isinstance(Y, (Series, DataFrame)):
        Y = Y.to_numpy()
    if isinstance(X, (Series, DataFrame)):
        X = X.to_numpy()

    try:
        import polars as pl

        if isinstance(X, (pl.Series, pl.DataFrame)):
            X = X.to_numpy()
        if isinstance(Y, (pl.Series, pl.DataFrame)):
            Y = Y.to_numpy()
    except ImportError:
        pass

    Y = Y.astype(float)
    X = X.astype(float)

    if X.ndim != 2:
        raise ValueError(
            "X must be 2-dimensional with shape (n_observations, n_features), "
            f"but got {X.ndim} dimensions."
        )

    if Y.ndim != 1:
        raise ValueError(
            f"Y must be 1-dimensional with shape (n_observations,), but got {Y.ndim} dimensions."
        )

    x_len = X.shape[0]
    y_len = Y.shape[0]
    if isinstance(x_len, int) and isinstance(y_len, int) and x_len != y_len:
        raise ValueError(
            f"X and Y must have the same number of observations, but got X: {x_len} and Y: {y_len}."
        )

    return X, Y


@_logprob.register(BARTRV)
def logp(op, value_var, *dist_params, **kwargs):
    _dist_params = dist_params[3:]
    value_var = value_var[0]
    return BART.logp(value_var, *_dist_params)  # pylint: disable=no-value-for-parameter


@_support_point.register(BARTRV)
def bart_support_point(op, rv, *rv_inputs):
    return pt.full(rv.shape, op.Y.mean(), dtype=rv.dtype)
