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
"""BART for models written with :mod:`pymc.dims`."""

import pymc.dims as pmd
from pymc.distributions.shape_utils import convert_dims

from pymc_bart.bart import BART as RegularBART

__all__ = ["BART"]


def BART(name: str, X, Y, *args, dims, **kwargs) -> pmd.XTensorVariable:
    """
    Bayesian Additive Regression Tree distribution for :mod:`pymc.dims` models.

    Parameters
    ----------
    name : str
        Name of the variable.
    X : XTensorVariable or xarray.DataArray
        The covariate matrix. Must have two dims, the observation dim and the feature dim,
        in any order.
    Y : Pandas/Polars DataFrame/Series, or Numpy array
        The leaf-node initialization vector, with one value per observation. It should be on the
        same scale as the BART variable; see :class:`pymc_bart.BART` for details. Symbolic values
        are not supported.
    dims : str
        The observation dim of ``X``. It is the only dim of the output: multiple outputs
        (``shape``, ``size``) are not supported.
    ``*args``, ``**kwargs``
        Passed to :class:`pymc_bart.BART`.

    Returns
    -------
    XTensorVariable
        The BART variable with dim ``dims``. It is a view of the variable registered in the model:
        anything that takes the model variable, like the plotting functions or ``pm.do``,
        needs ``model[name]`` instead.
    """
    dims = convert_dims(dims)
    if dims is None or len(dims) != 1:
        raise ValueError(
            f"pymc_bart.dims.BART takes exactly one dim, the observation dim of X, but got {dims}."
        )
    X = pmd.as_xtensor(X).transpose(*dims, ...)
    rv = RegularBART(name, X.values, Y, *args, dims=dims, **kwargs)
    return pmd.as_xtensor(rv, dims=dims)
