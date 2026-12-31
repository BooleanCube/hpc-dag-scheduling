"""Functions built from the primitives, for mathematics, statistics and quantitative research.

A composite is an ordinary Python function that combines nodes and returns a node. It runs while the
DAG is being built and leaves only primitives behind, so the engine needs nothing new for it. Each
docstring gives the number of nodes it creates.

==================  ==================================================
Module              Contents
==================  ==================================================
``constants``       zeros, ones, identity, any constant
``elementwise``     exp, log, trigonometry, maximum, conditions
``reductions``      totals, means, quantiles, along an axis
``linalg``          solving, regression, factorizations, eigenvectors
``timeseries``      lags, returns, cumulative, rolling, exponential
``panel``           calculations across assets on each date
``portfolio``       covariance, weights, risk measures
``pricing``         options, simulated paths
``blocks``          splitting a large tensor into blocks
==================  ==================================================
"""
