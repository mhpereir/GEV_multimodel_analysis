import pymc as pm
import pymc_extras.distributions as pmx
import arviz as az
from scipy.stats import genextreme as gev
from scipy.optimize import minimize
import numpy as np

# --- PyMC Bayesian GEV Fitting ---

def fit_bayesian_gev(data, return_level_p=None, **kwargs):
    with pm.Model() as model:
        loc = pm.Normal('loc', mu=np.mean(data), sigma=5)
        scale = pm.HalfNormal('scale', sigma=2)
        shape = pm.TruncatedNormal('shape', mu=0, sigma=0.2, lower=-0.4, upper=0.4)

        pmx.GenExtreme('gev', mu=loc, sigma=scale, xi=shape, observed=data)

        if return_level_p is not None:
            z_p = pm.Deterministic(
                'z_p',
                pm.math.switch(
                    pm.math.eq(shape, 0),
                    loc - scale * pm.math.log(-pm.math.log(1 - return_level_p)),
                    loc - scale / shape * (1 - (-pm.math.log(1 - return_level_p)) ** (-shape))
                )
            )

        idata = pm.sample(
            2000, cores=2, chains=2, tune=1000, target_accept=0.99, init="adapt_diag",
            initvals={"loc": np.mean(data), "scale": 1.0, "shape": -0.1}, **kwargs
        )

    return idata

def fit_bayesian_gev_covar(data, covariate, return_level_p=None, **kwargs):
    with pm.Model() as model:
        beta_0 = pm.Normal('beta_0', mu=np.mean(data), sigma=10)
        beta_1 = pm.Normal('beta_1', mu=0, sigma=5)
        scale = pm.HalfNormal('scale', sigma=5)
        shape = pm.TruncatedNormal('shape', mu=0, sigma=0.2, lower=-0.5, upper=0.5)

        loc = pm.Deterministic("loc", beta_0 + beta_1 * covariate)
        pmx.GenExtreme('gev', mu=loc, sigma=scale, xi=shape, observed=data)

        if return_level_p is not None:
            z_p = pm.Deterministic(
                'z_p',
                pm.math.switch(
                    pm.math.eq(shape, 0),
                    loc - scale * pm.math.log(-pm.math.log(1 - return_level_p)),
                    loc - scale / shape * (1 - (-pm.math.log(1 - return_level_p)) ** (-shape))
                )
            )

        idata = pm.sample(
            5000, cores=4, chains=4, tune=2000, target_accept=0.98,
            initvals={"loc": np.mean(data), "scale": 1.0, "shape": -0.1}, **kwargs
        )

    return idata

# --- Scipy MLE GEV Fitting ---

def negative_log_likelihood(params, data):
    loc, scale, shape = params
    if scale <= 0:
        return np.inf
    return -np.sum(gev.logpdf(data, c=shape, loc=loc, scale=scale))

def negative_log_likelihood_covar(params, data, covariate):
    beta_0, beta_1, scale, shape = params
    loc = beta_0 + beta_1 * covariate
    if scale <= 0:
        return np.inf
    return -np.sum(gev.logpdf(data, c=shape, loc=loc, scale=scale))

def fit_mle_gev(data):
    initial = [np.mean(data), np.std(data), 0.1]  # loc, scale, shape
    bounds = [(None, None), (1e-3, None), (-0.5, 0.5)]
    res = minimize(negative_log_likelihood, initial, args=(data,), bounds=bounds, method='Powell', options={'disp': True})
    if not res.success:
        raise RuntimeError("MLE stationary GEV fit failed: " + res.message)
    return res.x[2], res.x[0], res.x[1]  # shape, loc, scale

def fit_mle_gev_covar(data, covariate):
    initial = [np.mean(data), -1, np.std(data), 0.1]  # beta_0, beta_1, scale, shape
    bounds = [(None, None), (None, None), (1e-3, None), (-0.5, 0.5)]
    res = minimize(negative_log_likelihood_covar, initial, args=(data, covariate), bounds=bounds, method='Powell', options={'disp': True})
    if not res.success:
        raise RuntimeError("MLE covariate GEV fit failed: " + res.message)
    return res.x  # beta_0, beta_1, scale, shape


# --- Parallelization ---

def fit_bayesian_gev_for_bin(scen_key, nbin_key, data_yearly_bin):
    trace_yearly_bin = fit_bayesian_gev(data_yearly_bin, return_level_p=1/100)

    return f"{scen_key}-{nbin_key}", {"yearly": trace_yearly_bin}