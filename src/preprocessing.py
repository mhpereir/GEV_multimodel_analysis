# src/preprocessing.py

import xarray as xr
import numpy as np

def append2yr_GMST_histor(GMST_histor, GMST_ssp):
    return xr.concat([GMST_histor, GMST_ssp.sel(year=slice(2015, 2016))], dim='year')

def append2yr_GMST_ssp(GMST_ssp, GMST_histor):
    return xr.concat([GMST_histor.sel(year=slice(2013, 2014)), GMST_ssp], dim='year')

def smooth_GMST(GMST):
    return GMST.rolling(year=5, center=True).mean().compute()

def select_years_GMST(GMST, years):
    return GMST.sel(year=slice(years[0], years[1]))

def find_baseline_GMST(GMST, years):
    return GMST.sel(year=slice(years[0], years[1])).mean(dim='year')

def calculate_GMST_anomalies(GMST, baseline):
    return GMST - baseline

def normalize_TX1y_by_climatology(TX1y_dict, baseline_mean):
    TX1y_ensemble = {}
    TX1y_normalized = {}

    for scenario, data in TX1y_dict.items():
        climatology = data.mean(dim='member_id')
        temp = (climatology - baseline_mean).values[None, :]
        TX1y_ensemble[scenario] = np.broadcast_to(temp, data.shape)
        TX1y_normalized[scenario] = data - climatology + baseline_mean

    return TX1y_ensemble, TX1y_normalized

def block_max(data, blocklength, years):
    if blocklength == 1:
        return np.arange(len(data)), data, years
    else:
        n_blocks = len(data) // blocklength
        maxima    = np.zeros(n_blocks)
        years_out = np.zeros(n_blocks,)
        indices = np.zeros(n_blocks, dtype=int)
        for i in range(n_blocks):
            start = i * blocklength
            end = (i + 1) * blocklength
            segment = data[start:end]

            year_segment = years[start:end]
            years_out[i] = np.mean(year_segment)

            maxima[i] = np.max(segment)
            indices[i] = start + np.argmax(segment)
        return indices, maxima, years_out

def block_mean(data, blocklength):
    n_blocks = len(data) // blocklength
    means = np.zeros(n_blocks)
    indices = np.zeros(n_blocks, dtype=int)
    for i in range(n_blocks):
        start = i * blocklength
        end = (i + 1) * blocklength
        segment = data[start:end]
        means[i] = np.mean(segment)
        indices[i] = start + len(segment) // 2
    return indices, means

def calculate_empirical_return_period(data, colors): #yearly rate
    sorted_args   = np.argsort(data)
    sorted_data   = data[sorted_args]
    sorted_colors = np.array(colors)[sorted_args]
    rp_empirical = (len(data)+1) / (np.arange(len(data), 0, -1))   #corrected weighbull formula 
    return sorted_data, rp_empirical, sorted_colors

def calculated_yearly_return_period_from_block(rp_b, blocklength):
    rp = 1 / (1 - (1 - 1/rp_b)**(1./blocklength))
    return rp