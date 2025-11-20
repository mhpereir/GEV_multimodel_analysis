import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))  # Add src/ to the Python path

# Import project configuration and modules
from src.config import (
    time_period, color_period, baseline_years, analysis_historical_years,
    analysis_projection_years, path_to_tasmax, path_to_plots
)
from src.io import open_TX1yr
from src.preprocessing import block_max, normalize_TX1y_by_climatology, calculate_empirical_return_period, calculated_yearly_return_period_from_block
from src.modeling import fit_bayesian_gev

import os
import numpy as np
import matplotlib.pyplot as plt
import arviz as az
from scipy.stats import genextreme as gev

# Define the size of the block used for block maxima
blocklength = 10
# Output path for plots
path_to_plots += "gev_stationary_bayesian_blocks/"

# Create output directory if it doesn't exist
os.makedirs(path_to_plots, exist_ok=True)


print("Loading and processing data...")

# Load TX1y data for baseline
TX1y_analysis_canesm = {}
TX1y_analysis_cesm   = {}
TX1y_baseline_canesm = open_TX1yr('CanESM5', path_to_tasmax, 'historical', baseline_years)
TX1y_baseline_cesm   = open_TX1yr('CESM2',   path_to_tasmax, 'historical', baseline_years, cesm_sim='cmip6')

# Load TX1y data for all scenarios in the analysis period
for scenario in time_period:
    period = analysis_historical_years if scenario == 'historical' else analysis_projection_years
    TX1y_analysis_canesm[scenario] = open_TX1yr('CanESM5', path_to_tasmax, scenario, period)
    TX1y_analysis_cesm[scenario]   = open_TX1yr('CESM2',   path_to_tasmax, scenario, period, cesm_sim='cmip6')

TX1y_years = {}
for scenario in time_period:
    temp       = np.zeros_like(TX1y_analysis_canesm[scenario].values)
    temp[:, :] = TX1y_analysis_canesm[scenario].year.values[None, :]
    TX1y_years[scenario] = temp.flatten()


# Normalize TX1y data relative to the baseline mean
baseline_mean_canesm = TX1y_baseline_canesm.mean()
baseline_mean_cesm   = TX1y_baseline_cesm.mean()
_, TX1y_normalized_canesm = normalize_TX1y_by_climatology(TX1y_analysis_canesm, baseline_mean_canesm)
_, TX1y_normalized_cesm   = normalize_TX1y_by_climatology(TX1y_analysis_cesm, baseline_mean_cesm)


# Compute block maxima for baseline data
_, TX1y_baseline_block_canesm, _ = block_max(TX1y_baseline_canesm.values.flatten(), blocklength, TX1y_baseline_canesm.year.values)
_, TX1y_baseline_block_cesm, _   = block_max(TX1y_baseline_cesm.values.flatten(),   blocklength, TX1y_baseline_cesm.year.values)


# Compute block maxima for each scenario
TX1y_block_canesm = {}
TX1y_block_cesm   = {}
TX1y_block_years  = {}
for scen in time_period:
    temp_canesm = block_max(TX1y_normalized_canesm[scen].values.flatten(), blocklength, TX1y_years[scen].flatten())
    temp_cesm   = block_max(TX1y_normalized_cesm[scen].values.flatten(),   blocklength, TX1y_years[scen].flatten())

    TX1y_block_canesm[scen] = temp_canesm[1]
    TX1y_block_cesm[scen]   = temp_cesm[1]
    TX1y_block_years[scen]  = temp_canesm[2]

# Combine all normalized data across scenarios for Bayesian fitting
data_yearly_canesm = np.concatenate([TX1y_normalized_canesm[scen].values.flatten() for scen in time_period])
data_yearly_cesm   = np.concatenate([TX1y_normalized_cesm[scen].values.flatten() for scen in time_period])
data_block_canesm  = np.concatenate([TX1y_block_canesm[scen] for scen in time_period])
data_block_cesm    = np.concatenate([TX1y_block_cesm[scen] for scen in time_period])

years_yearly = np.concatenate([TX1y_years[scen] for scen in time_period])
years_block  = np.concatenate([TX1y_block_years[scen] for scen in time_period])

data_yearly_canesm_labels = np.concatenate([np.full_like(TX1y_normalized_canesm[scen].values.flatten(), i, dtype=int) for i, scen in enumerate(time_period)])
data_yearly_cesm_labels   = np.concatenate([np.full_like(TX1y_normalized_cesm[scen].values.flatten(), i, dtype=int) for i, scen in enumerate(time_period)])
data_block_canesm_labels  = np.concatenate([np.full_like(TX1y_block_canesm[scen], i, dtype=int) for i, scen in enumerate(time_period)])
data_block_cesm_labels    = np.concatenate([np.full_like(TX1y_block_cesm[scen], i, dtype=int) for i, scen in enumerate(time_period)])

print(data_yearly_cesm_labels)

# Define colors for each time period
colors_block_canesm  = [color_period[label] for label in data_block_canesm_labels]
colors_yearly_canesm = [color_period[label] for label in data_yearly_canesm_labels]
colors_block_cesm    = [color_period[label] for label in data_block_cesm_labels]
colors_yearly_cesm   = [color_period[label] for label in data_yearly_cesm_labels]

#plotting TX1yr time series 
fig,ax = plt.subplots(figsize=(10,5), tight_layout=True)
offset = -5
for i in range(0, len(time_period)):

    ax.plot(TX1y_analysis_canesm[time_period[i]].year, TX1y_analysis_canesm[time_period[i]].mean(dim='member_id'), color=color_period[i], label=time_period[i])
    ax.fill_between(TX1y_analysis_canesm[time_period[i]].year, TX1y_analysis_canesm[time_period[i]].quantile(0.05, dim='member_id'), TX1y_analysis_canesm[time_period[i]].quantile(0.95, dim='member_id'), color=color_period[i], alpha=0.2)

    ax.plot(TX1y_analysis_canesm[time_period[i]].year, TX1y_normalized_canesm[time_period[i]].mean(dim='member_id') + offset, color=color_period[i], linestyle='--')
    ax.fill_between(TX1y_analysis_canesm[time_period[i]].year, TX1y_normalized_canesm[time_period[i]].quantile(0.05, dim='member_id') + offset, TX1y_normalized_canesm[time_period[i]].quantile(0.95, dim='member_id') + offset, color=color_period[i], alpha=0.2)

ax.set_title('CanESM5 TX1y Time Series')

ax.set_ylabel('Temperature [C]')
ax.set_xlabel('Year')

ax.legend()

fig.savefig(path_to_plots+'TX1yr_historical_CanESM_LE.png', dpi=300)


#plotting TX1yr time series 
fig,ax = plt.subplots(figsize=(10,5), tight_layout=True)
offset = -5
for i in range(0, len(time_period)):

    ax.plot(TX1y_analysis_cesm[time_period[i]].year, TX1y_analysis_cesm[time_period[i]].mean(dim='member_id'), color=color_period[i], label=time_period[i])
    ax.fill_between(TX1y_analysis_cesm[time_period[i]].year, TX1y_analysis_cesm[time_period[i]].quantile(0.05, dim='member_id'), TX1y_analysis_cesm[time_period[i]].quantile(0.95, dim='member_id'), color=color_period[i], alpha=0.2)

    ax.plot(TX1y_analysis_cesm[time_period[i]].year, TX1y_normalized_cesm[time_period[i]].mean(dim='member_id') + offset, color=color_period[i], linestyle='--')
    ax.fill_between(TX1y_analysis_cesm[time_period[i]].year, TX1y_normalized_cesm[time_period[i]].quantile(0.05, dim='member_id') + offset, TX1y_normalized_cesm[time_period[i]].quantile(0.95, dim='member_id') + offset, color=color_period[i], alpha=0.2)

ax.set_title('CESM TX1y Time Series')

ax.set_ylabel('Temperature [C]')
ax.set_xlabel('Year')

ax.legend()

fig.savefig(path_to_plots+'TX1yr_historical_CESM_LE.png', dpi=300)

# Fit Bayesian GEV model to yearly data
print("Fitting Bayesian model (yearly)...")
trace_yearly_canesm = fit_bayesian_gev(data_yearly_canesm, return_level_p=1/100)
trace_yearly_cesm   = fit_bayesian_gev(data_yearly_cesm, return_level_p=1/100)

# Fit Bayesian GEV model to block maxima data
print("Fitting Bayesian model (block)...")
trace_block_canesm  = fit_bayesian_gev(data_block_canesm, return_level_p=1/100)
trace_block_cesm    = fit_bayesian_gev(data_block_cesm, return_level_p=1/100)

# Extract posterior samples from both models
loc_y_canesm   = trace_yearly_canesm.posterior["loc"].values.flatten()
scale_y_canesm = trace_yearly_canesm.posterior["scale"].values.flatten()
shape_y_canesm = -trace_yearly_canesm.posterior["shape"].values.flatten()  # Flip sign convention

loc_b_canesm   = trace_block_canesm.posterior["loc"].values.flatten()
scale_b_canesm = trace_block_canesm.posterior["scale"].values.flatten()
shape_b_canesm = -trace_block_canesm.posterior["shape"].values.flatten()


loc_y_cesm   = trace_yearly_cesm.posterior["loc"].values.flatten()
scale_y_cesm = trace_yearly_cesm.posterior["scale"].values.flatten()
shape_y_cesm = -trace_yearly_cesm.posterior["shape"].values.flatten()  # Flip sign convention

loc_b_cesm   = trace_block_cesm.posterior["loc"].values.flatten()
scale_b_cesm = trace_block_cesm.posterior["scale"].values.flatten()
shape_b_cesm = -trace_block_cesm.posterior["shape"].values.flatten()


# Compute mean parameter estimates for each model
loc_mean_y_canesm, scale_mean_y_canesm, shape_mean_y_canesm = loc_y_canesm.mean(), scale_y_canesm.mean(), shape_y_canesm.mean()
loc_mean_b_canesm, scale_mean_b_canesm, shape_mean_b_canesm = loc_b_canesm.mean(), scale_b_canesm.mean(), shape_b_canesm.mean()

loc_mean_y_cesm, scale_mean_y_cesm, shape_mean_y_cesm = loc_y_cesm.mean(), scale_y_cesm.mean(), shape_y_cesm.mean()
loc_mean_b_cesm, scale_mean_b_cesm, shape_mean_b_cesm = loc_b_cesm.mean(), scale_b_cesm.mean(), shape_b_cesm.mean()


print("Generating return period plots...")

# PDF comparison plot for the baseline block maxima
T_range = np.arange(15, 50, 0.1)  # Temperature support for PDF

fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
ax.hist(TX1y_baseline_block_canesm, bins=30, density=True, alpha=0.5, color='blue', label='Baseline')
ax.plot(T_range, gev.pdf(T_range, shape_mean_b_canesm, loc_mean_b_canesm, scale_mean_b_canesm), linestyle='-.', label='Fit Bayesian')
ax.set_xlim(loc_mean_b_canesm-6, loc_mean_b_canesm+6)
ax.set_title(f'PDF Fit for Baseline Block Maxima')
ax.set_xlabel('TX1yr [C]')
ax.set_ylabel('Density')
ax.legend()
fig.savefig(path_to_plots + 'GEV_block_baseline_CanESM.png', dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
ax.hist(TX1y_baseline_block_cesm, bins=30, density=True, alpha=0.5, color='blue', label='Baseline')
ax.plot(T_range, gev.pdf(T_range, shape_mean_b_cesm, loc_mean_b_cesm, scale_mean_b_cesm), linestyle='-.', label='Fit Bayesian')
ax.set_xlim(loc_mean_b_cesm-6, loc_mean_b_cesm+6)
ax.set_title(f'PDF Fit for Baseline Block Maxima')
ax.set_xlabel('TX1yr [C]')
ax.set_ylabel('Density')
ax.legend()
fig.savefig(path_to_plots + 'GEV_block_baseline_CESM.png', dpi=300)
plt.close(fig)

# Generate return period curves #canesm=cesm in length of years
rp_y = np.arange(1, len(data_yearly_canesm) + 1)   # Annual return periods
rp_b = np.arange(1, len(data_block_canesm) + 1)    # Scaled return periods for blocks

# Inverse survival function (quantile) for each return period
rl_y_canesm = gev.isf(1/(rp_y), shape_mean_y_canesm, loc_mean_y_canesm, scale_mean_y_canesm)
rl_b_canesm = gev.isf(1/(rp_b), shape_mean_b_canesm, loc_mean_b_canesm, scale_mean_b_canesm)

rl_y_cesm = gev.isf(1/(rp_y), shape_mean_y_cesm, loc_mean_y_cesm, scale_mean_y_cesm)
rl_b_cesm = gev.isf(1/(rp_b), shape_mean_b_cesm, loc_mean_b_cesm, scale_mean_b_cesm)



## Sample from the posterior for uncertainty estimation
n_samples        = 1000  # Number of samples to draw
sample_indices_y_canesm = np.random.choice(len(loc_y_canesm), size=n_samples, replace=False)
sample_indices_b_canesm = np.random.choice(len(loc_b_canesm), size=n_samples, replace=False)

sample_indices_y_cesm   = np.random.choice(len(loc_y_cesm), size=n_samples, replace=False)
sample_indices_b_cesm   = np.random.choice(len(loc_b_cesm), size=n_samples, replace=False)

# Storage for return values
rl_samples_y_canesm = np.zeros((n_samples, len(rp_y)))
rl_samples_b_canesm = np.zeros((n_samples, len(rp_b)))

rl_samples_y_cesm   = np.zeros((n_samples, len(rp_y)))
rl_samples_b_cesm   = np.zeros((n_samples, len(rp_b)))

# Loop through samples and calculate return values
for i in range(n_samples):

    idx_y_canesm = sample_indices_y_canesm[i]
    idx_b_canesm = sample_indices_b_canesm[i]

    idx_y_cesm   = sample_indices_y_cesm[i]
    idx_b_cesm   = sample_indices_b_cesm[i]

    rl_samples_y_canesm[i] = gev.isf(1/(rp_y), c=shape_y_canesm[idx_y_canesm], loc=loc_y_canesm[idx_y_canesm], scale=scale_y_canesm[idx_y_canesm])
    rl_samples_b_canesm[i] = gev.isf(1/(rp_b), c=shape_b_canesm[idx_b_canesm], loc=loc_b_canesm[idx_b_canesm], scale=scale_b_canesm[idx_b_canesm])

    rl_samples_y_cesm[i]   = gev.isf(1/(rp_y), c=shape_y_cesm[idx_y_cesm], loc=loc_y_cesm[idx_y_cesm], scale=scale_y_cesm[idx_y_cesm])
    rl_samples_b_cesm[i]   = gev.isf(1/(rp_b), c=shape_b_cesm[idx_b_cesm], loc=loc_b_cesm[idx_b_cesm], scale=scale_b_cesm[idx_b_cesm])

lower_bound_y_canesm  = np.percentile(rl_samples_y_canesm, 2.5, axis=0)
median_curve_y_canesm = np.percentile(rl_samples_y_canesm, 50, axis=0)
upper_bound_y_canesm  = np.percentile(rl_samples_y_canesm, 97.5, axis=0)

lower_bound_b_canesm  = np.percentile(rl_samples_b_canesm, 2.5, axis=0)
median_curve_b_canesm = np.percentile(rl_samples_b_canesm, 50, axis=0)
upper_bound_b_canesm  = np.percentile(rl_samples_b_canesm, 97.5, axis=0)


lower_bound_y_cesm  = np.percentile(rl_samples_y_cesm, 2.5, axis=0)
median_curve_y_cesm = np.percentile(rl_samples_y_cesm, 50, axis=0)
upper_bound_y_cesm  = np.percentile(rl_samples_y_cesm, 97.5, axis=0)

lower_bound_b_cesm  = np.percentile(rl_samples_b_cesm, 2.5, axis=0)
median_curve_b_cesm = np.percentile(rl_samples_b_cesm, 50, axis=0)
upper_bound_b_cesm  = np.percentile(rl_samples_b_cesm, 97.5, axis=0)

rl_empirical_y_canesm, rp_empirical_y_canesm, sorted_colors_canesm = calculate_empirical_return_period(data_yearly_canesm, colors_yearly_canesm)
rl_empirical_b_canesm, rp_empirical_b_canesm, sorted_colors_canesm = calculate_empirical_return_period(data_block_canesm, colors_block_canesm)

rl_empirical_y_cesm, rp_empirical_y_cesm, sorted_colors_cesm = calculate_empirical_return_period(data_yearly_cesm, colors_yearly_cesm)
rl_empirical_b_cesm, rp_empirical_b_cesm, sorted_colors_cesm = calculate_empirical_return_period(data_block_cesm, colors_block_cesm)

# Calculate empirical return periods for block maxima
rp_empirical_b_per_anum_canesm = calculated_yearly_return_period_from_block(rp_empirical_b_canesm, blocklength)
rp_empirical_b_per_anum_cesm   = calculated_yearly_return_period_from_block(rp_empirical_b_cesm,   blocklength)

rp_b_per_anum           = calculated_yearly_return_period_from_block(rp_b, blocklength)

# Plot return levels vs return period for both fits
fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
ax.scatter(rl_empirical_y_canesm, rp_empirical_y_canesm,          alpha=0.4, s=5, color='blue', label='Empirical Yearly Block')
ax.scatter(rl_empirical_b_canesm, rp_empirical_b_per_anum_canesm, alpha=0.4, s=5, color='red',  label='Empirical Decadal Block')

ax.plot(rl_y_canesm, rp_y, label='Yearly Block', color='C0')
ax.fill_betweenx(rp_y, lower_bound_y_canesm, upper_bound_y_canesm, alpha=0.3, color='C0')

ax.plot(rl_b_canesm, rp_b_per_anum, label='Decadal Block', color='C1')
ax.fill_betweenx(rp_b_per_anum, lower_bound_b_canesm, upper_bound_b_canesm, alpha=0.3, color='C1')

ax.set_xlim([loc_mean_b_canesm, np.max(data_yearly_canesm)])
ax.set_ylim([1, len(data_yearly_canesm)])        # Set y-axis limits

ax.grid(True)

ax.set_yscale('log')          # Log scale for return period
ax.invert_yaxis()             # Invert axis so high return period is at bottom
ax.set_xlabel('TX1yr [C]')
ax.set_ylabel('Return Period [years]')
ax.set_title('Return Period Curves')
ax.legend()
fig.savefig(path_to_plots + 'GEV_return_periods_CanESM5.png', dpi=300)
plt.close(fig)


# Plot return levels vs return period for both fits
fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
ax.scatter(rl_empirical_y_cesm, rp_empirical_y_cesm,          alpha=0.4, s=5, color='blue', label='Empirical Yearly Block')
ax.scatter(rl_empirical_b_cesm, rp_empirical_b_per_anum_cesm, alpha=0.4, s=5, color='red',  label='Empirical Decadal Block')

ax.plot(rl_y_cesm, rp_y, label='Yearly Block', color='C0')
ax.fill_betweenx(rp_y, lower_bound_y_cesm, upper_bound_y_cesm, alpha=0.3, color='C0')

ax.plot(rl_b_cesm, rp_b_per_anum, label='Decadal Block', color='C1')
ax.fill_betweenx(rp_b_per_anum, lower_bound_b_cesm, upper_bound_b_cesm, alpha=0.3, color='C1')

ax.set_xlim([loc_mean_b_cesm, np.max(data_yearly_cesm)])
ax.set_ylim([1, len(data_yearly_cesm)])        # Set y-axis limits

ax.grid(True)

ax.set_yscale('log')          # Log scale for return period
ax.invert_yaxis()             # Invert axis so high return period is at bottom
ax.set_xlabel('TX1yr [C]')
ax.set_ylabel('Return Period [years]')
ax.set_title('Return Period Curves')
ax.legend()
fig.savefig(path_to_plots + 'GEV_return_periods_CESM2.png', dpi=300)
plt.close(fig)




# Plot return levels vs return period for both fits
fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
ax.scatter(rl_empirical_y_cesm, rp_empirical_y_cesm,          alpha=0.4, s=5, c=colors_yearly_cesm, label='Empirical Yearly Block')

# ax.scatter(rl_empirical_b_cesm, rp_empirical_b_per_anum_cesm, alpha=0.4, s=5, color='red',  label='Empirical Decadal Block')

ax.plot(rl_y_cesm, rp_y, label='Yearly Block', color='C0')
ax.fill_betweenx(rp_y, lower_bound_y_cesm, upper_bound_y_cesm, alpha=0.3, color='C0')

# ax.plot(rl_b_cesm, rp_b_per_anum, label='Decadal Block', color='C1')
# ax.fill_betweenx(rp_b_per_anum, lower_bound_b_cesm, upper_bound_b_cesm, alpha=0.3, color='C1')

ax.set_xlim([loc_mean_b_cesm, np.max(data_yearly_cesm)])
ax.set_ylim([1, len(data_yearly_cesm)])        # Set y-axis limits

ax.grid(True)

ax.set_yscale('log')          # Log scale for return period
ax.invert_yaxis()             # Invert axis so high return period is at bottom
ax.set_xlabel('TX1yr [C]')
ax.set_ylabel('Return Period [years]')
ax.set_title('Return Period Curves')
ax.legend()
fig.savefig(path_to_plots + 'GEV_return_periods_CESM2_colored.png', dpi=300)
plt.close(fig)

print("Done.")
