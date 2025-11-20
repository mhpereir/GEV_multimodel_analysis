
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))  # Add src/ to the Python path

import os
import numpy as np
import matplotlib.pyplot as plt
import arviz as az
from scipy.stats import genextreme as gev

from src.config import (
    time_period, color_period, baseline_years,
    analysis_historical_years, analysis_projection_years,
    path_to_tasmax, path_to_plots
)
from src.io import open_TX1yr
from src.preprocessing import (
    block_max, normalize_TX1y_by_climatology,
    calculate_empirical_return_period, calculated_yearly_return_period_from_block
)
from src.modeling import fit_bayesian_gev

#override some config file variables:time_period = ['historical', 'ssp370'] # , 
# time_range  = ['18500101-20141231', '20150101-21001231']
# color_period = ['green', 'orange']

# cmap   = {0: 'green', 1: 'orange'}



# Define project settings
simulations = {
    "CanESM5": {},
    # "CESM2": {"proj": "cmip6"},
    "MIROC6": {"proj": "cmip6"},
    "MPI_ESM": {"proj": "cmip6"},
}

blocklength = 10
output_dir = path_to_plots + "gev_stationary_bayesian_blocks_scalable/"
os.makedirs(output_dir, exist_ok=True)


# gev params
loc_m_params_y   = {}
scale_m_params_y = {}
shape_m_params_y = {}

loc_m_params_b   = {}
scale_m_params_b = {}
shape_m_params_b = {}



# Loop through simulations
for sim, kwargs in simulations.items():
    print(f"--- Processing {sim} ---")

    # Load baseline data
    TX1y_baseline = open_TX1yr(sim, path_to_tasmax, "historical", baseline_years, **kwargs)

    # Load full TX1y data for all scenarios
    TX1y_analysis = {}
    for scenario in time_period:
        period = analysis_historical_years if scenario == "historical" else analysis_projection_years
        TX1y_analysis[scenario] = open_TX1yr(sim, path_to_tasmax, scenario, period, **kwargs)

    # Normalize data
    baseline_mean = TX1y_baseline.mean()
    _, TX1y_normalized = normalize_TX1y_by_climatology(TX1y_analysis, baseline_mean)

    # Organize years for block grouping
    TX1y_years = {
        scenario: np.broadcast_to(
            TX1y_analysis[scenario].year.values[None, :], TX1y_analysis[scenario].shape).flatten()
        for scenario in time_period
    }

    # Block maxima for baseline and scenarios
    _, TX1y_baseline_block, _ = block_max(
        TX1y_baseline.values.flatten(), blocklength, TX1y_baseline.year.values
    )

    TX1y_block = {}
    TX1y_block_years = {}
    for scen in time_period:
        _, TX1y_block[scen], TX1y_block_years[scen] = block_max(
            TX1y_normalized[scen].values.flatten(),
            blocklength,
            TX1y_years[scen].flatten()
        )

   # Combine all normalized data across scenarios for Bayesian fitting
    data_yearly = np.concatenate([TX1y_normalized[scen].values.flatten() for scen in time_period])
    data_block  = np.concatenate([TX1y_block[scen] for scen in time_period])
    
    years_yearly = np.concatenate([TX1y_years[scen] for scen in time_period])
    years_block  = np.concatenate([TX1y_block_years[scen] for scen in time_period])

    # Create colors for plotting
    data_yearly_labels = np.concatenate([np.full_like(TX1y_normalized[scen].values.flatten(), i, dtype=int) for i, scen in enumerate(time_period)])
    data_block_labels  = np.concatenate([np.full_like(TX1y_block[scen], i, dtype=int) for i, scen in enumerate(time_period)])

    colors_yearly = [color_period[label] for label in data_yearly_labels]
    colors_block  = [color_period[label] for label in data_block_labels]

    print("Fitting Bayesian model...")
    trace_yearly = fit_bayesian_gev(data_yearly, return_level_p=1/100)
    trace_block  = fit_bayesian_gev(data_block, return_level_p=1/100)

    # Extract posterior means
    loc_y   = trace_yearly.posterior["loc"].values.flatten()
    scale_y = trace_yearly.posterior["scale"].values.flatten()
    shape_y = -trace_yearly.posterior["shape"].values.flatten()

    loc_b   = trace_block.posterior["loc"].values.flatten()
    scale_b = trace_block.posterior["scale"].values.flatten()
    shape_b = -trace_block.posterior["shape"].values.flatten()

    loc_mean_y, scale_mean_y, shape_mean_y = loc_y.mean(), scale_y.mean(), shape_y.mean()
    loc_mean_b, scale_mean_b, shape_mean_b = loc_b.mean(), scale_b.mean(), shape_b.mean()

    # Generate return period curves #canesm=cesm in length of years
    rp_y = np.arange(1, len(data_yearly) + 1)   # Annual return periods
    rp_b = np.arange(1, len(data_block) + 1)    # Scaled return periods for blocks

    rl_y = gev.isf(1/(rp_y), shape_mean_y, loc_mean_y, scale_mean_y)
    rl_b = gev.isf(1/(rp_b), shape_mean_b, loc_mean_b, scale_mean_b)

    ## Sample from the posterior for uncertainty estimation
    n_samples        = 1000  # Number of samples to draw
    sample_indices_y = np.random.choice(len(loc_y), size=n_samples, replace=False)
    sample_indices_b = np.random.choice(len(loc_b), size=n_samples, replace=False)

    rl_samples_y = np.zeros((n_samples, len(rp_y)))
    rl_samples_b = np.zeros((n_samples, len(rp_b)))

    # Loop through samples and calculate return values
    for i in range(n_samples):

        idx_y = sample_indices_y[i]
        idx_b = sample_indices_b[i]

        rl_samples_y[i] = gev.isf(1/(rp_y), c=shape_y[idx_y], loc=loc_y[idx_y], scale=scale_y[idx_y])
        rl_samples_b[i] = gev.isf(1/(rp_b), c=shape_b[idx_b], loc=loc_b[idx_b], scale=scale_b[idx_b])

    lower_bound_y  = np.percentile(rl_samples_y, 2.5, axis=0)
    median_curve_y = np.percentile(rl_samples_y, 50, axis=0)
    upper_bound_y  = np.percentile(rl_samples_y, 97.5, axis=0)

    lower_bound_b  = np.percentile(rl_samples_b, 2.5, axis=0)
    median_curve_b = np.percentile(rl_samples_b, 50, axis=0)
    upper_bound_b  = np.percentile(rl_samples_b, 97.5, axis=0)

    rl_empirical_y, rp_empirical_y, sorted_colors_y = calculate_empirical_return_period(data_yearly, colors_yearly)
    rl_empirical_b, rp_empirical_b, sorted_colors_b = calculate_empirical_return_period(data_block, colors_block)

    # Calculate empirical return periods for block maxima
    rp_empirical_b_per_anum = calculated_yearly_return_period_from_block(rp_empirical_b, blocklength)
    rp_b_per_anum           = calculated_yearly_return_period_from_block(rp_b, blocklength)



    # Plotting

    # TX1yr time series
    fig,ax = plt.subplots(figsize=(10,5), tight_layout=True)
    offset = -8
    for i in range(0, len(time_period)):
        ax.plot(TX1y_analysis[time_period[i]].year, TX1y_analysis[time_period[i]].mean(dim='member_id'), color=color_period[i], label=time_period[i])
        ax.fill_between(TX1y_analysis[time_period[i]].year, TX1y_analysis[time_period[i]].quantile(0.05, dim='member_id'), TX1y_analysis[time_period[i]].quantile(0.95, dim='member_id'), color=color_period[i], alpha=0.2)

        ax.plot(TX1y_analysis[time_period[i]].year, TX1y_normalized[time_period[i]].mean(dim='member_id') + offset, color=color_period[i], linestyle='--')
        ax.fill_between(TX1y_analysis[time_period[i]].year, TX1y_normalized[time_period[i]].quantile(0.05, dim='member_id') + offset, TX1y_normalized[time_period[i]].quantile(0.95, dim='member_id') + offset, color=color_period[i], alpha=0.2)

    ax.set_title(f'{sim} TX1y Time Series')

    ax.set_ylabel('Temperature [C]')
    ax.set_xlabel('Year')

    ax.legend()

    fig.savefig(f"{output_dir}TX1yr_historical_{sim}_LE.png", dpi=300)
    plt.close(fig)

    # PDF plot
    T_range = np.arange(15, 50, 0.1)
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    ax.hist(TX1y_baseline_block, bins=30, density=True, alpha=0.5, color='blue', label='Baseline')
    ax.plot(T_range, gev.pdf(T_range, shape_mean_b, loc_mean_b, scale_mean_b),
            linestyle='-.', label='Fit Bayesian')
    ax.set_xlim(loc_mean_b - 6, loc_mean_b + 6)
    ax.set_title(f'{sim} Baseline Block Maxima')
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Density')
    ax.legend()
    fig.savefig(f"{output_dir}GEV_block_baseline_{sim}.png", dpi=300)
    plt.close(fig)


    # Return period plot

    # Plot return levels vs return period for both fits
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    ax.scatter(rl_empirical_y, rp_empirical_y,          alpha=0.4, s=5, color='blue', label='Empirical Yearly Block')
    ax.scatter(rl_empirical_b, rp_empirical_b_per_anum, alpha=0.4, s=5, color='red',  label='Empirical Decadal Block')

    ax.plot(rl_y, rp_y, label='Yearly Block', color='C0')
    ax.fill_betweenx(rp_y, lower_bound_y, upper_bound_y, alpha=0.3, color='C0')

    ax.plot(rl_b, rp_b_per_anum, label='Decadal Block', color='C1')
    ax.fill_betweenx(rp_b_per_anum, lower_bound_b, upper_bound_b, alpha=0.3, color='C1')

    ax.set_xlim([loc_mean_b, np.max(data_yearly)])
    ax.set_ylim([1, len(data_yearly)])        # Set y-axis limits

    ax.grid(True)

    ax.set_title(f'{sim} Return Period Curves')
    ax.set_yscale('log')          # Log scale for return period
    ax.invert_yaxis()             # Invert axis so high return period is at bottom
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Return Period [years]')
    ax.set_title('Return Period Curves')
    ax.legend()
    fig.savefig(f"{output_dir}GEV_return_periods_{sim}.png", dpi=300)
    plt.close(fig)

    # Plot return levels vs return period for both fits
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    ax.scatter(rl_empirical_y, rp_empirical_y,          alpha=0.4, s=5, color=sorted_colors_y, label='Empirical Yearly Block')

    ax.plot(rl_y, rp_y, label='Yearly Block', color='C0')
    ax.fill_betweenx(rp_y, lower_bound_y, upper_bound_y, alpha=0.3, color='C0')

    ax.set_xlim([loc_mean_b, np.max(data_yearly)])
    ax.set_ylim([1, len(data_yearly)])        # Set y-axis limits

    ax.grid(True)

    ax.set_title(f'{sim} Return Period Curves')
    ax.set_yscale('log')          # Log scale for return period
    ax.invert_yaxis()             # Invert axis so high return period is at bottom
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Return Period [years]')
    ax.set_title('Return Period Curves')
    ax.legend()
    fig.savefig(f"{output_dir}GEV_return_periods_{sim}_colored.png", dpi=300)
    plt.close(fig)


print("Done.")
