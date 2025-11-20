# gev_stationary_bayesian_blocks_timebins_scalable.py

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import os
import numpy as np
import matplotlib.pyplot as plt
import concurrent.futures
from scipy.stats import genextreme as gev

from src.config import (
    time_period, color_period, cmap,
    baseline_years, analysis_historical_years, analysis_projection_years,
    path_to_tasmax, path_to_plots
)
from src.io import open_TX1yr
from src.preprocessing import (
    block_max, normalize_TX1y_by_climatology,
    calculate_empirical_return_period, calculated_yearly_return_period_from_block
)
from src.modeling import fit_bayesian_gev_for_bin

blocklength = 1
simulations = {
    "CanESM5": {},
    "CESM2": {"proj": "cmip6"}
}

output_dir = path_to_plots + "gev_stationary_bayesian_blocks_timebins/"
os.makedirs(output_dir, exist_ok=True)

for sim, kwargs in simulations.items():
    print(f"--- Processing {sim} ---")

    TX1y_baseline = open_TX1yr(sim, path_to_tasmax, "historical", baseline_years, **kwargs)

    TX1y_analysis = {}
    for scenario in time_period:
        period = analysis_historical_years if scenario == "historical" else analysis_projection_years
        TX1y_analysis[scenario] = open_TX1yr(sim, path_to_tasmax, scenario, period, **kwargs)

    baseline_mean = TX1y_baseline.mean()
    _, TX1y_normalized = normalize_TX1y_by_climatology(TX1y_analysis, baseline_mean)

    TX1y_years = {
        scenario: np.broadcast_to(
            TX1y_analysis[scenario].year.values[None, :], TX1y_analysis[scenario].shape
        ).flatten()
        for scenario in time_period
    }

    futures = []
    max_workers = 18
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for scen in time_period:
            print(f"Fitting GEV for {scen}...")
            n_samples_per_bin = 10
            n_bins = TX1y_normalized[scen].values.shape[1] // n_samples_per_bin

            for i in range(n_bins):
                data_yearly_bin = TX1y_normalized[scen].values[:, i*n_samples_per_bin:(i+1)*n_samples_per_bin].flatten()
                year_effective = TX1y_years[scen][i*n_samples_per_bin:(i+1)*n_samples_per_bin].mean()
                futures.append(
                    executor.submit(fit_bayesian_gev_for_bin, scen, year_effective, data_yearly_bin)
                )

        print('Waiting for GEV fits to complete...')
        gev_traces = {key: result for key, result in (f.result() for f in concurrent.futures.as_completed(futures))}

    yearly_loc_samples = []
    yearly_scale_samples = []
    yearly_shape_samples = []
    yearly_years = []

    for key, trace in gev_traces.items():
        scen_, year = key.split("-")
        yearly_years.append(float(year))
        yearly_loc_samples.append(trace["yearly"].posterior["loc"].values.flatten())
        yearly_scale_samples.append(trace["yearly"].posterior["scale"].values.flatten())
        yearly_shape_samples.append(-trace["yearly"].posterior["shape"].values.flatten())

    yearly_loc_samples = np.array(yearly_loc_samples)
    yearly_scale_samples = np.array(yearly_scale_samples)
    yearly_shape_samples = np.array(yearly_shape_samples)
    yearly_years = np.array(yearly_years)

    sort_idx = np.argsort(yearly_years)
    yearly_years = yearly_years[sort_idx]
    yearly_loc_samples = yearly_loc_samples[sort_idx]
    yearly_scale_samples = yearly_scale_samples[sort_idx]
    yearly_shape_samples = yearly_shape_samples[sort_idx]

    yearly_loc_means = yearly_loc_samples.mean(axis=1)
    yearly_scale_means = yearly_scale_samples.mean(axis=1)
    yearly_shape_means = yearly_shape_samples.mean(axis=1)

    print("Generating parameter histograms...")
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True, ncols=3)
    ax[0].hist(yearly_loc_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue')
    ax[0].set_title('Location')
    ax[1].hist(yearly_scale_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue')
    ax[1].set_title('Scale')
    ax[2].hist(yearly_shape_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue')
    ax[2].set_title('Shape')
    fig.savefig(f"{output_dir}GEV_parameters_hist_{sim}.png", dpi=300)
    plt.close(fig)

    print("Generating PDF overlay plot...")
    T_range = np.arange(15, 50, 0.1)
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    for i in range(len(yearly_loc_means)):
        pdf = gev.pdf(T_range, c=yearly_shape_means[i], loc=yearly_loc_means[i], scale=yearly_scale_means[i])
        ax.plot(T_range, pdf, alpha=0.3, color='blue')
    ax.set_xlim(290 - 273.15, 305 - 273.15)
    ax.set_title(f'{sim} GEV PDFs Across Time Bins')
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Density')
    fig.savefig(f"{output_dir}GEV_pdf_overlay_{sim}.png", dpi=300)
    plt.close(fig)

    print("Generating summary line plots...")
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True, ncols=3)
    for i, param in enumerate([yearly_loc_means, yearly_scale_means, yearly_shape_means]):
        ax[i].plot(yearly_years, param, marker='o', linestyle='-')
        ax[i].set_title(['Location', 'Scale', 'Shape'][i])
        ax[i].set_xlabel('Year')
        ax[i].set_ylabel('Value')
    fig.savefig(f"{output_dir}GEV_parameters_lineplot_{sim}.png", dpi=300)
    plt.close(fig)

    print("Generating return level plots...")
    rp = np.arange(1, 500)
    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    for i in range(len(yearly_years)):
        rl = gev.isf(1 / rp, c=yearly_shape_means[i], loc=yearly_loc_means[i], scale=yearly_scale_means[i])
        ax.plot(rl, rp, alpha=0.2, label=f"{int(yearly_years[i])}", color='blue')
    ax.set_yscale('log')
    ax.invert_yaxis()
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Return Period [years]')
    ax.set_title(f'{sim} Return Period Curves')
    fig.savefig(f"{output_dir}GEV_return_periods_{sim}.png", dpi=300)
    plt.close(fig)

print("Done.")