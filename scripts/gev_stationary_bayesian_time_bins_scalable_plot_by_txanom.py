import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))  # Add src/ to the Python path

# Import project configuration and modules
from src.config import (
    time_period, color_period, baseline_years, analysis_historical_years,
    analysis_projection_years, path_to_tasmax, path_to_plots
)
from src.io import open_TX1yr
from src.preprocessing import block_max, normalize_TX1y_by_climatology, calculate_empirical_return_period
from src.modeling import fit_bayesian_gev_for_bin

import concurrent.futures
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cmap
from matplotlib.collections import LineCollection
import arviz as az
from scipy.stats import genextreme as gev

from scipy.stats import linregress

import os

base_font = 16
plt.rcParams.update({
    'font.size': base_font,
    'axes.labelsize': base_font,
    'axes.titlesize': base_font + 2,
    'xtick.labelsize': base_font - 2,
    'ytick.labelsize': base_font - 2,
    'legend.fontsize': base_font - 3,
    'figure.titlesize': base_font + 4
})

#override some config file variables:
# time_period = ['historical', 'ssp370'] # , 
# time_range  = ['18500101-20141231', '20150101-21001231']
# color_period = ['green', 'orange']

# cmap   = {0: 'green', 1: 'orange'}


# Define project settings
simulations = {
    "CanESM5": {},
    # "CESM2": {"proj": "cmip6"},
    # "MIROC6": {"proj": "cmip6"},
    # "MPI_ESM": {"proj": "cmip6"},
}


blocklength = 1
output_dir = path_to_plots + "gev_stationary_bayesian_time_bins_scalable_plot_by_txanom/"
os.makedirs(output_dir, exist_ok=True)
print("Loading and processing data...")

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

    
    # split time series into time bins; fit GEV to each time bin
    # Create a dictionary to store the fitted GEV parameters for each time bin

    futures = []
    TX_anom_timebin = {}
    max_workers=18
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        
        for scen in time_period:
            print(f"Fitting GEV for {scen}...")
            # Pre-slice data (these are now numpy arrays, not large shared memory)
            n_samples_per_bin = 10
            n_bins            = TX1y_normalized[scen].values.shape[1] // n_samples_per_bin

            for i in range(n_bins):
            # Pre-slice data (these are now numpy arrays, not large shared memory)
                data_yearly_bin = TX1y_normalized[scen].values[:,i*n_samples_per_bin:(i+1)*n_samples_per_bin]
                data_yearly_bin = data_yearly_bin.flatten()

                TX_bin_not_normalized = TX1y_analysis[scen].values[:,i*n_samples_per_bin:(i+1)*n_samples_per_bin]
                TX_bin_anomaly = np.mean(TX_bin_not_normalized) - baseline_mean

                year_effective = TX1y_years[scen][i*n_samples_per_bin:(i+1)*n_samples_per_bin].mean()

                TX_anom_timebin[f"{scen}-{year_effective}"] = TX_bin_anomaly

                futures.append(
                    executor.submit(fit_bayesian_gev_for_bin, scen, year_effective, data_yearly_bin)
                )

        print('Waiting for GEV fits to complete...')
        gev_traces = {key: result for key, result in (f.result() for f in concurrent.futures.as_completed(futures))}
        

    yearly_loc_samples = []
    yearly_scale_samples = []
    yearly_shape_samples = []

    timebin_anom = []

    # block_loc_samples = []
    # block_scale_samples = []
    # block_shape_samples = []

    yearly_loc_samples_by_scen = {}
    yearly_scale_samples_by_scen = {}
    yearly_shape_samples_by_scen = {}

    yearly_loc_mean_by_scen = {}
    yearly_scale_mean_by_scen = {}
    yearly_shape_mean_by_scen = {}

    timebin_anom_by_scen = {}

    years_effective_by_scen = {}

    for key, trace in gev_traces.items():
        print(key)
        yearly_loc_samples.append(trace["yearly"].posterior["loc"].values.flatten())
        yearly_scale_samples.append(trace["yearly"].posterior["scale"].values.flatten())
        yearly_shape_samples.append(-trace["yearly"].posterior["shape"].values.flatten())  # Flip sign convention

        timebin_anom.append(TX_anom_timebin[key])

        scen_, yr = str(key).split('-')
        try:
            yearly_loc_samples_by_scen[scen_].append(trace["yearly"].posterior["loc"].values.flatten())
            yearly_scale_samples_by_scen[scen_].append(trace["yearly"].posterior["scale"].values.flatten())
            yearly_shape_samples_by_scen[scen_].append(-trace["yearly"].posterior["shape"].values.flatten())  # Flip sign convention

            yearly_loc_mean_by_scen[scen_].append(trace["yearly"].posterior["loc"].mean().values.flatten())
            yearly_scale_mean_by_scen[scen_].append(trace["yearly"].posterior["scale"].mean().values.flatten())
            yearly_shape_mean_by_scen[scen_].append(-trace["yearly"].posterior["shape"].mean().values.flatten())  # Flip sign convention

            years_effective_by_scen[scen_].append(float(yr))

            timebin_anom_by_scen[scen_].append(float(TX_anom_timebin[key]))

        except:
            yearly_loc_samples_by_scen[scen_]   = [trace["yearly"].posterior["loc"].values.flatten()]
            yearly_scale_samples_by_scen[scen_] = [trace["yearly"].posterior["scale"].values.flatten()]
            yearly_shape_samples_by_scen[scen_] = [-trace["yearly"].posterior["shape"].values.flatten()]

            yearly_loc_mean_by_scen[scen_]   = [trace["yearly"].posterior["loc"].mean().values.flatten()]
            yearly_scale_mean_by_scen[scen_] = [trace["yearly"].posterior["scale"].mean().values.flatten()]
            yearly_shape_mean_by_scen[scen_] = [-trace["yearly"].posterior["shape"].mean().values.flatten()]

            years_effective_by_scen[scen_]   = [float(yr)]

            timebin_anom_by_scen[scen_]   = [float(TX_anom_timebin[key])]

        
        # block_scale_samples.append(trace["block"].posterior["scale"].values.flatten())
        # block_shape_samples.append(-trace["block"].posterior["shape"].values.flatten())  # Flip sign convention

    # Convert lists to numpy arrays
    yearly_loc_samples   = np.array(yearly_loc_samples)
    yearly_scale_samples = np.array(yearly_scale_samples)
    yearly_shape_samples = np.array(yearly_shape_samples)

    # block_loc_samples   = np.array(block_loc_samples)
    # block_scale_samples = np.array(block_scale_samples)
    # block_shape_samples = np.array(block_shape_samples)

    print(yearly_loc_samples.shape)

    # Compute mean parameter estimates for each time bin
    yearly_loc_means   = yearly_loc_samples.mean(axis=1)
    yearly_scale_means = yearly_scale_samples.mean(axis=1)
    yearly_shape_means = yearly_shape_samples.mean(axis=1)

    timebin_anom = np.array(timebin_anom)

    print('size of yearly_loc', yearly_loc_means.shape)
    print('size of timebin_anom', timebin_anom.shape)

    # block_loc_means   = block_loc_samples.mean(axis=1)
    # block_scale_means = block_scale_samples.mean(axis=1)
    # block_shape_means = block_shape_samples.mean(axis=1)

    fig,ax = plt.subplots(figsize=(10,5), tight_layout=True, ncols=3)
    ax[0].hist(yearly_loc_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue', label='Yearly')
    # ax[0].hist(block_loc_samples.flatten(), bins=30, density=True, alpha=0.5, color='red', label='Block')

    ax[0].set_title('Location Parameter')
    ax[0].set_xlabel('Location [C]')
    ax[0].set_ylabel('Density')
    ax[0].legend()

    ax[1].hist(yearly_scale_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue', label='Yearly')
    # ax[1].hist(block_scale_samples.flatten(), bins=30, density=True, alpha=0.5, color='red', label='Block')

    ax[1].set_title('Scale Parameter')
    ax[1].set_xlabel('Scale [C]')

    ax[2].hist(yearly_shape_samples.flatten(), bins=30, density=True, alpha=0.5, color='blue', label='Yearly')
    # ax[2].hist(block_shape_samples.flatten(), bins=30, density=True, alpha=0.5, color='red', label='Block')
    ax[2].set_title('Shape Parameter')
    ax[2].set_xlabel('Shape')

    fig.savefig(f"{output_dir}GEV_parameters_{sim}.png", dpi=300)
    plt.close(fig)


    bins_loc   = np.linspace( np.min(yearly_loc_samples)-0.1,  np.max(yearly_loc_samples)+0.1, 30)
    bins_scale = np.linspace( np.min(yearly_scale_samples)-0.1,  np.max(yearly_scale_samples)+0.1, 30)
    bins_shape = np.linspace( np.min(yearly_shape_samples)-0.1,  np.max(yearly_shape_samples)+0.1, 30)
    fig,ax = plt.subplots(figsize=(8,5), tight_layout=True, ncols=3)
    for i, scen in enumerate(yearly_loc_samples_by_scen.keys()):
        yearly_loc_samples_temp   = np.array(yearly_loc_samples_by_scen[scen])
        yearly_scale_samples_temp = np.array(yearly_scale_samples_by_scen[scen])
        yearly_shape_samples_temp = np.array(yearly_shape_samples_by_scen[scen])

        c = color_period[time_period.index(scen)]

        h1 = ax[0].hist(yearly_loc_samples_temp.flatten(),   bins=bins_loc,   density=True, edgecolor=c, label=scen, fill=False)
        h2 = ax[1].hist(yearly_scale_samples_temp.flatten(), bins=bins_scale, density=True, edgecolor=c, fill=False)
        h3 = ax[2].hist(yearly_shape_samples_temp.flatten(), bins=bins_shape, density=True, edgecolor=c, fill=False)

        ax[0].vlines(np.mean(yearly_loc_samples_temp.flatten()),   ymin=0, ymax=100, color=c, linestyle='--', linewidth=0.9)
        ax[1].vlines(np.mean(yearly_scale_samples_temp.flatten()), ymin=0, ymax=100, color=c, linestyle='--', linewidth=0.9)
        ax[2].vlines(np.mean(yearly_shape_samples_temp.flatten()), ymin=0, ymax=100, color=c, linestyle='--', linewidth=0.9)
        

    #find max scale of histograms
    
    print(yearly_loc_samples_temp.flatten())
    print(yearly_scale_samples_temp.flatten())
    print(yearly_shape_samples_temp.flatten())
    print(h1[0])
    print(h2[0])
    print(h3[0])

    ax[0].set_title('Location Parameter')
    ax[0].set_xlabel('Location [C]')
    ax[0].set_ylabel('Density')
    ax[0].set_xlim(np.min(yearly_loc_samples), np.max(yearly_loc_samples))
    ax[0].set_ylim(0, np.nanmax(h1[0])*1.2)
    ax[0].legend()

    ax[1].set_title('Scale Parameter')
    ax[1].set_xlabel('Scale [C]')
    ax[1].set_xlim(np.min(yearly_scale_samples), np.max(yearly_scale_samples))
    ax[1].set_ylim(0, np.nanmax(h2[0])*1.2)

    ax[2].set_title('Shape Parameter')
    ax[2].set_xlabel('Shape')
    ax[2].set_xlim(np.min(yearly_shape_samples), np.max(yearly_shape_samples))
    ax[2].set_ylim(0, np.nanmax(h3[0])*1.2)

    fig.savefig(f"{output_dir}GEV_parameters_scen_{sim}.png", dpi=300)
    plt.close(fig)




    fig,ax    = plt.subplots(figsize=(6,10), tight_layout=True, nrows=3, sharex=True)

    x_all     = []

    loc_all   = []
    scale_all = []
    shape_all = []

    for i, scen in enumerate(yearly_loc_mean_by_scen.keys()):

        yrs_arr = np.array(years_effective_by_scen[scen])
        txanom_arr = np.array(timebin_anom_by_scen[scen])

        yearly_loc_mean_temp   = np.array(yearly_loc_mean_by_scen[scen])
        yearly_scale_mean_temp = np.array(yearly_scale_mean_by_scen[scen])
        yearly_shape_mean_temp = -np.array(yearly_shape_mean_by_scen[scen])

        #sort values according to years
        sort_idx = np.argsort(yrs_arr)
        yrs_arr                = yrs_arr[sort_idx]
        txanom_arr             = txanom_arr[sort_idx]
        yearly_loc_mean_temp   = yearly_loc_mean_temp[sort_idx]
        yearly_scale_mean_temp = yearly_scale_mean_temp[sort_idx]
        yearly_shape_mean_temp = yearly_shape_mean_temp[sort_idx]

        x_all.append(txanom_arr)
        loc_all.append(yearly_loc_mean_temp.flatten())
        scale_all.append(yearly_scale_mean_temp.flatten())
        shape_all.append(yearly_shape_mean_temp.flatten())

        c = color_period[time_period.index(scen)]

        ax[0].scatter(txanom_arr, yearly_loc_mean_temp.flatten(),    c=c)#, label=scen)
        # ax[0].fill_between(yrs_arr, np.percentile(yearly_loc_mean_temp.flatten(), 0.05), np.percentile(yearly_loc_mean_temp.flatten(), 0.95), color=color_period[i], alpha=0.2)
        ax[1].scatter(txanom_arr, yearly_scale_mean_temp.flatten(),  c=c)
        # ax[1].fill_between(yrs_arr, np.percentile(yearly_scale_mean_temp.flatten(), 0.05), np.percentile(yearly_scale_mean_temp.flatten(), 0.95), color=color_period[i], alpha=0.2)
        ax[2].scatter(txanom_arr, yearly_shape_mean_temp.flatten(),  c=c)
        # ax[2].fill_between(yrs_arr, np.percentile(yearly_shape_mean_temp.flatten(), 0.05), np.percentile(yearly_shape_mean_temp.flatten(), 0.95), color=color_period[i], alpha=0.2)

        ax[0].hlines(np.mean(yearly_loc_mean_temp.flatten()),   xmin=-15, xmax=15, color=c, linestyle='--', linewidth=0.9)
        ax[1].hlines(np.mean(yearly_scale_mean_temp.flatten()), xmin=-15, xmax=15, color=c, linestyle='--', linewidth=0.9)
        ax[2].hlines(np.mean(yearly_shape_mean_temp.flatten()), xmin=-15, xmax=15, color=c, linestyle='--', linewidth=0.9)
        
    #fit line to data
    x_all   = np.concatenate(x_all).flatten()
    x_range = np.arange(np.min(x_all)-5, np.max(x_all)+5, 0.1)

    loc_all   = np.concatenate(loc_all, axis=0).flatten()
    scale_all = np.concatenate(scale_all, axis=0).flatten()
    shape_all = np.concatenate(shape_all, axis=0).flatten()

    # ax[0].legend(bbox_to_ancho=(1.05,1), fontsize=10)

    slope, intercept, r_value, p_value, std_err = linregress(x_all, loc_all)
    trend_line = intercept + slope * x_range
    ax[0].plot(x_range, trend_line, color='black', linestyle='-', linewidth=2, label=f'trendline\nslope={slope:.4f},\np-val={p_value:.4f}')
    # ax[0].fill_between(x_range, trend_line-2*std_err, trend_line+2*std_err, color='black', alpha=0.2)
    ax[0].legend(loc='lower right', fontsize=10)

    slope, intercept, r_value, p_value, std_err = linregress(x_all, scale_all)
    trend_line = intercept + slope * x_range
    ax[1].plot(x_range, trend_line, color='black', linestyle='-', linewidth=2, label=f'trendline\nslope={slope:.4f},\np-val={p_value:.4f}')
    # ax[1].fill_between(x_range, trend_line-2*std_err, trend_line+2*std_err, color='black', alpha=0.2)
    ax[1].legend(loc='lower right', fontsize=10)

    slope, intercept, r_value, p_value, std_err = linregress(x_all, shape_all)
    trend_line = intercept + slope * x_range
    ax[2].plot(x_range, trend_line, color='black', linestyle='-', linewidth=2, label=f'trendline\nslope={slope:.4f},\np-val={p_value:.4f}')
    # ax[2].fill_between(x_range, trend_line-2*std_err, trend_line+2*std_err, color='black', alpha=0.2)
    ax[2].legend(loc='lower right', fontsize=10)

    xmin = np.min(x_all) - 0.5
    xmax = np.max(x_all) + 0.5
    ax[0].set_ylabel(r'Location Parameter ($\mu$ [°C])') 
    ax[0].set_xlim(xmin, xmax)
    #ax[0].set_ylim(np.min(yearly_loc_samples), np.max(yearly_loc_samples))

    ax[1].set_ylabel(r'Scale Parameter ($\sigma$ [°C])')
    # ax[1].set_ylim(np.min(yearly_scale_samples), np.max(yearly_scale_samples))

    ax[2].set_ylabel(r'Shape Parameter ($\xi$)')
    ax[2].set_xlabel('TX anomaly [°C]')
    # ax[2].set_ylim(np.min(yearly_shape_samples), np.max(yearly_shape_samples))
    
    fig.savefig(f"{output_dir}GEV_parameters_scen_lineplot_{sim}.png", dpi=300)
    plt.close(fig)



    print("Generating return period plots...")

    # PDF comparison plot for the baseline block maxima
    T_range = np.arange(15, 50, 0.1)  # Temperature support for PDF


    print(yearly_shape_means.shape)
    print(yearly_loc_samples.shape)
    print(yearly_scale_means.shape)


    fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
    ax.hist(data_yearly, bins=30, density=True, alpha=0.5, color='blue', label='Baseline')
    for i in range(len(yearly_shape_means)):
        # Plot GEV PDF for each time bin
        shape_mean_y = yearly_shape_means[i]
        loc_mean_y   = yearly_loc_means[i]
        scale_mean_y = yearly_scale_means[i]

        # shape_mean_b = block_shape_means[i]
        # loc_mean_b   = block_loc_means[i]
        # scale_mean_b = block_scale_means[i]

        pdf_y = gev.pdf(T_range, c=shape_mean_y, loc=loc_mean_y, scale=scale_mean_y)
        # pdf_b = gev.pdf(T_range, c=shape_mean_b, loc=loc_mean_b, scale=scale_mean_b)

        ax.plot(T_range, pdf_y, color='blue', alpha=0.5)
        # ax.plot(T_range, pdf_b, color='red', alpha=0.5)

        print(shape_mean_y, loc_mean_y, scale_mean_y)
        # print(shape_mean_b, loc_mean_b, scale_mean_b)
        print("")

    ax.set_xlim(np.min(data_yearly)-1, np.max(data_yearly)+1)
    ax.set_title(f'PDF Fit for Baseline Block Maxima')
    ax.set_xlabel('TX1yr [C]')
    ax.set_ylabel('Density')
    ax.legend()
    fig.savefig(f"{output_dir}GEV_baseline_{sim}.png", dpi=300)
    plt.close(fig)


    # # Plot return levels vs return period for both fits
    # fig_y, ax_y = plt.subplots(figsize=(10, 5), tight_layout=True)
    # # fig_b, ax_b = plt.subplots(figsize=(10, 5), tight_layout=True)
    # # calculating fit return level, times
    # for k, scen in enumerate(time_period):
    #     print(f"Fitting GEV for {scen}...")
    #     # Pre-slice data (these are now numpy arrays, not large shared memory)
    #     n_samples_per_bin = 10
    #     n_bins            = TX1y_normalized[scen].values.shape[1] // n_samples_per_bin

    #     for i in range(n_bins):
    #     # Pre-slice data (these are now numpy arrays, not large shared memory)
    #         data_yearly_bin = TX1y_normalized[scen].values[:,i*n_samples_per_bin:(i+1)*n_samples_per_bin]
    #         data_yearly_bin = data_yearly_bin.flatten()
    #         # data_block_bin  = data_block[(years_block >= start_year)   & (years_block < end_year)]

    #         delta_t = np.mean(data_yearly_bin) - baseline_mean
    #         #use delta_t for colormap

    #         # Generate return period curves
    #         rp_y = np.arange(1, len(data_yearly_bin) + 1)   # Annual return periods
    #         # rp_b = np.arange(1, len(data_block_bin) + 1)    # Scaled return periods for blocks

    #         # Inverse survival function (quantile) for each return period
    #         rl_y = gev.isf(1/(rp_y), yearly_shape_means[i], yearly_loc_means[i], yearly_scale_means[i])
    #         # rl_b = gev.isf(1/(rp_b), block_shape_means[i],  block_loc_means[i],  block_scale_means[i])

    #         ## Sample from the posterior for uncertainty estimation
    #         n_samples        = 1000  # Number of samples to draw
    #         sample_indices_y = np.random.choice(len(yearly_loc_samples[i]), size=n_samples, replace=False)
    #         # sample_indices_b = np.random.choice(len(block_loc_samples[i]),  size=n_samples, replace=False)

    #         # Storage for return values
    #         rl_samples_y = np.zeros((n_samples, len(rp_y)))
    #         # rl_samples_b = np.zeros((n_samples, len(rp_b))) 

    #         # Loop through samples and calculate return values
    #         for j in range(n_samples):
    #             idx_y = sample_indices_y[j]
    #             # idx_b = sample_indices_b[j]

    #             rl_samples_y[j] = gev.isf(1/(rp_y), c=yearly_shape_samples[i][idx_y], loc=yearly_loc_samples[i][idx_y], scale=yearly_scale_samples[i][idx_y])
    #             # rl_samples_b[j] = gev.isf(1/(rp_b), c=block_shape_samples[i][idx_y],  loc=block_loc_samples[i][idx_y],  scale=block_scale_samples[i][idx_y])

    #         lower_bound_y  = np.percentile(rl_samples_y, 2.5, axis=0)
    #         median_curve_y = np.percentile(rl_samples_y, 50, axis=0)
    #         upper_bound_y  = np.percentile(rl_samples_y, 97.5, axis=0)

    #         # lower_bound_b  = np.percentile(rl_samples_b, 2.5, axis=0)
    #         # median_curve_b = np.percentile(rl_samples_b, 50, axis=0)
    #         # upper_bound_b  = np.percentile(rl_samples_b, 97.5, axis=0)

    #         rl_empirical_y, rp_empirical_y, _ = calculate_empirical_return_period(data_yearly_bin, np.zeros_like(data_yearly_bin))
    #         # rl_empirical_b, rp_empirical_b, _ = calculate_empirical_return_period(data_block_bin, np.zeros_like(data_block_bin))

    #         # Calculate empirical return periods for block maxima
    #         # rp_empirical_b_per_anum = calculated_yearly_return_period_from_block(rp_empirical_b, blocklength)
    #         # rp_b_per_anum           = calculated_yearly_return_period_from_block(rp_b, blocklength)

            
    #         ax_y.scatter(rl_empirical_y, rp_empirical_y, alpha=0.2, s=5, c='k', zorder=1000+i)
    #         # ax_b.scatter(rl_empirical_b, rp_empirical_b_per_anum, alpha=0.4, s=5, c='k', zorder=1000+i)

    #         ax_y.plot(rl_y, rp_y, color=color_period[k], alpha=0.5)
    #         ax_y.fill_betweenx(rp_y, lower_bound_y, upper_bound_y, alpha=0.3, color=color_period[k])

    #         # ax_b.plot(rl_b, rp_b_per_anum, color=cmap.to_rgba(delta_t.mean(), alpha=0.5))
    #         # ax_b.fill_betweenx(rp_b_per_anum, lower_bound_b, upper_bound_b, alpha=0.3, color=cmap.to_rgba(delta_t.mean(), alpha=0.5))

    # ax_y.set_xlim([loc_mean_y, np.max(data_yearly)])
    # ax_y.set_ylim([1, len(data_yearly)])        # Set y-axis limits

    # # ax_b.set_xlim([loc_mean_b, np.max(data_block)])
    # # ax_b.set_ylim([1, len(data_yearly)])        # Set y-axis limits


    # ax_y.set_yscale('log')          # Log scale for return period
    # ax_y.invert_yaxis()             # Invert axis so high return period is at bottom
    # ax_y.set_xlabel('TX1yr [C]')
    # ax_y.set_ylabel('Return Period [years]')
    # ax_y.set_title('Yearly fit')
    # ax_y.legend()
    # fig_y.savefig(path_to_plots + f'GEV_return_periods_yearly_{sim}.png', dpi=300)
    # plt.close(fig_y)


    # ax_b.set_yscale('log')          # Log scale for return period
    # ax_b.invert_yaxis()             # Invert axis so high return period is at bottom
    # ax_b.set_xlabel('TX1yr [C]')
    # ax_b.set_ylabel('Return Period [years]')
    # ax_b.set_title('Block fit')
    # ax_b.legend()
    # fig_b.savefig(path_to_plots + 'GEV_return_periods_block.png', dpi=300)
    # plt.close(fig_b)


print("Done.")
