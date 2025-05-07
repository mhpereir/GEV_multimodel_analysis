# src/config.py

# Time periods and labels
time_period = ['historical', 'ssp370'] # , 
time_range  = ['18500101-20141231', '20150101-21001231']
color_period = ['green', 'orange']

cmap   = {0: 'green', 1: 'orange'}

# Baseline and analysis windows
baseline_years = (1850, 1950)
analysis_historical_years = (1852, 2014)
analysis_projection_years = (2015, 2098)

# File paths
path_to_tasmax = '/home/mhpereir/gev_analysis_multimodel/data/TX1yr/'
path_to_plots  = '/home/mhpereir/gev_analysis_multimodel/results/plots/'