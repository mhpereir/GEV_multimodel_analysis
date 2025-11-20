#!/bin/bash
#PBS -o output.log
#PBS -e error.log
#PBS -l select=1:ncpus=18:mem=64gb
#PBS -m ae -M mhpereir@uvic.ca


# Activate the conda environment
source /home/mhpereir/miniconda3/etc/profile.d/conda.sh
conda activate workenv_pymc

cd $PBS_O_WORKDIR
# Run the Python script and redirect output to the log file
python /home/mhpereir/gev_analysis_multimodel/scripts/gev_stationary_bayesian_time_bins_scalable_plot_by_txanom.py > log.txt
# python /home/mhpereir/CanESM5_analysis/production/plot_GMST_LE.py > log.txt
