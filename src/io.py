# src/io.py

import xarray as xr
import os

def open_TX1yr(simulation, path_to_tasmax, time_period, analysis_period, proj=None):
    if simulation == 'CanESM5':
        return open_TX1yr_CanESM5(path_to_tasmax, time_period, analysis_period)
    elif simulation == 'CESM2':
        return open_TX1yr_CESM2(path_to_tasmax, time_period, analysis_period, proj)
    elif simulation == 'MIROC6':
        return open_TX1yr_MIROC6(path_to_tasmax, time_period, analysis_period, proj)
    elif simulation == 'MPI_ESM':
        return open_TX1yr_MPI_ESM(path_to_tasmax, time_period, analysis_period, proj)
    else:
        raise ValueError(f"Simulation {simulation} not recognized. Please use 'CanESM5' or 'CESM2'.")


def open_TX1yr_CanESM5(path_to_tasmax, time_period, analysis_period):
    print(f"\t Opening {time_period} TX1yr Data")
    ds = xr.open_dataset(f"{path_to_tasmax}CanESM5/{time_period}_TX1yr_PNW_ensemble_members.nc")

    TX1y = ds.tasmax.groupby('time.year').max(dim='time') - 273.15
    TX1y_analysis = TX1y.sel(year=slice(analysis_period[0], analysis_period[1])).compute()

    return TX1y_analysis


def open_TX1yr_CESM2(path_to_tasmax, time_period, analysis_period, proj='cmip6'):
    print(f"\t Opening {time_period} TX1yr Data")
    path_to_data = f"{path_to_tasmax}/CESM2/{proj}/{time_period}/"
    file_list = os.listdir(path_to_data)
    #eg file name:"cmip6_historical_TX1yr_r0.nc"
    file_id   = [filename.split('r')[-1].split('.')[0] for filename in file_list if 'TX1yr' in filename]
    file_id   = [int(id) for id in file_id]

    #sort file_list by file_id
    file_id, file_list = zip(*sorted(zip(file_id, file_list)))

    ds = xr.open_mfdataset([path_to_data+file for file in file_list], combine='nested', concat_dim='member_id', parallel=True, chunks={'time':365})#, preprocess=lambda x: x.rename({'tasmax': 'TX1yr'}))

    TX1y          = ds.TSMX.groupby('time.year').max(dim='time') - 273.15
    TX1y_analysis = TX1y.sel(year=slice(analysis_period[0], analysis_period[1])).compute()

    return TX1y_analysis


def open_TX1yr_MIROC6(path_to_tasmax, time_period, analysis_period, proj='cmip6'):
    print(f"\t Opening {time_period} TX1yr Data")
    path_to_data = f"{path_to_tasmax}/MIROC6/{proj}/{time_period}/"
    file_list = os.listdir(path_to_data)
    #eg file name:"MIROC6_historical_TX1yr_r0.nc"
    file_id   = [filename.split('r')[-1].split('.')[0] for filename in file_list if 'TX1yr' in filename]
    file_id   = [int(id) for id in file_id]

    #sort file_list by file_id
    file_id, file_list = zip(*sorted(zip(file_id, file_list)))

    ds = xr.open_mfdataset([path_to_data+file for file in file_list], combine='nested', concat_dim='member_id', parallel=True, chunks={'time':365})#, preprocess=lambda x: x.rename({'tasmax': 'TX1yr'}))

    TX1y          = ds.tasmax.groupby('time.year').max(dim='time') - 273.15
    TX1y_analysis = TX1y.sel(year=slice(analysis_period[0], analysis_period[1])).compute()

    return TX1y_analysis


def open_TX1yr_MPI_ESM(path_to_tasmax, time_period, analysis_period, proj='cmip6'):
    print(f"\t Opening {time_period} TX1yr Data")
    path_to_data = f"{path_to_tasmax}/MPI_ESM/{proj}/{time_period}/"
    file_list = os.listdir(path_to_data)
    #eg file name:"MPI_ESM1-2-LR_historical_TX1yr_r0.nc"
    file_id   = [filename.split('r')[-1].split('.')[0] for filename in file_list if 'TX1yr' in filename]
    file_id   = [int(id) for id in file_id]

    #sort file_list by file_id
    file_id, file_list = zip(*sorted(zip(file_id, file_list)))

    ds = xr.open_mfdataset([path_to_data+file for file in file_list], combine='nested', concat_dim='member_id', parallel=True, chunks={'time':365})#, preprocess=lambda x: x.rename({'tasmax': 'TX1yr'}))

    TX1y          = ds.tasmax.groupby('time.year').max(dim='time') - 273.15
    TX1y_analysis = TX1y.sel(year=slice(analysis_period[0], analysis_period[1])).compute()

    return TX1y_analysis





def open_GMST(path_to_GMST, time_period):
    print(f"\t Opening {time_period} GMST Data")
    ds = xr.open_dataset(f"{path_to_GMST}{time_period}_GMST_ensemble_members.nc")
    member_names = ds.attrs['member_names'].split(',')

    GMST = ds.tas.groupby('time.year').mean(dim='time') - 273.15
    GMST = GMST.compute()

    return GMST, member_names