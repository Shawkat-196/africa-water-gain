# An unexpected water gain in Africa masks land-water losses elsewhere

Code for the paper of the same name (Ali et al., [journal], [year], doi: [to be added]).

The code trains climate-only models (gradient boosting and an LSTM) on GRACE/GRACE-FO terrestrial water storage in
near-natural 0.5° grid cells, predicts storage under the observed climate out of sample, and compares the prediction
with the observed storage in 2022–2026. Every figure and table of the paper and its Supplementary Information is
produced by the scripts below.

## Requirements

Python 3.9 with the packages in `requirements.txt` (the versions used for the paper). Everything runs on a CPU; the
paper used a desktop PC with 16 GB of memory. About 100 GB of disk space is needed for the data.

```bash
pip install -r requirements.txt
python -m pytest tests          # 13 tests of the core functions
```

Set `paths: data_root` in `config.yaml` to the folder for the data. The scripts create `raw/`, `processed/` and
`inventory/figures/` inside it.

## Data

All input data are public. Scripts 01, 03, 04 and 06 download what can be downloaded automatically; the others are
placed by hand in the `raw/` folder as listed.

| Data | Source | Folder in `raw/` |
| --- | --- | --- |
| GRACE/GRACE-FO JPL RL06.3 v04 mascons | NASA PO.DAAC (script 01, free Earthdata account) | `grace/` |
| GRACE/GRACE-FO CSR RL06.3 mascons | https://www2.csr.utexas.edu/grace/RL06_mascons.html | `grace/` |
| GRACE/GRACE-FO GSFC RL06 v2.0 half-degree mascons | https://earth.gsfc.nasa.gov/geo/data/grace-mascons | `gsfc/` |
| CPC Global Unified daily precipitation | NOAA PSL (script 03) | `cpc/` |
| CPC Global Unified daily temperature, 1979–2026 | NOAA PSL (script 04) | `cpc_temp/` |
| GPCP v2.3 monthly precipitation (`precip.mon.mean.nc`) | https://psl.noaa.gov/data/gridded/data.gpcp.html | `gpcp/` |
| CHIRPS v2.0 monthly (`chirps-v2.0.monthly.nc`) | https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/netcdf/ | `chirps/` |
| CHIRPS v2.0 daily, 0.25° (`chirps-v2.0.YYYY.days_p25.nc`, 2002–2026) | https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf/p25/ | `chirps_daily_p25/` |
| ISIMIP3a land use (`landuse-totals_histsoc_annual_1901_2021.nc`) | https://data.isimip.org | `isimip_landuse/` |
| ISIMIP3a lake-area fraction (`pctlake`) | ISIMIP API (script 06) | `lakes/` |
| RGI 7.0 gridded glacier area (`rgi70_gridded_0p1.nc`) | https://nsidc.org/data/nsidc-0770 | `glaciers/` |
| DAHITI water levels, volume variations and surface areas | https://dahiti.dgfi.tum.de (IDs in Supplementary Table 11) | `lake_levels/`, `lake_volumes/`, `lake_areas/` |
| HydroLAKES v1.0 points (`.dbf`) | https://www.hydrosheds.org/products/hydrolakes | `hydrolakes/` |

## Run order

Data preparation (`scripts/`):

| Script | What it does |
| --- | --- |
| `01_download_grace.py` | Downloads the JPL mascons and checks for the CSR and GSFC files |
| `02_preprocess_grace.py` | Puts the mascons on the 0.5° monthly grid (`grace_jpl_0p5.nc`) |
| `03_download_cpc_precip.py` | Downloads CPC daily precipitation |
| `04_download_cpc_temperature.py` | Downloads CPC daily maximum and minimum temperature, 1979–2026 |
| `05_build_precip_features.py` | Monthly rainfall features from CPC daily data |
| `06_masks.py` | Study domain, near-natural and managed land, lake, glacier and GIA exclusion zones |
| `07_feature_cube.py` | Monthly climate features and the GRACE JPL target for every grid cell |

Analysis (`analysis/`, run from the repository folder in this order, e.g. `python analysis/10_grace_csr.py`):

| Script | Paper item | Main output |
| --- | --- | --- |
| `10_grace_csr.py` | GRACE CSR solution | `rw_target_grace_csr.npy` |
| `11_grace_gsfc.py` | GRACE GSFC solution | `rw_target_grace_gsfc.npy` |
| `12_gbm_cpc_gpcp.py` | Gradient-boosting expectations driven by CPC and GPCP (Table 1) | `q1`–`q5` predictions, `q2_cpc_total_tas.npz` |
| `13_gbm_chirps.py` | Gradient boosting driven by CHIRPS (Table 1) | `q7_pred_LWO_CHIRPS.npy` |
| `14_cpc_temperature_1979.py` | CPC temperature from 1979 for the LSTM | `s3_cpc_tas_1979_2026.npz` |
| `15_lstm_leave_one_window_out.py` | Leave-one-window-out LSTM (Table 1, Supplementary Table 5) | `l3t_pred_LWO_LSTM_africa.npy` |
| `16_lstm_forward.py` | Forward LSTM (Table 1) | `f1t_pred_forward_LSTM_africa.npy` |
| `17_skill_and_synthetic_test.py` | Supplementary Tables 7, 8 | `TableS_cell_skill_africa.csv`, `TableS_synthetic_recovery.csv` |
| `18_seasonal_test.py` | Supplementary Table 12 | `TableS_seasonal_mechanism_3month.csv` |
| `19_lake_areas_hydrolakes.py` | Lake areas used in script 20 | printed table |
| `20_lake_volumes_fig4.py` | Fig. 4, Supplementary Table 11 | `Fig4_lakes_vs_grace.*` |
| `21_significance_tests.py` | Supplementary Tables 3, 4, 6 | `TableS_mission_transition.csv`, `TableS_red_noise_*.csv`, `TableS_spatial_boxes.csv` |
| `22_land_classes_drivers_wet_episodes.py` | Supplementary Tables 1, 9, 10 | `TableS_land_classes.csv`, `TableS_temperature_rainfall.csv`, `TableS_wet_episodes.csv` |
| `23_fig1.py` | Fig. 1 | `Fig1_global_land_water.*` |
| `24_fig2_regions.py` | Fig. 2, Supplementary Table 2 | `Fig2_maps_beyond_climate.*`, `Fig2_world_regions.csv` |
| `25_table1_fig3.py` | Table 1, Fig. 3; observed and expected African change quoted in the Results | `Table1_africa_robustness.csv`, `Fig3_robustness.*` |
| `26_supp_fig1_rain_change.py` | Supplementary Fig. 1 | `SuppFig1_rain_change_three_datasets.*` |
| `27_supp_fig2_distance.py` | Supplementary Fig. 2 | `SuppFig2_distance_to_water.*` |
| `28_supp_fig3_subregions.py` | Supplementary Fig. 3 | `SuppFig3_africa_subregions.*` |
| `29_intensity_daily_chirps.py` | Rainfall-intensity test, data | `processed/i2_chirps_daily/` |
| `30_intensity_test.py` | Supplementary Tables 13, 14 | `TableS_intensity_test1.csv`, `TableS_intensity_test2.csv` |
| `31_damped_response_test.py` | Supplementary Table 15 | `TableS_damped_response.csv` |

`analysis/common.py` loads the grid, masks, climate features and GRACE JPL target used by every script, and
`analysis/lstm_setup.py` holds the LSTM inputs and network shared by scripts 15–17. Figures and tables are written
to `inventory/figures/`, model predictions to `processed/`.

Training scripts (12, 13, 15, 16, 17 and 22) take from about an hour to several hours each on a desktop CPU; models
that are already trained are loaded instead of retrained when a script is run again. The figure scripts take minutes.
Random seeds are fixed in the scripts, so reruns give the same numbers up to small differences between library
versions and machines.

## Licence and citation

Code: MIT licence (`LICENSE`). Please cite the paper (`CITATION.cff`).
