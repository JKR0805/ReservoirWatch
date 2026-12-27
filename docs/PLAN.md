# ReservoirWatch: Satellite-Augmented Reservoir Observation Reconstruction

## 1. Executive Summary & Objective

**ReservoirWatch** tests whether satellite observations improve the reconstruction of missing daily reservoir water levels, beyond what gauge history, seasonality and weather data already achieve. It simulates gauge outages of known length and compares models that differ only in the data they can see.

### Core Research Question
> *During a 90- or 180-day gauge outage, does satellite-derived water extent reduce reconstruction error compared with the strongest method that uses no satellite data?*

### Scope
* **Core:** Sentinel-1 and Sentinel-2 water extent, climate data, fair baselines, 90- and 180-day outages, confidence intervals and leakage tests.
* **Then:** a small deployed dashboard.
* **Stretch:** a separate NASA SWOT study, an XGBoost check and an India case study.

### Positioning
* **What is new here:** the controlled outage ablation with strong baselines. Satellite data fusion for reservoirs is not new; see the [Loskop Dam study](https://arxiv.org/abs/2502.19989) and the [CIROH SWOT project](https://ciroh.ua.edu/research-project/near-real-time-monitoring-of-key-reservoir-variables-by-integrating-wide-swath-swot-altimetry-and-deep-learning-techniques/).
* **Relation to climate-based work:** [Vegad & Mishra (2026)](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026WR044312) reconstruct long-term storage in India. M2 below is a climate-informed baseline, not a replication of their method. Read the full paper before describing the differences in the README.
* **A null result is still a result.** Finding where satellite data does not help is a valid outcome and will be reported.

---

## 2. Target Variable & Physical Constraints

1. **No raw volume estimation ($V \neq A \times h$).** Reservoir bathymetry is non-linear, so absolute volume needs a verified stage-storage curve for each reservoir. The target is water level.
2. **Normalized anomalies.** Gauges use local or national datums, so levels are normalized per reservoir with training-period statistics only:
   $$z_{i,t} = \frac{y_{i,t} - \mu_{i,\text{train}}}{\sigma_{i,\text{train}}}$$
   Satellite water area is normalized the same way. Errors are reported in both $\sigma$ and metres.
3. **Residual target.** Models predict the difference between $z_{i,t}$ and the two-sided seasonal baseline (Section 5). For training years, that seasonal curve is computed leaving out the year being predicted. Otherwise the training residuals look smaller than they will be in testing.
4. **Dam operations.** Releases for irrigation, hydropower and flood control often decouple level from local rainfall. Satellites observe the result directly, which is why they may add signal where climate data does not.

---

## 3. Data Architecture & Sources

| Layer | Source | Resolution / coverage | Access | Key filters and caveats |
| :--- | :--- | :--- | :--- | :--- |
| **Ground truth** | **GROWL v1.0** (*Scientific Data*, 2026) | 4,134 reservoirs, 2,735 of them daily in-situ gauges | [Figshare](https://doi.org/10.6084/m9.figshare.31225405) | Use quality flag 0 only. Flag 3 marks interpolated values. |
| **SAR water extent** | **Sentinel-1 GRD** (VV/VH) | 10 m, nominally 6–12 days, sees through cloud | Google Earth Engine | Otsu or fixed threshold on VV inside a buffered polygon. Reject scenes that only partly cover the reservoir. Use `clean_radar` with the optical table to drop unreliable orbits, remove orbit offsets and drop outlying passes. |
| **Optical water extent** | **Sentinel-2 SR** (Harmonized) | 10–20 m, about 5 days | Google Earth Engine | Mask clouds with `SCL`. Filter on the clear-pixel fraction *inside the polygon*, not scene-level cloud percentage. Count a pixel as water if MNDWI, NDWI or the `SCL` water class says so. Check when coverage starts for each reservoir. |
| **Climate** | **ERA5-Land Daily**, **CHIRPS** | about 9 km / 5.5 km, daily | Google Earth Engine | Basin-mean precipitation, temperature and potential evaporation, with 7-, 30- and 90-day sums. Use ERA5-Land precipitation where CHIRPS has no coverage. ERA5-Land potential evaporation looks too high (about 5,000 mm a year at Aguamilpa), so use it only as an anomaly. |
| **Static metadata** | **HydroLAKES / GDW** | Per reservoir | Direct download | Area, capacity, purpose, climate zone. GROWL already supplies `Hylak_ID` and `GDW_ID` for many gauges. |
| **Water surface elevation** (stretch) | **NASA SWOT** `L2_HR_LakeSP` | 21-day repeat orbit, science phase from [Aug 2023](https://podaac.jpl.nasa.gov/dataset/SWOT_L2_HR_LakeSP_2.0) | `earthaccess` | Filter on `quality_f`. Used only in the separate study in Section 5. |

**Sentinel-1 coverage changes over time.** [Sentinel-1B failed in December 2021](https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-1/Mission_ends_for_Copernicus_Sentinel-1B_satellite), so radar passes are probably sparser in 2023–2024 than in most of the training period. Report passes per reservoir per year, and give models the time to the nearest pass.

### GROWL audit results
From `scripts/audit_growl.py`, using flag 0 values only:

* **Cohort:** 451 daily level gauges have at least 80% coverage across 2017–2022 and in each of 2023 and 2024, plus at least 45% of 2025. Of these, 393 have a HydroLAKES or GDW ID. This is an upper bound: it has no surface-area filter, and some entries look like stream gauges.
* **End date:** records stop around August 2025, so no gauge covers 80% of 2025. The test period therefore ends in August 2025.
* **Geography:** of the 393, 292 are in the USA, 79 in Mexico, 18 in Australia, 3 in Argentina and 1 in India. Daily records for Spain end in September 2021, and most for Brazil end by 2020. Results should not be described as global.
* **Interpolated values:** 6.4% of level values since 2017 carry flag 3.

### Water area check
2020 water area against observed gauge level for the three cost-check reservoirs (Pearson $r$):

| Reservoir | Radar, raw | Radar, cleaned | Optical, MNDWI only | Optical, combined test |
| :--- | :--- | :--- | :--- | :--- |
| Wes Watkins (1.9 km²) | 0.78 | 0.82 | 0.99 | 0.94 |
| Lake Perris (8.5 km²) | 0.55 | 0.89 | 0.44 | 0.82 |
| Aguamilpa (72 km²) | 0.61 | 0.89 | 0.28 | 0.69 |

Optical values use days with more than 95% clear pixels; the combined test for Aguamilpa was measured at 60 m.

* **Optical:** MNDWI alone missed open water on clear days, when reflectance was recorded as zero or raised by what looks like sun glare.
* **Radar:** orbits have different offsets, and a few passes are clearly wrong. The cleanup never uses gauge data.
* **Limits:** three reservoirs, one year, seasonality included, and the fixes were chosen on this same data. This is not the go/no-go gate. The pilot must confirm the fixes.

### Cohort rules
1. Daily in-situ level gauge that meets the coverage rule above.
2. A HydroLAKES or GDW polygon, checked by eye on a map.
3. Surface area from 1 to 100 km². The lower limit is a starting value, to be reviewed in the pilot. The upper limit keeps Earth Engine cost manageable (Section 4) and leaves 305 candidates, so results do not cover larger reservoirs.
4. A gauge whose level varies by more than 5 cm (standard deviation, 2017–2022). Normalizing flatter records mostly amplifies noise.
5. Between 60 and 100 reservoirs, stratified by country, climate zone and dam purpose so the USA does not dominate.

`scripts/select_cohort.py` applies these rules to pick 60: 34 in the USA, 19 in Mexico, 6 in Australia and 1 in India, at least 50 km apart. A place that a country cannot fill goes to the USA.

* It favours river basins not used yet, because confidence intervals resample basins. A basin here is a HydroSHEDS level 4 basin; use the `basin` column for the grouped folds too.
* All 20 pilot reservoirs stay in, including those where water area did not follow the gauge. Dropping them would bias the results.
* The three cost-check reservoirs stay out, because the water area fixes were tuned on them.
* The list is in `data/cohort_reservoirs.csv`. All 40 new polygons were checked by eye. Seven outlines that left out too much water were replaced; their IDs are in `data/cohort_excluded.txt`.

### Pilot
`scripts/select_pilot.py` picks 20 reservoirs: 10 in the USA, 6 in Mexico, 3 in Australia and 1 in India, balanced across climate, dam purpose and size. The list is in `data/pilot_reservoirs.csv`.

* The choice never uses satellite-to-gauge agreement, which would bias the go/no-go gate.
* The three cost-check reservoirs are left out, because the water area fixes were tuned on them.
* **Polygon check:** 6 of the 26 outlines viewed left out a lot of the reservoir's water, and were excluded. Their IDs are in `data/pilot_excluded.txt`. Expect a similar share in the full cohort. After the pilot, consider outlines drawn from a long-term satellite record of surface water instead of dropping these gauges.
* **Cost:** 154 EECU-hours for all 20, against 86 first projected (Section 4).

### Go/no-go result: GO
From `scripts/check_pilot.py`, following the gate in Section 7. Correlation of water area with gauge level for 2017–2022, after removing the seasonal cycle:

| ID | Reservoir | km² | Level std (m) | Optical | Radar, cleaned |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 474 | Ing. Rodolfo Félix Valdés, Son. | 22.2 | 2.28 | 0.96 | 0.98 |
| 3591 | Yeleru Reservoir | 39.5 | 4.58 | 0.95 | 0.98 |
| 4006 | Corin Res. at Dam | 2.5 | 11.82 | 0.99 | 0.97 |
| 4087 | Lostock Dam | 1.9 | 1.34 | 0.91 | 0.65 |
| 3993 | Lake Jindabyne RL | 24.1 | 3.03 | 0.95 | 0.28 |
| 877 | José López Portillo, N.L. | 17.0 | 5.43 | 0.99 | 0.96 |
| 510 | Ing. Guillermo Blake Águilar, Sin. | 16.7 | 5.25 | 0.97 | 0.93 |
| 596 | Dillon Reservoir | 12.3 | 2.40 | 0.87 | 0.69 |
| 1489 | Sylvan Lake At Rome City, In | 2.3 | 0.09 | -0.14 | 0.17 |
| 1063 | Bardwell | 11.8 | 0.95 | 0.67 | 0.52 |
| 1402 | Lake Mendota At Madison, Wi | 41.1 | 0.24 | 0.08 | 0.22 |
| 793 | Greenbelt | 3.7 | 1.12 | 0.95 | 0.76 |
| 257 | Pine Flat Dam | 15.4 | 17.85 | 0.99 | 0.94 |
| 468 | Strawberry Reservoir (Expanded) | 61.1 | 1.28 | 0.92 | 0.28 |
| 1115 | GibbonsCreek | 8.8 | 0.30 | 0.83 | 0.79 |
| 525 | Ridgway Reservoir | 3.7 | 2.97 | 0.95 | 0.68 |
| 1276 | Ángel Albino Corzo, Chis. | 19.1 | 0.35 | 0.03 | 0.34 |
| 667 | Francisco Villa, Dgo. | 4.0 | 1.49 | 0.98 | 0.97 |
| 1300 | Manuel Moreno Torres, Chis. | 10.8 | 0.83 | 0.13 | 0.48 |
| 296 | Lake Isabella | 23.8 | 5.00 | 0.97 | 0.98 |

* **Gate:** $r > 0.3$ at 16 of 20 reservoirs for optical and 16 of 20 for radar; 12 were needed. Leaving out the 3 test reservoirs, it is 13 of 17 for each.
* **How it was scored:** the gate did not say which sensor counts. Before the full pilot was scored, the rule was set to require one sensor to pass on its own, with fewer than 30 matched days counting as a fail. No reservoir had too few days.
* **Weak reservoirs:** Sylvan Lake (1489) and Lake Mendota (1402) fail on both sensors, and their levels vary by only 9 and 24 cm. Ángel Albino Corzo (1276) and Manuel Moreno Torres (1300) fail on optical.
* **Radar problem at two lakes:** Jindabyne (3993) and Strawberry (468) score 0.95 and 0.92 on optical but 0.28 on radar. Radar reads their area about 10–15% too low and scatters widely. Wind-roughened water is a possible cause, not confirmed. Compare radar with optical area before trusting it at each reservoir.
* **Orbit check:** it flagged orbits at 4 of the 17 reservoirs it was not designed on, and radar improved at all 4 (296: 0.80 to 0.98; 474: 0.94 to 0.98; 510: 0.91 to 0.93; 793: 0.74 to 0.76).
* **Winter ice:** radar scored lower when the 30-day mean air temperature was below freezing at Dillon (0.48 against 0.94), Ridgway (0.56 against 0.75) and Sylvan Lake (−0.07 against 0.20). Mendota and Strawberry were weak in both seasons. Drop frozen-season radar passes when building features. The gate scores above still include them.

**Error on 2023 data.** Adding water area to B0c with one slope per reservoir, fitted on 2017–2022, for 90-day gaps:

| Sensor | Median change in RMSE | Reservoirs that improve |
| :--- | :--- | :--- |
| Optical | −4% | 12 of 20 |
| Radar | −1% | 12 of 20 |

* The typical gain is small, although the correlations are strong. Gains are large at a few reservoirs, such as Pine Flat (0.73 to 0.20 σ with optical), and Bardwell gets worse (0.43 to 0.73 σ).
* This is a rough test, with 2 to 4 gaps per reservoir and a one-parameter model. It suggests that a small or null headline result is a real possibility.


---

## 4. Compute Budget

Earth Engine is the limiting resource. Modeling is tabular and should run on a laptop CPU; Colab is a fallback.

* **Quota:** noncommercial projects get [150 EECU-hours a month](https://developers.google.com/earth-engine/guides/noncommercial_tiers) on the Community tier, or 1,000 on the Contributor tier, which needs a billing account. Going over slows jobs down rather than stopping them.
* **Benchmark first:** `scripts/gee_cost_check.py` runs the extraction for 3 reservoirs (small, medium and large for the cohort) over one sample year, records the EECU-hours, and projects the full period. Run it before scaling.
* **Benchmark result:** the size-based projection from 3 reservoirs was too low. The pilot cost 1.8 times as much.
* **Pilot result:** January 2017 to August 2025 at 20 m cost 154 EECU-hours for 20 reservoirs. The mean was 7.7 and the range 0.6 to 21.8. Area predicts cost poorly, because the number of images matters too: 39.5 km² cost 3.8, while 23.8 km² cost 21.8.
* **Full cohort result:** all 60 reservoirs cost 753 EECU-hours, 599 of them for the 40 added after the pilot. That is about 15 each, twice the pilot mean. The costliest was 81.
* **Current tier:** Contributor, so the full cohort fitted in one month's quota. Keep the project registered as noncommercial, or Earth Engine use is charged.
* **No raw rasters:** run spatial reductions in Earth Engine and export only tables.
* **Pixel size:** start at 20 m, the native resolution of the Sentinel-2 shortwave band (B11). Export in batches of 10–20.

---

## 5. Experimental Design

### Task definition
This is **reconstruction after the fact**: the gauge has come back, and the missing period is being filled in. Every method may use:
* gauge readings before and after the gap, but none inside it
* climate and satellite data from any date, if the method includes that source

Real-time estimation, where only pre-gap readings exist, is a different task and out of scope.

### Baselines and models

| Method | Inputs | Purpose |
| :--- | :--- | :--- |
| **B0a** Persistence | Last reading before the gap | Sanity check |
| **B0b** Linear interpolation | Readings on both sides | Standard gap filling |
| **B0c** Two-sided seasonal | Seasonal curve, adjusted to match both sides of the gap | Strongest simple baseline at 90 and 180 days |
| **M1** | Gauge state on both sides, position in the gap, day of year, static metadata | What gauge history alone can do |
| **M2** | M1 + climate | Value of weather data |
| **M3** | M1 + Sentinel-1/2 water area | Value of satellite data without weather |
| **M4** | M1 + climate + Sentinel-1/2 water area | Whether satellite data adds value beyond M2 |

All models use LightGBM, the same tuning budget and the same splits. The rules below were set before any satellite model was scored:
* **Search:** 24 settings, the same for every model, listed in `configs/experiment.yaml`. They include which baseline the model corrects, B0b or B0c, because linear interpolation did better in 2023.
* **Choice:** the setting and number of trees with the lowest mean log RMSE per reservoir at 90 days in 2023. The headline result still uses the median skill below.
* **Weights:** every reservoir and gap length counts equally in training, so long gaps do not dominate.
* **Level change after the gap:** often blank in 2023 but rarely in training. M1 alone decides whether all four models keep it.
* **Final models:** average of 5 random seeds.
* **Two rounds:** in round 1 the best settings were at the limits of 63 leaves and 1,000 trees. Round 2 allows 255 leaves and 3,000 trees and is the last, whatever it shows. This was decided after seeing round 1's scores for all four models.

Satellite features include the nearest valid observation before *and* after each date, its age in days, and which sensor it came from.

### Baseline check
Median RMSE per reservoir in $\sigma$, from the audit script:

| Baseline | 30 days | 90 days | 180 days |
| :--- | :--- | :--- | :--- |
| Persistence | 0.41 | 0.79 | 1.02 |
| Seasonal, anchored before the gap only | 0.35 | 0.57 | 0.71 |
| Linear interpolation | **0.16** | 0.42 | 0.69 |
| Seasonal, anchored on both sides | 0.18 | **0.36** | **0.49** |

These cover about 600 gauges with a looser filter than the cohort and use overlapping gaps, so they are a guide rather than final results. They show two things:
* A model limited to pre-gap data would be easy to beat, so every model gets both sides.
* Little error is left to remove at 30 days. The headline results are 90 and 180 days, and 30 days is reported as a secondary case.

On all 60 reservoirs in 2023, linear interpolation had a lower median error than B0c: 0.27 against 0.37 σ at 90 days, and 0.54 against 0.59 at 180. At 30 days both were 0.12. The reference method is fixed in Week 3, and may turn out to be linear interpolation.

### Gap masking
1. Mask contiguous 30-, 90- and 180-day blocks. Use the same gap lengths in training and testing.
2. Test gaps do not overlap within a gap length. Start dates are fixed by a random seed and shared by all methods.
3. Recompute every feature after masking, so nothing inside the gap can leak through a lag or rolling window.
4. Score only on days with quality flag 0.
5. For a training gap, leave the gap's own years out of everything learned from that reservoir: mean, standard deviation, seasonal curves and the link between water area and level. Gaps from 2023 on use all of 2017–2022.
6. Readings after a gap are used only up to the end of its period, so validation never reads 2024 gauge data.

### Features
`src/features/build_features.py` holds the exact lists. Choices made before any model was trained:
* **Change within the gap:** water area is also given as its anomaly minus the straight line between the gap's edges. That mirrors how B0c treats the level.
* **Link to level:** M3 and M4 get each sensor's correlation with the level, and the level change its water area implies, fitted on the reservoir's own training years. M2 gets the same for 90-day rain, so the comparison stays fair.
* **Sensors:** optical and radar stay in separate columns, because radar is unreliable at some lakes. Radar passes in freezing weather are dropped.
* **Blanks:** a satellite reading is left blank more than 60 days from a pass. A sensor with less than two years of history is left blank, because it cannot be scaled reliably. Both limits were set after viewing feature values but before any model was trained.
* **No identifiers:** models never see the reservoir ID, name or coordinates.


### Validation splits
* **Temporal:** train on 2017–2022, validate on 2023, test on January 2024 to August 2025. Each gap, including the readings on both sides, must sit inside one period.
* **New reservoirs:** 5-fold cross-validation grouped by river basin. Train on other basins in 2017–2022 and test on the held-out basin in the test period, so shared droughts do not leak across folds. Held-out reservoirs still use their own gauge history for normalization and the seasonal curve. Describe this as "new reservoirs with some gauge history", not "completely unseen reservoirs".

### Metrics and decision rule
* **Primary metric:** median across reservoirs of the skill score at 90 days on the temporal split:
  $$\text{SS}_{\text{sat}} = 1 - \frac{\text{RMSE}_{M4}}{\text{RMSE}_{\text{ref}}}$$
  The reference is whichever of B0a–B0c, M1 or M2 has the lowest median RMSE at 90 days on the 2023 validation data. It is fixed before the test data is used.
* **Uncertainty:** 95% bootstrap confidence interval, resampling river basins. Each reservoir's M4 and reference errors stay paired.
* **Decision:** claim that satellite data helps only if the whole interval is above zero. Otherwise report the result as inconclusive or null.
* **Also report:** M4 against M2, which isolates the satellite contribution; 180 and 30 days; the new-reservoir split; RMSE and MAE in $\sigma$ and metres; NSE and KGE; and the share of reservoirs that improve.
* Subgroup results are exploratory unless the subgroup was named before testing.

### Sensor comparison (after the final test)
Does radar add anything beyond optical data, and the other way round? This was planned after the final test, when the 2024–2025 results of M1–M4 were known, so it is **exploratory** and changes no headline. The comparisons were fixed before either new model was scored on that period.

* **Models:** M4_radar is M4 without optical data, and M4_optical is M4 without radar. Both get the same search on 2023, seeds, splits and rehearsal check as M1–M4, in `scripts/sensor_comparison.py`. M2 and M4 are not retrained.
* **Radar cleaning:** M4's cleaning drops radar orbits that disagree with optical data, which changes 8 of the 60 reservoirs. M4_radar skips that step.
* **Comparisons:** M4 against each single-sensor model, and each single-sensor model against M2. The first shows what the missing sensor adds. For optical data, that includes its part in cleaning the radar.
* **Reading the results:** same skill score and interval as above, with 90 days first. If the interval includes zero, the result is inconclusive, not proof that a sensor adds nothing.
* **Result:** at 90 days on the temporal split, M4 against M4_radar has a median skill of 0.042 (0.004 to 0.074), so optical data improved on radar alone. M4 against M4_optical is 0.023 (−0.038 to 0.066), so radar's extra value is inconclusive. In 2023 it was the other way round at 90 days, so which sensor matters more there is not settled. Details are in README.md.

### Prediction intervals (after the final test)
Give M4 a range that should hold 90% of the hidden readings. Like the sensor comparison, this came after the final test, so it is **exploratory**. The rules below were written before any range was scored on 2024–2025. M4's own estimates do not change.

* **Models:** two LightGBM models with M4's inputs and settings, but a quantile loss, predict the 5% and 95% levels. Only the number of trees is chosen again, on 2023.
* **Calibration:** quantile models alone can be too narrow or too wide, so 2023 decides how far to move the ends, separately for each gap length and with every reservoir counting equally. Three versions compete: a fixed width around M4, moving both ends by the same amount, and moving them in proportion to the width. The lowest interval score at 90 days on 2023 wins, with each reservoir calibrated on other river basins.
* **Test:** share of readings inside the range in 2024–2025, averaged over reservoirs, with a 95% interval from resampling basins. Report every gap length, both splits, the width, and how many reservoirs fall below 80%. The fixed width is always reported for comparison.
* **Reading the results:** the headline is the average share at 90 days on the temporal split. If its interval excludes 90%, the ranges are too narrow or too wide, and the README says so. Nothing is recalibrated after seeing 2024–2025. The chosen version is called better than the fixed width only if its interval score is lower there too.
* **What it does not promise:** 90% is an average over reservoirs. A single reservoir or outage can do much worse, because days in one outage tend to miss together. 2023 also chose M4's settings, so the ranges may be slightly too narrow.
* **Result:** at 90 days on the temporal split the ranges held 91.9% of readings (90.2% to 93.3%), so they are slightly too wide. Moving the ends in proportion to the width won on 2023, and its interval score was also better than the fixed width on 2024–2025. Details are in README.md.

### Stretch: separate SWOT study
SWOT cannot be part of the main ablation. Its science orbit began in August 2023, after the 2017–2022 training period, so the models could never learn from it.

* **Period:** August 2023 to August 2025, with cross-validation grouped by basin.
* **Comparison:** M4 with and without SWOT, on the same reservoirs and gaps.
* **Datum alignment:** estimate each reservoir's SWOT-to-gauge offset from dates outside the masked gap only.
* **Expectation:** about two years of data and few passes per gap, so this is exploratory.

---

## 6. Repository Structure

```text
ReservoirWatch/
├── README.md                    # Question, headline chart, results, limitations
├── requirements.txt             # Dependencies
├── configs/
│   └── experiment.yaml          # Periods, gap lengths, seed; hyperparameters to come
├── scripts/
│   ├── audit_growl.py           # DONE: GROWL coverage and baseline check
│   ├── report_growl_audit.py    # DONE: summary of the audit
│   ├── select_pilot.py          # DONE: pilot selection and polygon maps
│   ├── select_cohort.py         # DONE: full cohort selection and polygon maps
│   ├── export_pilot.py          # DONE: pilot and cohort exports
│   ├── check_pilot.py           # DONE: go/no-go check
│   ├── make_features.py         # DONE: builds training and validation features
│   ├── train_ablation.py        # DONE: tunes M1-M4 on 2023
│   ├── final_test.py            # DONE: final test, rehearsed on 2023
│   ├── sensor_comparison.py     # DONE: radar against optical, after the final test
│   ├── prediction_intervals.py  # DONE: 90% ranges around M4, after the final test
│   ├── error_analysis.py        # DONE: breakdowns, SHAP and charts
│   ├── export_dashboard.py      # DONE: data for the web page
│   └── gee_cost_check.py        # DONE: Earth Engine cost benchmark
├── src/
│   ├── config.py                # DONE: reads experiment.yaml
│   ├── data/
│   │   ├── growl_loader.py      # DONE: load levels, flag 0 only
│   │   ├── satellite.py         # DONE: load exported water area and climate
│   │   ├── gee_extract.py       # DONE: Sentinel-1/2 and climate extraction, radar cleanup
│   │   └── swot_fetch.py        # Stretch
│   ├── features/
│   │   ├── masking.py           # DONE: gap generator and basin folds
│   │   └── build_features.py    # DONE: features computed after masking
│   ├── models/
│   │   ├── baselines.py         # DONE: B0a-B0c
│   │   ├── intervals.py         # DONE: calibration and scores of the ranges
│   │   └── ablation.py          # DONE: M1-M4 settings, weights, training
│   └── evaluation/
│       └── metrics.py           # DONE: errors, skill score, clustered bootstrap
├── results/                     # DONE: final tables and charts
├── notebooks/
│   ├── 01_eda_growl.ipynb
│   └── 02_results_viz.ipynb
├── docs/                        # DONE: web page, served by GitHub Pages
│   └── PLAN.md                  # This plan
└── tests/
    ├── test_gee_extract.py      # DONE: radar cleanup tests
    ├── test_select_cohort.py    # DONE: cohort selection tests
    ├── test_leakage.py          # DONE: leakage tests
    ├── test_satellite_features.py  # DONE: blank satellite values
    ├── test_ablation.py         # DONE: scoring and training tests
    ├── test_final_test.py       # DONE: safeguards of the final test
    ├── test_sensor_comparison.py   # DONE: sensor models and radar-only features
    ├── test_intervals.py        # DONE: range calibration and scores
    ├── test_error_analysis.py   # DONE: breakdown tests
    └── test_export_dashboard.py # DONE: page data matches the results
```

Raw data, including the 300 MB GROWL archive, stays out of version control.

---

## 7. 4-Week Roadmap

### Week 1: Pilot and go/no-go
* [x] Audit GROWL coverage and run simple baselines.
* [x] Select 20 pilot reservoirs and check their polygons.
* [x] Apply the cohort rules with `select_cohort.py`.
* [x] Check the 40 new polygons.
* [x] Run `gee_cost_check.py` on 3 reservoirs (results in Section 4).
* [x] Check the exported water areas against gauge levels (results in Section 3).
* [x] Extract Sentinel-1/2 water area and climate data for the 20 pilot reservoirs with `export_pilot.py`.
* [x] Run the go/no-go gate with `check_pilot.py`: GO (results in Section 3).
* [x] Compare winter and summer radar results for the cold-climate reservoirs (results in Section 3).

**Go/no-go gate:** remove the seasonal cycle from both water area and gauge level, then correlate them over 2017–2022. Continue if $r > 0.3$ on at least 60% of pilot reservoirs. Raw correlation is not enough, because shared seasonality alone can make it high. The 0.3 threshold is a working choice, fixed before looking at the results. Also report whether water area reduces the error of B0c on 2023 data.

**If the gate fails:** check the water masks first. If they are sound, narrow the cohort to reservoirs with gently sloping shores, state that limit, and continue.

### Week 2: Full extraction and features
* [x] Extract data for the 40 added reservoirs with `export_pilot.py cohort`.
* [x] Build `masking.py`, `build_features.py` and `baselines.py`. Leave out frozen-season radar passes.
* [x] Write leakage tests:
  * Changing gauge values inside a gap changes no feature.
  * Normalization and seasonal curves use training years only, without a training gap's own years.
  * No basin appears in both train and test folds.
* [x] Run `make_features.py` on all 60 reservoirs.

### Week 3: Ablation
* [x] Tune on 2023, then fix the reference method (M2) and all settings, in `configs/final_models.json`.
* [x] Rehearse the final test on 2023 with `final_test.py`.
* [x] Run M1–M4 once on the temporal test set, then on the new-reservoir split.
* [x] Compute skill scores and confidence intervals. **Result:** M4 against M2 at 90 days, median skill 0.099 (0.027 to 0.151), so satellite data helps by the rule in Section 5. Details are in README.md.

### Week 4: Analysis and packaging
* [x] Break errors down by dam purpose, cloud cover, shoreline slope and gap length with `error_analysis.py`. Slope is measured as the change in water area per metre of level.
* [x] Compare SHAP importance for M2 and M4.
* [x] Compare radar and optical data with `sensor_comparison.py`, after the final test.
* [x] Add 90% prediction ranges with `prediction_intervals.py`, and show them on the web page.
* [x] Write the README, led by one chart of error against gap length with confidence intervals.
* [x] Build a small dashboard in `docs/`: pick a reservoir and an outage, compare M2, M4 and linear interpolation. It is a static page of saved predictions, so it needs no server.
* [x] Publish it with GitHub Pages: https://jkr0805.github.io/ReservoirWatch/

**If time runs short,** cut the dashboard before cutting confidence intervals or leakage tests. Start stretch work only when the core is finished.

---

## 8. Risk Register

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Satellite data adds little beyond B0c** | No positive headline | Report the null result and where satellites do help. |
| **Steep-sided reservoirs** | Water area barely changes with level | Stratify results by shoreline slope and by the strength of the area-level relationship. |
| **Cloud cover** | Sentinel-2 drops out in wet seasons | Use Sentinel-1, and report results for cloudy months separately. |
| **Sparser Sentinel-1 after 2021** | Fewer passes in testing than training | Include observation age as a feature, and report pass counts by year. |
| **No reservoirs above 100 km²** | Results may not hold for the largest reservoirs | State the size range with every headline result. |
| **USA-heavy cohort** | Results may not generalize | Stratify the cohort, report by country and avoid global claims. |
| **Few independent test gaps** | About 20 months of test data allows few 180-day gaps per reservoir | Bootstrap by basin, and make 90 days the primary metric. |
| **Earth Engine quota** | Extraction slows down | Use the Contributor tier and export in batches. |

---

## 9. India Case Study (Stretch)

GROWL has only 39 daily gauges in India, and just one matched gauge passes the coverage rule. A case study needs daily data from CWC / India-WRIS, so first confirm that it can be downloaded for the chosen reservoirs. Then run the trained M4 pipeline without retuning and report it as an out-of-region test.

---

## 10. Resume Bullet Templates

Fill these in from the final results, and use the version that matches the outcome.

* **Pipeline:** *Built a geospatial ML pipeline combining Sentinel-1 radar, Sentinel-2 optical and climate data for [N] reservoirs with Google Earth Engine and LightGBM.*
* **If satellite data helps:** *Cut 90-day gauge-outage reconstruction error by [X]% (95% CI [a–b]) versus the strongest non-satellite method across [N] reservoirs.*
* **If it does not:** *Showed that satellite data gave no reliable gain over the strongest non-satellite method for [L]-day outages across [N] reservoirs (skill [X]%, 95% CI [a–b]), and identified where it is most likely to help.*
* **Rigor:** *Designed a leakage-tested ablation with simulated 30–180 day outages, held-out river basins and clustered confidence intervals.*
