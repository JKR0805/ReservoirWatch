# ReservoirWatch

[![tests](https://github.com/JKR0805/ReservoirWatch/actions/workflows/tests.yml/badge.svg)](https://github.com/JKR0805/ReservoirWatch/actions/workflows/tests.yml)

**When a reservoir's water-level gauge goes silent for months, does satellite imagery help fill the gap?**

Yes, for long outages. On 60 reservoirs and a held-out test period (January 2024 to August 2025), adding Sentinel-1 and Sentinel-2 water area to a model that already had gauge and weather data cut the typical reservoir's error by **10% for 90-day outages** (95% interval 3% to 15%) and **17% for 180-day outages** (11% to 26%). For 30-day outages it added nothing.

**[Try it yourself](https://jkr0805.github.io/ReservoirWatch/):** pick a reservoir and an outage, compare the guesses, then reveal what the gauge recorded.

![Error by outage length, and what satellite data adds](results/figures/error_by_gap_length.png)

## Results

Median error per reservoir, in standard deviations of its water level. Lower is better.

| Method | 30 days | 90 days | 180 days |
| :--- | ---: | ---: | ---: |
| Last value held | 0.388 | 0.696 | 1.014 |
| Linear interpolation | 0.167 | 0.356 | 0.595 |
| Seasonal curve, fitted to both ends | 0.163 | 0.365 | 0.471 |
| M1: gauge only | 0.161 | 0.323 | 0.398 |
| M2: gauge + weather | **0.123** | 0.271 | 0.344 |
| M3: gauge + satellite | 0.141 | 0.232 | 0.268 |
| M4: gauge + weather + satellite | 0.127 | **0.214** | **0.251** |

Error reduction of M4 against M2, compared reservoir by reservoir (median and 95% interval):

| Outage | Reservoirs seen in training | River basins never seen in training |
| :--- | :--- | :--- |
| 30 days | 0% (−8% to 3%) | 0% (−6% to 3%) |
| **90 days (headline)** | **10% (3% to 15%)** | 7% (−1% to 13%) |
| 180 days | 17% (11% to 26%) | 15% (8% to 24%) |

The headline comparison, the reference method and the rule for calling it a success were [committed](https://github.com/JKR0805/ReservoirWatch/commit/bfdac7a) before the models were scored on the test period. In unseen basins, the 90-day result is inconclusive because its interval includes zero.

## Where it helps, and where it doesn't

These breakdowns were made after the test, so treat them as exploratory.

**It mainly prevents large misses.** At 90 days, M4 beats M2 in only 49% of single outages. The gain comes from the hard ones, where the level strayed far from a straight line:

| 90-day outages, by the error of linear interpolation | M4 better than M2 | Mean error, M2 | Mean error, M4 |
| :--- | ---: | ---: | ---: |
| Easiest third | 36% | 0.071 | 0.077 |
| Middle third | 39% | 0.161 | 0.175 |
| Hardest third | 71% | 0.653 | 0.571 |

**It needs water area that follows the level.** In the third of reservoirs where the two were least correlated in 2017–2022, the median gain was 1%. In the other two thirds it was about 15%.

![Gain against the link between water area and level](results/figures/skill_by_link.png)

**It can hurt.** Error rose at 18 of 60 reservoirs for 90-day outages, by up to 48% (Lemon Reservoir, where radar water area does not follow the gauge). Six of the ten largest percentage losses were at reservoirs where M2 was already within about 0.1 standard deviations, so the absolute change was small. None of the six Australian reservoirs improved.

More breakdowns, including climate, dam purpose and SHAP values, are in [results/](results/).

## Radar or optical?

I ran this comparison after the final test, so it is exploratory too. Two more models each leave one sensor out of M4. They were tuned on 2023 the same way as M1–M4, and the comparisons were fixed before either was scored on 2024–2025.

Error reduction, compared reservoir by reservoir (median and 95% interval):

| Comparison | 90 days | 180 days |
| :--- | :--- | :--- |
| Adding optical to gauge + weather | 6% (1% to 11%) | 16% (11% to 23%) |
| Adding radar to gauge + weather | 0% (−3% to 10%) | 10% (−1% to 16%) |
| Adding optical when radar is already there | 4% (0.4% to 7%) | 12% (4% to 17%) |
| Adding radar when optical is already there | 2% (−4% to 7%) | 2% (−0.5% to 11%) |

**In 2024–2025, optical data improved on radar alone. Radar's extra value beyond optical was inconclusive.** Part of optical's gain comes from its role in M4's radar cleaning, where it is used to discard unreliable orbits. At 30 days neither sensor showed a gain.

**Which sensor matters more at 90 days is not settled.** In 2023, the year used for tuning, it was the other way round: radar improved on optical alone by 3% (0.1% to 8.5%), and optical's gain over radar alone was inconclusive.

In unseen river basins the 2024–2025 pattern held. Optical improved on radar alone by 3% (0.2% to 8%) at 90 days and 10% (1% to 17%) at 180 days, and radar's extra value was inconclusive. All results are in [results/sensor_comparison.csv](results/sensor_comparison.csv).

## How sure is each estimate?

Every M4 estimate on the [web page](https://jkr0805.github.io/ReservoirWatch/) comes with a range designed to hold 90% of the hidden readings. Two extra models predict its ends, and 2023 data sets how wide it must be. This also came after the final test, so it is exploratory; the rules were fixed before any range was scored on 2024–2025.

| 2024–2025 | 30 days | 90 days | 180 days |
| :--- | ---: | ---: | ---: |
| Readings inside the range (95% interval) | 91% (89% to 92%) | 92% (90.2% to 93%) | 93% (91% to 95%) |
| Median width, in standard deviations | 0.34 | 0.71 | 1.05 |
| Reservoirs with less than 80% inside | 2 of 60 | 3 of 60 | 4 of 60 |
| The same for a fixed-width range | 11 of 60 | 14 of 60 | 13 of 60 |

**The ranges held, and are slightly too wide for 90- and 180-day outages.** They also beat a range of fixed width around M4 on the interval score, which rewards ranges that are narrow and still hold. In unseen river basins they held 90% to 91%, but 10 of 60 reservoirs fell below 80% for 90-day outages.

**90% is an average, not a promise for one outage.** In 11 of the 332 outages of 90 days, fewer than half of the readings were inside. All results are in [results/interval_summary.csv](results/interval_summary.csv).

## How it works

1. **Simulate outages.** Hide 30, 90 or 180 days of a working gauge, then reconstruct them from readings on both sides plus whatever other data the model may see. This is filling in a record afterwards, not real-time forecasting.
2. **Measure water area.** Google Earth Engine extracts water area from every usable Sentinel-1 radar and Sentinel-2 optical pass, plus basin rainfall, temperature and evaporation. The cleaning steps never use gauge data.
3. **Compare like with like.** Four LightGBM models differ only in their inputs. Each tried the same number of settings and was tuned on 2023.
4. **Test once.** Train on 2017–2022, tune on 2023, test on 2024–2025. The later sensor comparison and prediction ranges reused the same test period.

**Guarding against leakage**
- The hidden readings are blanked before any feature is computed. Tests check that changing them changes no feature.
- For a training outage, that reservoir's average, seasonal curve and water-area link are learned without the outage's own years.
- Confidence intervals resample whole river basins, because nearby reservoirs share weather.
- The final test script refuses to run unless the retrained models reproduce their 2023 rehearsal.

## Limitations

- **Not a global sample:** 34 of the 60 reservoirs are in the USA, 19 in Mexico, 6 in Australia and 1 in India. All are between 1 and 100 km².
- **Selected gauges:** only gauges with good coverage through 2025 qualified, so real outages may happen at harder sites.
- **Simple baselines were seen early:** an initial audit scored the simple baselines, but no trained model, on 2024–2025 while the study was being designed.
- **No forced match at the ends:** reconstructions can jump where the gauge resumes.
- **Radar changed over time:** Sentinel-1B failed in December 2021, so there are fewer radar passes in the test period than in most training years.

## Reproduce it

Needs a [Google Earth Engine](https://earthengine.google.com/) project (the extraction used about 750 EECU-hours) and `GROWL_Timeseries.zip` from [GROWL v1.0](https://doi.org/10.6084/m9.figshare.31225405). Put the zip in `data/`. The repository includes my export record, `data/pilot_export.json`; delete it first, or the export script will treat the work as done.

```bash
pip install -r requirements.txt
python -m pytest tests

# Extract water area and climate, then download the two Google Drive folders into data/
python scripts/export_pilot.py test --project YOUR_CLOUD_PROJECT
python scripts/export_pilot.py rest --project YOUR_CLOUD_PROJECT
python scripts/export_pilot.py cohort --project YOUR_CLOUD_PROJECT

# Features, then the 2023 rehearsal
python scripts/make_features.py
python scripts/final_test.py predict
python scripts/final_test.py report

# The final test and its analysis
python scripts/make_features.py --open-test
python scripts/final_test.py predict --period test
python scripts/final_test.py report --period test
python scripts/error_analysis.py

# Radar against optical, after the final test. Delete configs/sensor_models.json to tune again
python scripts/sensor_comparison.py features
python scripts/sensor_comparison.py predict
python scripts/sensor_comparison.py features --period test
python scripts/sensor_comparison.py predict --period test
python scripts/sensor_comparison.py report --period test

# 90% ranges, after the final test. Delete configs/interval_model.json to tune and calibrate again
python scripts/prediction_intervals.py predict
python scripts/prediction_intervals.py report

# The web page's data, then a local preview at http://localhost:8000
python scripts/export_dashboard.py
python -m http.server --directory docs
```

The chosen model settings are in [configs/final_models.json](configs/final_models.json). To repeat the tuning, use `scripts/train_ablation.py`. The full design, with the reasoning behind each choice, is in [docs/PLAN.md](docs/PLAN.md).

## Data

- **Water levels:** Zhang et al. (2026), *A global dataset of reservoir in-situ water levels for hydrological and remote sensing applications*, [figshare](https://doi.org/10.6084/m9.figshare.31225405). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only observed values are used. The full dataset is not included here; `docs/data/` holds rounded test-period levels for the 60 reservoirs.
- **Satellite and climate:** Copernicus Sentinel-1 and Sentinel-2, ERA5-Land and CHIRPS, through Google Earth Engine.
- **Reservoir outlines and basins:** HydroLAKES and HydroSHEDS.

## License

The code is under the [MIT License](LICENSE). It does not cover data or fonts: files derived from GROWL, including `docs/data/` and `data/growl_audit.csv`, stay under CC BY 4.0, and the web page's fonts have [their own license](docs/fonts/LICENSE.txt).
