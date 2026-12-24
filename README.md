# How little hydrology does an LSTM teacher need?

Code, test plans and results for the paper *How little hydrology does an LSTM teacher need? Uncalibrated conceptual models improve streamflow forecasts from short records in India and Brazil*.

**Main result.** An LSTM with only one or two years of flow data forecasts one-day-ahead streamflow better if it first practises on the simulated flow of a simple hydrological model, even one with random parameters. The method was developed on Indian data and tested once at 717 gauges in Brazil.

| Flow data for training | Recent flow known? | LSTM, median NSE | With random GR4J / HBV-type teacher | Median change |
|---|---|---|---|---|
| 2 years | no | 0.492 | 0.586 / 0.582 | +0.058 / +0.060 |
| 2 years | yes | 0.787 | 0.822 / 0.827 | +0.014 / +0.015 |
| 6 years | no | 0.612 | 0.623 / 0.622 | +0.006 / +0.007 |
| 6 years | yes | 0.832 | 0.842 / 0.841 | +0.003 / +0.003 |

The benefit is absent with 24 years of data.

![Change in NSE by record length](outputs_v3/figures/fig10_two_countries.png)

## Contents
| Path | What it is |
|---|---|
| `flood_forecasting_v3.ipynb` | Executed notebook: checks, all results, figures and limitations. Start here. |
| `src/` | Models, training, scoring and tests |
| `outputs_v3/tables/`, `outputs_v3/figures/` | Every table and figure |
| `outputs_v3/brazil_nse.npz` | NSE of each Brazilian gauge for each model, in the order of `ids` returned by `two_country.data('brazil')` |
| `docs/teacher_test_plan.md` | Plan for the GR4J teacher experiment in India |
| `docs/brazil_test_plan.md`, `brazil_plan.json`, `brazil_freeze.txt` | Plan, training lengths and SHA-256 file fingerprints for the Brazil test |
| `docs/prototypes/` | Trial scripts from method development |
| `old/` | Earlier drafts of the project. Not used in the paper. |

| File in `src/` | Purpose |
|---|---|
| `hydro.py`, `gr4j.c` | Data loading, quality control, GR4J, metrics |
| `train.py`, `extensions.py`, `teacher.py` | India: GR4J as input, first guess and teacher |
| `teachers.py` | GR4J and HBV-type models with random parameters |
| `two_country.py`, `two_score.py` | The shared pipeline for India and Brazil, and its scoring |
| `simulate_tests.py` | False-positive rates of the Wilcoxon and sign-flip tests (Section 3.5 of the paper) |
| `brazil_map.py` | Map of the Brazilian gauges |
| `test_*.py` | Tests, including checks that no model uses future data |

## Data
The datasets are not included. Download them and unpack or place the files as shown.

| Dataset | Source | Location |
|---|---|---|
| CAMELS-IND v2.2 | https://doi.org/10.5281/zenodo.14999580 | `data/camels_ind/camels_data/` (unzipped) |
| CAMELS-BR v1.2 | https://doi.org/10.5281/zenodo.15025488 | `data/camels_br/` (leave as zip files) |

## Reproducing the results
Needs Python 3, `gcc` and, in practice, an NVIDIA GPU. On an RTX 4070 SUPER, training takes about eight hours in total. Finished runs are skipped, so any script can be restarted.

```bash
pip install -r requirements.txt

# India: GR4J as input, first guess and teacher
python3 src/prepare.py
bash src/run_all.sh
bash src/run_ext.sh
bash src/run_teacher.sh

# India: development of teachers without calibration (2005-2009 only)
bash src/run_dev.sh
bash src/run_india_dev.sh
python3 src/two_score.py choose      # writes docs/brazil_plan.json

# Brazil: the one-time test
python3 src/brazil_prepare.py
python3 src/brazil_calibrate.py
bash src/run_brazil.sh
python3 src/two_score.py brazil
python3 src/brazil_report.py

# All tables and figures
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 flood_forecasting_v3.ipynb
```

Each script takes the number of parallel jobs as an optional argument (default 4, which needs about 5 GB of GPU memory). GPU training is not bit-for-bit repeatable, so expect small differences.

## Notes on the Brazil test
- The plan, code and prepared data were fingerprinted before any model was trained on Brazil. The Git history starts later, so it does not independently prove that order.
- Training was interrupted once by a graphics driver update, after 244 of 420 models. The rest were trained after a restart with the same files. One model that had run on the CPU was repeated on the GPU. No scores had been computed at that point.
- Tables 14 and 14b were added after the main scores were seen.

## Main sources
Mangukiya et al. (2025), CAMELS-IND, https://doi.org/10.5194/essd-17-461-2025. Chagas et al. (2020), CAMELS-BR, https://doi.org/10.5194/essd-12-2075-2020. Perrin et al. (2003), GR4J, https://doi.org/10.1016/S0022-1694(03)00225-7. Lindström et al. (1997), HBV-96, https://doi.org/10.1016/S0022-1694(97)00041-3.
