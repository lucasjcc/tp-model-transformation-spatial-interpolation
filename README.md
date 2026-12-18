# Tensor product model transformation for spatial interpolation

## Introduction

This MATLAB project compares Tensor Product (TP) model transformation for spatial interpolation with ordinary kriging, global Inverse Distance Weighting (IDW), Delaunay-based scattered interpolation, and a neural network.

For scattered observations, the TP pipeline constructs a grid, aggregates samples, and imputes missing cells before applying Higher-Order Singular Value Decomposition (HOSVD) and convexification. The resulting model is equivalent to a zero-order Takagi-Sugeno (TS) fuzzy model.

Experiments use synthetic benchmark functions and a monthly NOAA temperature reference dataset. Numerical checks concern the fitted convex representation, not guaranteed predictive accuracy.

## Repository Structure

| Path                       | Purpose                                                                                      |
| -------------------------- | -------------------------------------------------------------------------------------------- |
| `main.m`                   | Single experiment with plots, prediction errors, and model checks.                           |
| `monte_carlo.m`            | Function for temporary dataset, repetition, sampling and output-directory choices.            |
| `monte_carlo_simulation.m` | Repeated comparisons with CSV summaries and raw MAT results.                                 |
| `tp-model-transformation/` | HOSVD, tensor operations, and convexification.                                               |
| `interpolation-algorithm/` | Kriging, IDW, scattered interpolation, and neural-network predictors.                        |
| `auxiliary/`               | Dataset loading/generation, sampling, grid construction, tensor completion, and diagnostics. |
| `formal-guarantees/`       | Numerical checks of output bounds, robustness, truncation, and error decomposition.          |
| `model-analyzes/`          | Convex TP model validation.                                                                  |
| `datasets/`                | NOAA NetCDF reference data.                                                                  |
| `experiments/`             | Complementary MATLAB analyses/figure exporters and Python table exporters/auditors.          |

## Requirements

- **MATLAB R2026a**: Reference release used for execution.
- **Deep Learning Toolbox**: Neural-network training (`fitnet`, `trainbr`).
- **Statistics and Machine Learning Toolbox**: Spatial distances and statistical utilities.
- **Image Processing Toolbox**: `stdfilt`, called by `calculate_erros` in both entry scripts.
- **NOAA data file**: Keep `datasets/air.mon.v6.ltm.1991.2020.nc` available when using `wind_temperature`. It is included in the repository.
- **Python 3 (optional)**: Only for the table exporters in `experiments/`, using the standard library. Neither entry script requires Python.

Run MATLAB from the repository root so relative paths resolve correctly. No external TP Tool installation is required.

## Running the Project

Set MATLAB's Current Folder to the repository root. Both scripts clear the current workspace and close existing figures when started.

### Single experiment: `main.m`

1. Open `main.m` and adjust the **Experiment settings** section:
   - Select a dataset with `chosen_dataset = avaliable_datasets(...)`; `chosen_mount` selects the NOAA month (1–12).
   - Set `n_samples_per_input` and `train_ratio`.
   - Select `"random"` or `"grid"` with `sampling_method = sampling_methods(...)`, and an imputation method with `fill_method = fill_methods(...)`.
   - Set `convexification_type` to `"SNNN"`, `"CNO"`, or `"RNO-INO"`; `cno_options` applies only to CNO.
   - Set `global_disable_plots = true` to suppress figures.
2. Execute:

   ```matlab
   run('main.m')
   ```

**Expected output:**

- Console diagnostics for grid size, rule count, convexification, and model checks.
- A comparison of TP, Kriging, IDW, Scattered interpolation, and Neural Net using relative error (RE), mean absolute error (MAE), root mean square error (RMSE), signed-error standard deviation (StdErr), maximum absolute error (MaxAE), and TS rule count.
- Figures showing the reference field, training samples/grid, membership functions, reconstruction, and error comparison when plots are enabled.
- Results retained in the workspace, including `Results_Table` and `formal_guarantee_report`. This script does not automatically save result files.

### Four-input, three-output benchmark (`mimo`)

Select `avaliable_datasets(9)` in `main.m`, or include `"mimo"` in `chosen_datasets` in
`monte_carlo_simulation.m` (entry 6). Both scripts use `mimo_nodes_per_input = 5`
for this case only. A grid with $n$ nodes per axis contains $n^4$ samples.
Increase the resolution cautiously since dense Kriging uses quadratic storage
in the training count. At a nominal 50% split, Grid selects $4^4$ of $5^4$
nodes (40.96%). At 10% it selects $3^4$ (12.96%), missing the entire localized
effect since its only sampled coordinates along the third axis are 0, 0.5 and 1.

For $x \in [0,1]^4$, let $p(t)=\max(0,1-4|t-0.25|)$. The outputs are

$$
\begin{aligned}
y_1 &= 0.4x_1-0.3x_2+0.2x_3+0.1x_4,\\
y_2 &= (2x_1-1)(2x_2-1),\\
y_3 &= 0.5y_1+0.25y_2+0.75x_4 p(x_3).
\end{aligned}
$$

The first output has constant signed slopes. The second reverses its response to
$x_1$ at $x_2=0.5$ and is independent of $x_3$ and $x_4$. Subtracting the first
two contributions from the third output isolates a peak at $x_3=0.25$ whose
height scales with $x_4$. To check the maximum residual against this identity,
include both breakpoints 0.25 and 0.5 when subdividing the fitted grid.

`get_dataset(5,'mimo',1)` returns a 625-by-4 coordinate matrix, a 625-by-3
response matrix and a reference evaluator for post-fit diagnostics. Sampling
keeps each row together. Empty cells are filled per channel. Joint HOSVD and
convexification act on the four input modes only. The core has size
$L_1\times L_2\times L_3\times L_4\times 3$ and $\prod_{i=1}^4 L_i$ rules.
Each rule has three consequents. Bounds apply per channel and the robustness
check uses the maximum absolute change over all queries and outputs.

Kriging, IDW and scattered interpolation operate separately on each channel.
Both scattered interpolation and the interpolation fill use linear Delaunay
interpolation in 4-D with nearest extrapolation. The neural network fits all
three outputs jointly. All four coordinates are ordinary bounded inputs.

`Results_Table` pools the errors over all entries, using Frobenius norms for RE.
`Results_By_Output` in `main.m` reports each channel separately. The plots show
directional weights, projected training locations and a common spatial slice.
Monte Carlo exports include per-channel CSV columns and
`all_results(i).per_output_errors` in MAT files (method, metric, output, repetition).
Metric order is RE, MAE, RMSE, StdErr and MaxAE. `nodes_per_axis` in the MAT file
records the actual reference resolution for the selected case.

Run the regression checks and a short integration check from the repository root.

```matlab
addpath('tests')
verify_mimo
output_folder = tempname;
monte_carlo(["mimo","franke"],2,["random","grid"],output_folder)
```

Two repetitions only check execution and dimensions. Grid uses the same partition
on each repetition.

### Repeated comparisons: `monte_carlo_simulation.m`

1. Open `monte_carlo_simulation.m` and configure:
   - `chosen_datasets`: a subset of `avaliable_datasets`.
   - `chosen_months`: NOAA months (1–12), ignored for synthetic datasets.
   - `train_ratios_list`, `sampling_methods_list`, and `n_mc_iterations`.
   - `convexification_type`, optional `cno_options`, and `verify_guarantees`.
   - `export_results` and `results_dir` to control file exports.
2. Execute:

   ```matlab
   run('monte_carlo_simulation.m')
   ```

Use `monte_carlo("mimo",2)` for a short run with the script's sampling method.
Omitted arguments use script defaults. These overrides apply to one call only.

**Expected output:**

- Console tables of mean ± standard deviation for seven methods: the four reference predictors and TS with global-mean, interpolation, or tensor-completion filling.
- Error metrics, TS rule counts, grid-occupancy diagnostics, and counts of successful repetitions (`N_ok`). When checks are enabled, additional tables report pass rates and quantitative bounds.
- No figures. With exports enabled, files are written under `results/monte_carlo/<convexification>/<sampling>_n<repetitions>/`, for example `cno/random_n3/` with the current defaults or `cno/random_n10/` for a ten-repetition check:
  - `errors_<tag>.csv`: error and grid summaries.
  - `guarantees_<tag>.csv` and `guarantees_quant_<tag>.csv`: model-check summaries when enabled.
  - `mc_raw_<dataset-or-month>.mat`: raw results and configuration for each dataset/month.

For example, a random-sampling run can produce `errors_wind_temperature_month02_ratio30_random.csv` and `mc_raw_wind_temperature_month02.mat`. Matching files within the same run folder are overwritten; different sampling schemes or repetition counts use separate folders.

Complementary analyses and audit exports use `results/reviewer1/cno/` through `results/reviewer4/cno/`. Readers can fall back to archived reference folders when the new records are absent; new outputs never target those archived folders. Table/figure reproduction still requires the full 50-repetition Random references, not a reduced validation batch.

## Replaying the scientific checks

Run from the code root. The fifth argument to `monte_carlo` sets the training
fractions for this call only. To regenerate the main batches, run the following
two expensive calls separately. Their default output folders are distinct.
Keep the order and repetition count to preserve the published seed blocks.

```matlab
monte_carlo(strings(1,0),50,"random","",[.1 .3 .5])
monte_carlo(strings(1,0),1,"grid","",[.1 .3 .5])
```

For the targeted checks below, the sibling article supplies the printed
three-decimal means and SDs for comparing the replay and drawing the learning
curves. The paired tests use fresh individual errors. The original individual
Random records are unavailable. With regenerated Random CSVs, omit the table
directory in both calls that accept it.

```matlab
addpath experiments tests
verify_research_fixes
verify_mimo
check_grid_roundoff();
analyze_axis_cap();
tables = fullfile('..','article-tp-model-transformation-spatial-interpolation','tables');
analyze_current_ablation(1:10,tables);
analyze_remaining_materials(true);
export_current_ablation_figure
export_remaining_figures
export_learning_curves(tables)
analyze_reviewer3_noise(1:10,50,false);
export_reviewer3_materials
analyze_gaussian_range();
analyze_structural_cases
export_structural_cases
analyze_truncation
summarize_truncation
```

The grid check replays 1,500 geometries, then recomputes all three TS variants
for affected configurations. It checks the old and new grids against explicit
CNO predictions on every changed split. See `results/grid_roundoff/`.
The noise study records TS-T exceptions by split and level. Export requires
audited results and rejects any fallback. Monte Carlo MAT files also record
the flag and exception under `convexification_diagnostics` for fitted models.

See `results/reviewer1` through `results/reviewer4` for the paired and noise
studies, `results/gaussian_range` for calibration and cross-validation, and
`results/structural_cases` for the two fixed splits, bounds and figures.
The calibration table was checked with MATLAB R2026a Update 5 and four
computational threads. Large Gaussian ranges can be sensitive to rounding.
These commands generate numerical results and plots under `results/`.
The older Python exporters target an earlier manuscript layout.

## Construction, inference and storage benchmark

Run in MATLAB from the project root. For comparable timings, use an idle machine and avoid running other compute jobs during the benchmark.

```matlab
addpath experiments
[summary, blocks] = analyze_runtime();
export_runtime();
```

This benchmark uses the fixed structural case studies (MIMO at nominal 50%, seed 1, and January NOAA at nominal 30%, seed 51) under both Grid and Random sampling. The 11 blocks repeat timings on each fixed split. They do not resample the data. Reading, splitting and reference checks are outside the timed regions. Random build time includes virtual grid preparation and imputation for both TP and B. Grid uses observed nodes. Linear and natural-neighbor models reuse their triangulations. The four-dimensional linear interpolator shares the triangulation and barycentric coordinates across the three outputs. The prepared TP evaluator reuses linear interpolants of the nodal weights. The supplemental standard row calls `estimate_data` directly.

Each warmed operation is timed with `tic` and `toc`. A pilot sets the repetition count per block to target at least 15 ms, up to 5,000 calls or sweeps. Methods rotate between blocks. A single-query pass calls the predictor separately on each test site and reports mean microseconds per site. Batch time covers all test sites in one call. Each call returns every output. Both paths are checked against the original prediction routines (absolute tolerance 1e-7). No test outputs enter model construction.

In `results/runtime/`, `blocks.csv` contains 198 timing records and `summary.csv` contains medians, quartiles, test RMSE and prediction checks. The supplemental standard evaluator has no separate build time or data size. `environment.csv` records the MATLAB environment. The exporter verifies the reported quartiles and writes `runtime.tex` for the manuscript's `tables/` directory.

The size calculation counts doubles in the axis vectors and either the TP weights and core or the untruncated tensor. For direct methods it counts training coordinates and responses. The explicit 4-D simplex indices are recorded separately in `explicit_index_bytes`. Neither field measures total process memory, internal object storage or peak workspace use.

## Continuous off-grid benchmark

Run from the repository root in MATLAB with the Statistics and Machine Learning Toolbox.

```matlab
addpath experiments
[summary, runs] = analyze_offgrid();
export_offgrid();
```

For Franke and the Gaussian mixture, `get_dataset` exposes `evaluate(X)` for the analytical response at each row of X. The reference mesh is only a check on the evaluator and sampling. Each run draws both training and test coordinates uniformly in the unit square. For each training size (40, 120, 200 in order), the script runs 50 independent replicates with 1,000 fresh queries each. It uses MATLAB Twister seeds 10001–10150 for training and 20001–20150 for testing, in consecutive groups of 50. Both surfaces and all predictors use the same geometry within each replicate.

Direct natural-neighbor interpolation uses nearest-neighbor extrapolation. The untruncated control B and TS-I use the same imputed tensor and clamp queries to the training box. TS-I predictions from the truncated reconstruction are checked against explicit CNO models on the first replicate of each configuration. The primary paired t-tests use one TS-I minus direct RMSE difference per replicate with Holm adjustment across six contrasts. Columns ending in `_in` summarize the descriptive comparison restricted to the training convex hull.

The scripts write `runs.csv` (300 rows), `summary.csv` (six rows), `offgrid.tex` and `offgrid.pdf` to `results/offgrid/`. To refresh the paper, copy the LaTeX file to its `tables/` directory and the PDF to `figures/`. No archived results or NOAA files are required.

## TS-I grid resolution ablation

From the project root in MATLAB, run the following commands with the Statistics and Machine Learning Toolbox installed.

```matlab
addpath experiments
[summary, runs] = analyze_axis_cap();
export_axis_cap();
```

The script replays 50 paired Random splits per training fraction (Twister seeds 1–50, 51–100 and 101–150 for 10%, 30% and 50%) for four synthetic surfaces and six NOAA fields. It uses `min(original dimensions, distinct training coordinates per axis)` for the capped grid. Only the ablation applies this limit. Identical grids reuse the original fit with a zero paired difference.

The output folder `results/axis_cap/` contains `runs.csv` (1,500 pairs), `summary.csv` (30 configurations) and `axis_cap.tex` (copy to the article's `tables/` folder). The analysis records occupancy before imputation, directional gaps, rule counts and test RMSE. The `natural` column is the direct natural-neighbor RMSE. Negative deltas favor the capped grid. Marginal intervals use the corrected resampled t statistic. The Holm adjustment covers all 30 two-sided tests, with p set to one for identical paired errors throughout.

Predictions use the reconstructed truncated tensor. The CNO rule count is the product of the affine rank plus one for each input factor. The script checks predictions and rule counts against explicit CNO models for each first original split and each first changed split when available.

## Matched NOAA benchmark

Run from the repository root in MATLAB with the Statistics and Machine Learning Toolbox and the included `datasets/air.mon.v6.ltm.1991.2020.nc` file.

```matlab
addpath experiments
[summary, runs] = analyze_noaa_matched();
export_noaa_matched();
```

This standalone analysis regenerates the January–June fields on the 20 × 20 reference grid. It uses 50 shared Random splits per month and training fraction (Twister seeds 1–50 for 10%, 51–100 for 30%, and 101–150 for 50%). Direct linear and natural-neighbor interpolation use the original training coordinates and nearest-neighbor extrapolation. The untruncated control B and TS-I share the same natural-neighbor imputation. As in the truncation study, TS-I uses the reconstructed tensor with a 0.01 relative singular-value threshold. The first split of each configuration is checked against the convex CNO model.

The analysis writes `runs.csv` (900 paired evaluations) and `summary.csv` (18 configurations) under `results/noaa_matched/`. The TS-I minus direct natural-neighbor comparison uses a two-sided corrected resampled t-test, marginal 95% intervals and Holm adjustment across these 18 tests. Negative differences favor TS-I. The two direct methods and the two grid-based methods share the test nodes in each split.

The export command writes `noaa_matched_rows.tex` and `noaa_matched.pdf` in the same directory. To refresh the paper, copy these files to its `tables/` and `figures/` folders, respectively. No archived simulation files are required.

## Authors & License

This repository is the codebase for an academic doctoral study.

This project is open-source. Anyone is authorized and encouraged to download, use, modify, and distribute this code.
