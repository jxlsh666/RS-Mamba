# RS-Mamba

Regime-selective state-space modeling for multivariate time-series anomaly detection.

[Data benchmark: TAB](https://github.com/decisionintelligence/TAB)

RS-Mamba reconstructs multivariate time series with a bidirectional regime encoder and a sparse subset selector. Time-aligned context tokens condition selected Delta, B, and C operations within one shared Mamba scan. The encoder uses the full input window to construct the context tokens.

## Contents

```text
rsmamba/model.py           Dynamic Regime Encoding and Sparse Subset Selector
rsmamba/selective_scan.py  Context-conditioned scan and CPU reference path
rsmamba/data.py            Dataset loading, chronological splits, scaling
rsmamba/metrics.py         VUS metric adaptation with upstream attribution
train.py                  Training, checkpoint selection, scoring, evaluation
run_three_seeds.py        Both matched models, seeds 2021-2023
evaluate.py               Recompute metrics from saved point-level scores
prepare_data.py           Check files and install fixed split metadata
data/splits/              Reference/test boundaries from the submission artifact
figure_source_data/       Frozen data for the score-diagnostic plots
```

The repository includes RS-Mamba, its matched Native Mamba control, training and evaluation scripts, and score-diagnostic figure data. Raw datasets and third-party baseline repositories are obtained separately.

## Installation

Use a separate Python **3.10** environment. The reference environment is Python 3.10.8, PyTorch 2.1.2 with CUDA 11.8, NumPy 1.26.4, pandas 1.5.3, scikit-learn 1.0.2, and mamba-ssm 2.2.4.

### Linux with CUDA

Install the appropriate PyTorch build first:

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install mamba-ssm==2.2.4 --no-build-isolation
```

The CUDA compiler/toolchain must match the PyTorch build. See the [Mamba installation instructions](https://github.com/state-spaces/mamba) if compilation fails. The fused kernel is required for performance comparisons; CPU reference timings are not comparable to reported GPU timings.

### CPU installation

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

`mamba-ssm` is optional when using the pure PyTorch CPU scan.

## Data

Obtain the prepared data linked by the [TAB authors](https://github.com/decisionintelligence/TAB), then follow [data/README.md](data/README.md). Do not substitute differently processed versions while expecting the same results.

```bash
python prepare_data.py --data-root ./data --datasets GECCO CalIt2 SWAN MSL PSM PUMP CICIDS DLR
```

This checks filenames and copies the included reference/test metadata only if absent. It does not download or modify raw data. With `--validate`, it also loads and checks the chronological splits.

## Train and evaluate

Single RS-Mamba run with the fused CUDA kernel:

```bash
python train.py --dataset PSM --variant rs_mamba --seed 2021 \
  --data-root ./data --scan-backend cuda
```

Matched Native Mamba control with the same channel-mean scoring:

```bash
python train.py --dataset PSM --variant native --seed 2021 \
  --data-root ./data --scan-backend cuda
```

Both models for three seeds:

```bash
python run_three_seeds.py --datasets PSM MSL --data-root ./data --scan-backend cuda
```

For CPU execution, use `--cpu --workers 0 --scan-backend reference`. Supported datasets are GECCO, CalIt2, SWAN, MSL, PSM, PUMP, CICIDS, and DLR. Defaults are eight epochs, learning rate 0.0005, early-stopping patience three, and validation-MSE checkpoint selection. Run `python train.py --help` for all options. Existing run directories are protected; choose a new `--output` or explicitly pass `--overwrite` to replace them.

### Scoring protocols

For each timestamp, residuals from all overlapping stride-one windows are averaged. Metrics use continuous scores without point adjustment. VUS uses 250 thresholds and a maximum tolerance equal to the input-window length.

The default `--score-mode mean` averages squared residuals over all channels and is shared by RS-Mamba and the matched Native control. The submitted paper's main-table Native Mamba row used a different channel aggregation (top three channel residuals). Request that aggregation explicitly with:

```bash
python train.py --dataset PSM --variant native --seed 2021 \
  --data-root ./data --score-mode topkmean --score-topk 3 --output ./outputs_top3
```

Use channel-mean scoring for the matched-control protocol and the explicit top-three option for the main-table Native Mamba scoring protocol.

### Output files

Each `outputs/<dataset>_<variant>_seed<seed>/` directory contains:

- `checkpoint.pt`: independent CPU snapshot of the lowest-validation-MSE weights.
- `resolved_config.json`: model, training, and scoring configuration.
- `environment.json`: installed versions and device type.
- `scores.npz`: validation scores, test scores, and test labels.
- `metrics.json`: AUC-ROC, AP, VUS-ROC, and VUS-PR with scoring metadata.

Recompute metrics without retraining:

```bash
python evaluate.py --scores outputs/PSM_rs_mamba_seed2021/scores.npz --window 96
```

## Score-diagnostic figures

```bash
python plot_score_diagnostics.py
```

This generates the density and autocorrelation plots from the included curve CSV files into `reproduced_figures/`. SMD is included in the autocorrelation diagnostic; the main training interface covers the eight datasets listed above.

## Attribution and license status

See [NOTICE.md](NOTICE.md) for third-party attribution. A project-wide license has not yet been selected; third-party components retain their respective terms.
