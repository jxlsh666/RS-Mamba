# Benchmark data

Download the prepared datasets linked by the [TAB authors](https://github.com/decisionintelligence/TAB). Data is not distributed here and remains subject to its original terms.

Filenames and case matter on Linux:

```text
data/
  GECCO/GECCO.csv, DETECT_META.csv
  CalIt2/CalIt2.csv, DETECT_META.csv
  SWAN/SWAN.csv, DETECT_META.csv
  MSL/MSL_train.npy, MSL_test.npy, MSL_test_label.npy
  PSM/train.csv, test.csv, test_label.csv
  PUMP/PUMP.csv, DETECT_META.csv
  CICIDS/CICIDS.csv, DETECT_META.csv
  DLR/DLR.csv, DETECT_META.csv
```

Each comma-separated filename belongs inside the dataset folder on that line. Data can remain outside this repository: pass `--data-root /path/to/dataset` to all commands.

## Fixed boundaries

The six long-form datasets require `DETECT_META.csv`; the release never infers the split from test labels. Metadata from the submitted artifact is included in `splits/<dataset>_DETECT_META.csv`. After placing the dataset files, run:

```bash
python prepare_data.py --data-root ./data --datasets GECCO CalIt2 SWAN PUMP CICIDS DLR
```

Existing metadata is preserved. Lengths and boundaries are validated during loading. A length mismatch means the data version needs checking, not that the split should be silently adjusted.

## Formats and preprocessing

- Long-form CSVs have `date,data,cols` columns. Each channel occupies one contiguous group; channel lengths match. The `label` channel contains binary anomaly labels.
- PSM CSVs have an index/timestamp as their first column, followed by features. `test_label.csv` also starts with its index.
- MSL arrays are time-by-channel matrices with one label per test timestamp.
- NaNs are replaced with zero before scaling, matching the submitted implementation.
- The reference is split chronologically: first 80% for fitting/training, last 20% for validation. Standardization is fitted on the first 80% only and applied unchanged to validation and test.
- Windows have stride one and never cross the train/validation boundary. Checkpoints use validation reconstruction loss; test labels are used for final metrics.

Raw data is ignored by Git. Split metadata does not replace the dataset download.
