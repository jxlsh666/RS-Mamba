"""Recompute ranking metrics from saved point-level scores without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from rsmamba.metrics import RangeAwareMetricor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--window", required=True, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    with np.load(args.scores, allow_pickle=False) as saved:
        labels = np.asarray(saved["labels"]).reshape(-1)
        scores = np.asarray(saved["test_scores"]).reshape(-1)
    if len(labels) != len(scores) or len(np.unique(labels)) != 2:
        raise ValueError("Scores and binary labels must align and include both classes")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be binary and scores must be finite")
    vus_roc, vus_pr = RangeAwareMetricor().range_auc_volume_opt(labels, scores, args.window, 250)
    result = {"AUC_ROC": float(roc_auc_score(labels, scores)),
              "AP": float(average_precision_score(labels, scores)),
              "VUS_ROC": vus_roc, "VUS_PR": vus_pr,
              "window": args.window, "num_thresholds": 250}
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
