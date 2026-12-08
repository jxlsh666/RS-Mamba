#!/usr/bin/env python
"""Train and evaluate RS-Mamba or its matched Native Mamba control."""

from __future__ import annotations

import argparse
import json
import platform
import random
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from rsmamba.data import make_splits
from rsmamba.metrics import RangeAwareMetricor
from rsmamba.model import Model


DATASETS = ("GECCO", "CalIt2", "SWAN", "MSL", "PSM", "PUMP", "CICIDS", "DLR")
WINDOWS = {
    "GECCO": 96, "CalIt2": 100, "SWAN": 96, "MSL": 96,
    "PSM": 96, "PUMP": 100, "CICIDS": 100, "DLR": 100,
}
BATCHES = {
    "GECCO": 256, "CalIt2": 256, "SWAN": 256, "MSL": 192,
    "PSM": 256, "PUMP": 160, "CICIDS": 256, "DLR": 256,
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def model_config(channels: int, window: int, variant: str):
    del window
    common = dict(
        enc_in=channels, dropout=0.1, force_slow_scan=0,
        v20_d_model=64, v20_d_state=16, v20_d_conv=4, v20_expand=2,
        v20_regime_features="raw",
        v20_num_regimes=6, v20_state_dim=16, v20_regime_hidden=64,
        v20_regime_temperature=1.0, v20_param_router=True,
        v20_param_router_hidden=16, v20_param_router_init_std=0.001,
        v20_s_proj_dt_init_std=0.001, v20_s_proj_B_init_std=0.001,
        v20_s_proj_C_init_std=0.001, v20_lambda_balance=0.01,
        v20_lambda_smooth=0.001, v20_lambda_entropy=0.001,
        v20_entropy_min_ratio=0.20, v20_entropy_max_ratio=0.95,
    )
    if variant == "native":
        common.update(
            v20_regime_features="none", v20_param_router=False,
            v20_lambda_balance=0.0, v20_lambda_smooth=0.0,
            v20_lambda_entropy=0.0,
        )
    return SimpleNamespace(**common)


def snapshot_state(model):
    """Keep an independent CPU copy, including when training itself uses CPU."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def point_scores(model, loader, device, length: int, with_labels: bool,
                 score_mode="mean", score_topk=3):
    if score_mode not in {"mean", "topkmean"} or score_topk < 1:
        raise ValueError("Invalid channel aggregation configuration")
    sums = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.int64)
    labels = np.zeros(length, dtype=np.int8) if with_labels else None
    cursor = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if with_labels:
                x, y = batch
            else:
                x, y = batch, None
            x = x.float().to(device)
            reconstruction = model(x, None, None, None)
            residuals = (x - reconstruction).square()
            if score_mode == "topkmean":
                residuals = residuals.topk(min(score_topk, x.shape[-1]), dim=-1).values
            scores = residuals.mean(dim=-1).cpu().numpy()
            y_np = None if y is None else y.numpy()
            for row in range(len(scores)):
                start = cursor + row
                stop = start + scores.shape[1]
                sums[start:stop] += scores[row]
                counts[start:stop] += 1
                if labels is not None:
                    labels[start:stop] = np.maximum(labels[start:stop], y_np[row])
            cursor += len(scores)
    if np.any(counts == 0):
        raise RuntimeError("Sliding-window reduction left uncovered timestamps")
    reduced = (sums / counts).astype(np.float32)
    return (reduced, labels) if with_labels else reduced


def train(args):
    if args.epochs < 1 or args.patience < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, patience, and learning-rate must be positive")
    if args.workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        raise ValueError("workers must be nonnegative and batch-size must be positive")
    if args.score_topk < 1:
        raise ValueError("score-topk must be positive")
    output = Path(args.output) / f"{args.dataset}_{args.variant}_seed{args.seed}"
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Run directory already contains files: {output}; use a new --output or --overwrite")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    window = WINDOWS[args.dataset]
    splits = make_splits(args.dataset, args.data_root, window)
    batch_size = args.batch_size or BATCHES[args.dataset]
    train_loader = DataLoader(
        splits["train"], batch_size=batch_size, shuffle=True,
        num_workers=args.workers, drop_last=False,
    )
    val_loader = DataLoader(
        splits["validation"], batch_size=batch_size, shuffle=False,
        num_workers=args.workers, drop_last=False,
    )
    test_loader = DataLoader(
        splits["test"], batch_size=batch_size, shuffle=False,
        num_workers=args.workers, drop_last=False,
    )

    config = model_config(splits["channels"], window, args.variant)
    config.force_slow_scan = args.scan_backend == "reference"
    model = Model(config).to(device)
    if args.scan_backend == "cuda" and (device.type != "cuda" or model.mamba._fast_scan_fn is None):
        raise RuntimeError("--scan-backend cuda requires a CUDA GPU and a working mamba-ssm installation")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    use_amp = device.type == "cuda"
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        for x in train_loader:
            x = x.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                reconstruction = model(x, None, None, None)
                loss, _ = model.compute_loss(reconstruction, x, None, training=True)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became non-finite")
            loss.backward()
            optimizer.step()

        val_sum, val_count = 0.0, 0
        model.eval()
        with torch.no_grad():
            for x in val_loader:
                x = x.float().to(device)
                reconstruction = model(x, None, None, None)
                loss = (x - reconstruction).square().mean()
                val_sum += float(loss) * len(x)
                val_count += len(x)
        val_loss = val_sum / val_count
        if not np.isfinite(val_loss):
            raise RuntimeError("Validation loss became non-finite")
        print(f"epoch={epoch + 1} validation_mse={val_loss:.8f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = snapshot_state(model)
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)

    validation_scores = point_scores(
        model, val_loader, device, len(splits["validation"].values), False,
        args.score_mode, args.score_topk,
    )
    test_scores, test_labels = point_scores(
        model, test_loader, device, splits["test_length"], True,
        args.score_mode, args.score_topk,
    )
    if len(np.unique(test_labels)) != 2 or not np.all(np.isfinite(test_scores)):
        raise ValueError("Evaluation requires finite scores and both normal and anomalous test labels")
    auc_roc = float(roc_auc_score(test_labels, test_scores))
    vus_roc, vus_pr = RangeAwareMetricor().range_auc_volume_opt(
        test_labels, test_scores, window_size=window, num_thresholds=250
    )

    output.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output / "checkpoint.pt")
    np.savez_compressed(
        output / "scores.npz", validation_scores=validation_scores,
        test_scores=test_scores, labels=test_labels,
    )
    result = {
        "dataset": args.dataset, "variant": args.variant, "seed": args.seed,
        "AUC_ROC": auc_roc, "VUS_ROC": float(vus_roc),
        "AP": float(average_precision_score(test_labels, test_scores)),
        "VUS_PR": float(vus_pr),
        "best_validation_mse": best_loss, "window": window,
        "batch_size": batch_size, "epochs_completed": epoch + 1,
        "score_mode": args.score_mode, "score_topk": args.score_topk,
        "num_thresholds": 250,
        "scan_backend": "cuda" if device.type == "cuda" and model.mamba._fast_scan_fn is not None and not config.force_slow_scan else "reference",
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    resolved = dict(vars(config), dataset=args.dataset, variant=args.variant,
                    window=window, seed=args.seed, learning_rate=args.learning_rate,
                    patience=args.patience, max_epochs=args.epochs, batch_size=batch_size,
                    score_mode=args.score_mode, score_topk=args.score_topk)
    (output / "resolved_config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda, "device_type": device.type}
    for name in ("numpy", "pandas", "scikit-learn", "mamba-ssm"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    (output / "environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--variant", choices=("rs_mamba", "native"), default="rs_mamba")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="./outputs")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--scan-backend", choices=("auto", "reference", "cuda"), default="auto")
    parser.add_argument("--score-mode", choices=("mean", "topkmean"), default="mean")
    parser.add_argument("--score-topk", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing files in an existing run directory")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
