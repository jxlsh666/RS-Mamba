"""Check dataset files and copy submitted fixed split metadata if absent."""
import argparse
import shutil
from pathlib import Path

from rsmamba.data import LONG_FORM_DATASETS, make_splits
from train import DATASETS, WINDOWS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--validate", action="store_true", help="Read full arrays and validate splits")
    args = parser.parse_args()
    templates = Path(__file__).resolve().parent / "data" / "splits"
    for name in args.datasets:
        folder = args.data_root / name
        if name in LONG_FORM_DATASETS:
            names = [f"{name}.csv"]
        elif name == "PSM":
            names = ["train.csv", "test.csv", "test_label.csv"]
        else:
            names = ["MSL_train.npy", "MSL_test.npy", "MSL_test_label.npy"]
        missing = [str(folder / item) for item in names if not (folder / item).is_file()]
        if missing:
            raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing))
        if name in LONG_FORM_DATASETS:
            target = folder / "DETECT_META.csv"
            if not target.exists():
                shutil.copyfile(templates / f"{name}_DETECT_META.csv", target)
                print(f"{name}: installed fixed split metadata")
            else:
                print(f"{name}: preserving existing split metadata")
        if args.validate:
            splits = make_splits(name, args.data_root, WINDOWS[name])
            print(f"{name}: channels={splits['channels']}, "
                  f"train_windows={len(splits['train'])}, validation_windows={len(splits['validation'])}, "
                  f"test_windows={len(splits['test'])}")
        else:
            print(f"{name}: required input files found")


if __name__ == "__main__":
    main()
