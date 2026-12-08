"""Smoke test semua loader: cetak shape + 3 kolom pertama tiap dataset."""

import traceback
import pandas as pd

from loaders import (
    load_beef, load_explosives, load_fruit_sample, load_polymer,
    load_nh3h2, load_staircase, load_pork, load_calibration,
)

LOADERS = [
    ("Beef",         load_beef),
    ("Explosives",   load_explosives),
    ("Fruit",        load_fruit_sample),
    ("Polymer",      load_polymer),
    ("NH3H2",        load_nh3h2),
    ("Staircase",    load_staircase),
    ("Pork",         load_pork),
    ("Calibration",  load_calibration),
]

REQUIRED_KEYS = [
    "dataset_name", "data", "x_axis_name", "x_axis_unit",
    "fs_or_dv", "gas_channels", "env_channels", "labels", "provenance",
]


def main() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 8)

    for name, fn in LOADERS:
        print("=" * 78)
        print(f"[{name}]  →  {fn.__name__}()")
        try:
            rec = fn()
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            continue

        missing = [k for k in REQUIRED_KEYS if k not in rec]
        if missing:
            print(f"  ⚠ KEYS HILANG: {missing}")

        df: pd.DataFrame = rec["data"]
        print(f"  dataset_name    : {rec['dataset_name']}")
        print(f"  data.shape      : {df.shape}")
        print(f"  x_axis          : {rec['x_axis_name']!r} ({rec['x_axis_unit']})")
        print(f"  fs_or_dv        : {rec['fs_or_dv']!r}")
        print(f"  gas_channels    : {len(rec['gas_channels'])} -> {rec['gas_channels'][:3]}")
        print(f"  env_channels    : {len(rec['env_channels'])} -> {rec['env_channels'][:3]}")
        print(f"  labels[:3]      : {rec['labels'][:3] if len(rec['labels']) else []}")
        print(f"  provenance.keys : {list(rec['provenance'].keys())}")
        if "blocks" in rec["provenance"]:
            print(f"  BLOCK flags     : {rec['provenance']['blocks']}")

        print("  --- 3 kolom pertama (head 3) ---")
        print(df.iloc[:3, :3].to_string())

    print("=" * 78)
    print("Selesai.")


if __name__ == "__main__":
    main()