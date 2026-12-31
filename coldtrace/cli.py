"""Command line: python -m coldtrace configs/literature.json -o results/grid.csv"""
from __future__ import annotations

import argparse

from .experiment import run_grid, write_csv
from .params import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulate attacks and defences on a connected fridge.")
    ap.add_argument("config", help="JSON config file")
    ap.add_argument("-o", "--out", default="results/grid.csv", help="output CSV")
    args = ap.parse_args(argv)
    rows, _ = run_grid(load_config(args.config))
    write_csv(rows, args.out)
    w = max(len(r["scenario"]) for r in rows)
    print(f"{'scenario':<{w}}  {'defence':<20} food_h  degh   int")
    for r in rows:
        print(f"{r['scenario']:<{w}}  {r['defence']:<20} {r['food_h_above_limit']:6.2f} "
              f"{r['food_degh_above_limit']:6.1f} {r['interventions']:4d}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
