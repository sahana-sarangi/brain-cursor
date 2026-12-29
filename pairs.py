import argparse
import csv
import re
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import signaldrift as sd

CACHE = Path("cache")
GROUPS = [("same day", 0, 0), ("1 day", 1, 1), ("2-7 days", 2, 7),
          ("8-31 days", 8, 31), ("over 31 days", 32, 10000)]


def load(name):
    saved = CACHE / f"{name}.npz"
    if not saved.exists():
        print("reading", name)
        electrodes, counts, states = sd.load_day(f"{name}.mat")
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(saved, electrodes=electrodes, counts=counts, states=states)
    with np.load(saved) as d:
        return list(d["electrodes"]), d["counts"], d["states"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="sessions to use (default: all in this folder)")
    given = ap.parse_args().files
    found = given or [*Path(".").glob("indy_*.mat"), *CACHE.glob("indy_*.npz")]
    names = sorted({Path(f).stem for f in found})
    if len(names) < 2:
        ap.error("need at least two sessions")

    days = {n: load(n) for n in names}
    shared = [e for e in days[names[0]][0] if all(e in d[0] for d in days.values())]
    print(f"{len(names)} sessions, {len(shared)} shared electrodes")

    halves, decoders, when = {}, {}, {}
    for n, (electrodes, counts, states) in days.items():
        counts = counts[:, [electrodes.index(e) for e in shared]]
        h = len(counts) // 2
        halves[n] = counts[:h], counts[h:], states[h:]
        decoders[n] = sd.train(counts[:h], states[:h])
        d = re.search(r"_(\d{8})_", n).group(1)
        when[n] = date(int(d[:4]), int(d[4:6]), int(d[6:]))

    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            calibration, counts, states = halves[b]
            best = sd.score(decoders[b], counts, states).mean()
            frozen = sd.score(decoders[a], counts, states).mean()
            updated = sd.update_averages(decoders[a], calibration)
            averages = sd.score(updated, counts, states).mean()
            rows.append([a, b, (when[b] - when[a]).days, best, frozen, averages])

    with open("pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trained_on", "tested_on", "days_apart", "same_day", "frozen", "averages"])
        w.writerows([*r[:3], *(f"{v:.3f}" for v in r[3:])] for r in rows)

    gap = np.array([r[2] for r in rows])
    best, frozen, averages = np.array([r[3:] for r in rows]).T
    print(f"\nmedian loss compared with a decoder trained that day\n"
          f"{'gap':<14}{'pairs':>6}{'frozen':>9}{'averages':>10}")
    for label, low, high in GROUPS:
        m = (gap >= low) & (gap <= high)
        if m.any():
            print(f"{label:<14}{m.sum():>6}{np.median((best - frozen)[m]):>9.3f}"
                  f"{np.median((best - averages)[m]):>10.3f}")
    later = gap > 0
    if later.any():
        helped = (averages > frozen)[later].sum()
        print(f"\nupdating averages helped in {helped} of {later.sum()} pairs on different days")

    plt.figure(figsize=(8, 4.5))
    plt.scatter(gap, best - frozen, label="frozen")
    plt.scatter(gap, best - averages, label="averages", marker="^")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.xscale("symlog", linthresh=1)
    plt.xlim(-0.1, max(gap.max() * 1.5, 2))
    ticks = [t for t in (0, 1, 3, 7, 30, 120) if t <= gap.max() * 1.5]
    plt.xticks(ticks, ticks)
    plt.xlabel("days between training and testing")
    plt.ylabel("R² lost")
    plt.legend()
    plt.tight_layout()
    plt.savefig("pairs.png", dpi=130)
    print("Saved pairs.csv and pairs.png")


if __name__ == "__main__":
    main()