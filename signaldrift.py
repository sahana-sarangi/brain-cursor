import argparse
import re
from datetime import date

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import r2_score

import decode_cursor as dc
import kalman as kf

LAG = 1


def load_electrodes(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            t, cursor = f["t"][()].ravel(), f["cursor_pos"][()].T
            names = ["".join(map(chr, f[r][()].ravel())) for r in f["chan_names"][()].ravel()]
            cells = [[f[r][()].ravel() for r in column if "MATLAB_empty" not in f[r].attrs]
                     for column in f["spikes"][()].T]
    else:
        m = loadmat(path, variable_names=["t", "cursor_pos", "spikes", "chan_names"])
        t, cursor = m["t"].ravel(), m["cursor_pos"]
        names = [str(c.ravel()[0]) for c in m["chan_names"].ravel()]
        cells = [[c.ravel() for c in row] for row in m["spikes"]]
    return t, cursor, names, [np.concatenate(c) if c else np.array([]) for c in cells]


def load_day(path):
    t, cursor, names, spikes = load_electrodes(path)
    counts, vel, pos = dc.bin_session(t, cursor, spikes)
    states = np.hstack([pos[1:], vel])
    return names, counts[:len(counts) - LAG].astype(float), states[LAG:]


def train(counts, states):
    keep = counts.std(axis=0) > 0
    c_mean, s_mean = counts[:, keep].mean(axis=0), states.mean(axis=0)
    A, W, C, Q = kf.fit_model(states - s_mean, counts[:, keep] - c_mean)
    Q = Q + 0.01 * np.mean(np.diag(Q)) * np.eye(len(Q))
    return {"model": (A, W, C, Q), "keep": keep, "c_mean": c_mean, "s_mean": s_mean}


def score(decoder, counts, states):
    z = counts[:, decoder["keep"]] - decoder["c_mean"]
    guess = kf.decode(z, decoder["model"], np.zeros(states.shape[1])) + decoder["s_mean"]
    return np.array([r2_score(states[:, i], guess[:, i]) for i in (2, 3)])


def update_averages(decoder, counts):
    new_mean = counts[:, decoder["keep"]].mean(axis=0)
    return {**decoder, "c_mean": new_mean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="sessions, with the training day first")
    files = ap.parse_args().files

    days = [load_day(f) for f in files]
    shared = [n for n in days[0][0] if all(n in names for names, _, _ in days)]
    print(f"{len(shared)} electrodes are in every file\n")
    days = [(counts[:, [names.index(n) for n in shared]], states)
            for names, counts, states in days]
    dates = [date(int(d[:4]), int(d[4:6]), int(d[6:]))
             for d in (re.search(r"_(\d{8})_", f).group(1) for f in files)]

    first_counts, first_states = days[0]
    half = len(first_counts) // 2
    frozen = train(first_counts[:half], first_states[:half])

    results = {"frozen": [], "averages": [], "same-day": []}
    gaps = [(d - dates[0]).days for d in dates]
    print(f"{'days later':>10} {'minutes':>8}  {'decoder':<9} {'x':>7} {'y':>7} {'average':>8}")
    for gap, (counts, states) in zip(gaps, days):
        half = len(counts) // 2
        decoders = {"frozen": frozen}
        try:
            decoders["averages"] = update_averages(frozen, counts[:half])
        except NotImplementedError:
            pass
        decoders["same-day"] = train(counts[:half], states[:half])
        for name, decoder in decoders.items():
            x, y = score(decoder, counts[half:], states[half:])
            results[name].append((x + y) / 2)
            print(f"{gap:>10} {len(counts) * dc.BIN / 60:>8.1f}  {name:<9} "
                  f"{x:>7.3f} {y:>7.3f} {(x + y) / 2:>8.3f}")

    if not results["averages"]:
        print("\nupdate_averages isn't written yet, so it was skipped.")
    plt.figure(figsize=(8, 4.5))
    for name, values in results.items():
        if values:
            plt.plot(gaps, values, "o-", label=name)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.xlabel("days after training")
    plt.ylabel("average velocity R²")
    plt.legend()
    plt.tight_layout()
    plt.savefig("drift.png", dpi=130)
    print("Saved drift.png")


if __name__ == "__main__":
    main()