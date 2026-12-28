"""
decode cursor movement from brain recordings.

pip install numpy h5py scipy scikit-learn matplotlib
python decode_cursor.py --demo
data at: python decode_cursor.py indy_20161005_06.mat

https://zenodo.org/record/3854034
"""
import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

BIN = 0.064        # seconds per time slice
HISTORY = 5        # slices of spikes used per prediction (current one + 4 before it)
TRAIN_PART = 0.8   # first 80% of the recording trains the model, the rest tests it


def load_session(path):
    spikes = []
    if h5py.is_hdf5(path):                      # newer MATLAB files (v7.3)
        with h5py.File(path, "r") as f:
            t = f["t"][()].ravel()
            cursor = f["cursor_pos"][()].T      # h5py reads MATLAB arrays transposed
            for unit in f["spikes"][()][1:]:    # skip unit 0: unsorted leftovers
                for ref in unit:
                    cell = f[ref]
                    if "MATLAB_empty" not in cell.attrs:
                        spikes.append(cell[()].ravel())
    else:                                       # older MATLAB files
        m = loadmat(path, variable_names=["t", "cursor_pos", "spikes"])
        t, cursor = m["t"].ravel(), m["cursor_pos"]
        spikes = [c.ravel() for c in m["spikes"][:, 1:].ravel()]
    return t, cursor, [s for s in spikes if s.size]


def bin_session(t, cursor, spikes):
    edges = np.arange(t[0], t[-1], BIN)
    counts = np.column_stack([np.histogram(s, edges)[0] for s in spikes])
    pos = np.column_stack([np.interp(edges, t, cursor[:, i]) for i in range(2)])
    return counts, np.diff(pos, axis=0) / BIN, pos


def add_history(counts):
    n = len(counts)
    return np.hstack([counts[HISTORY - 1 - lag: n - lag] for lag in range(HISTORY)])


def make_demo(path, seconds=300, n_neurons=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 0.004)
    freqs, phases = rng.uniform(0.1, 0.8, (2, 6)), rng.uniform(0, 6.28, (2, 6))
    pos = np.stack([(12 * np.sin(6.28 * f[:, None] * t + p[:, None])).sum(0)
                    for f, p in zip(freqs, phases)], axis=1)
    vel = np.gradient(pos, t, axis=0)
    with h5py.File(path, "w") as f:
        f["t"], f["cursor_pos"] = t[None, :], pos.T
        refs = f.create_dataset("spikes", (3, n_neurons), dtype=h5py.ref_dtype)
        for n in range(n_neurons):
            angle = rng.uniform(0, 6.28)        # each neuron "likes" one direction
            drive = vel @ [np.cos(angle), np.sin(angle)] / vel.std()
            fired = rng.random(t.size) < np.clip(10 + 5 * drive, 0, None) * 0.004
            for u in range(3):
                name = f"cells/{u}_{n}"
                if u == 1:
                    f[name] = t[fired][None, :]
                else:
                    f[name] = np.zeros(2, dtype="uint64")
                    f[name].attrs["MATLAB_empty"] = 1
                refs[u, n] = f[name].ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--demo", action="store_true", help="use made-up data")
    args = ap.parse_args()
    if args.demo:
        args.file = "demo_session.mat"
        make_demo(args.file)
    if not args.file:
        ap.error("give a .mat file, or use --demo")

    t, cursor, spikes = load_session(args.file)
    counts, vel, pos = bin_session(t, cursor, spikes)
    X, y = add_history(counts), vel[HISTORY - 1:]
    start = pos[HISTORY - 1:-1]
    print(f"{len(spikes)} neurons, {len(X)} time slices, {(t[-1] - t[0]) / 60:.1f} minutes")

    cut = int(len(X) * TRAIN_PART)
    test = slice(cut + HISTORY, None)
    scaler = StandardScaler().fit(X[:cut])
    model = Ridge(alpha=100.0).fit(scaler.transform(X[:cut]), y[:cut])
    pred = model.predict(scaler.transform(X[test]))
    real = y[test]
    for i, axis in enumerate("xy"):
        print(f"R^2 for {axis} velocity: {r2_score(real[:, i], pred[:, i]):.3f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    n = min(int(20 / BIN), len(real))
    sec = np.arange(n) * BIN
    a.plot(sec, real[:n, 0], label="real")
    a.plot(sec, pred[:n, 0], label="decoded")
    a.set(xlabel="time (s)", ylabel="x velocity (mm/s)", title="Velocity")
    a.legend()
    k, p0 = min(int(3 / BIN), len(real)), start[test][0]
    for v, name in ((real, "real"), (pred, "decoded")):
        path = p0 + np.vstack([[0, 0], np.cumsum(v[:k] * BIN, axis=0)])
        b.plot(path[:, 0], path[:, 1], label=name)
    b.set(xlabel="x (mm)", ylabel="y (mm)", title="Cursor path, 3 seconds")
    b.set_aspect("equal", adjustable="datalim")
    b.legend()
    fig.tight_layout()
    fig.savefig("decoded.png", dpi=130)
    print("Saved decoded.png")


if __name__ == "__main__":
    main()
