import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import decode_cursor as dc
import kalman as kf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--demo", action="store_true", help="use made-up data")
    args = ap.parse_args()
    if args.demo:
        args.file = "demo_session.mat"
        dc.make_demo(args.file)
    if not args.file:
        ap.error("give a .mat file, or use --demo")

    counts, vel, pos = dc.bin_session(*dc.load_session(args.file))
    H = dc.HISTORY
    X = dc.add_history(counts)                       # simple decoder: recent slices
    counts, vel = counts[H - 1:].astype(float), vel[H - 1:]
    states = np.hstack([pos[H:], vel])               # state at the end of each slice
    cut = int(len(vel) * dc.TRAIN_PART)
    train, test = slice(0, cut), slice(cut + H, None)

    scaler = StandardScaler().fit(X[train])
    ridge = Ridge(alpha=100.0).fit(scaler.transform(X[train]), vel[train])
    linear = ridge.predict(scaler.transform(X[test]))

    keep = counts[train].std(axis=0) > 0             # a silent neuron would break the math
    counts = counts[:, keep]
    s_mean, c_mean = states[train].mean(axis=0), counts[train].mean(axis=0)
    model = kf.fit_model(states[train] - s_mean, counts[train] - c_mean)
    began = time.perf_counter()
    decoded = kf.decode(counts[test] - c_mean, model, np.zeros(4)) + s_mean
    per_slice = (time.perf_counter() - began) / len(decoded) * 1000

    real = vel[test]
    print(f"{'R^2':<16}{'x velocity':>12}{'y velocity':>12}")
    for name, guess in (("linear", linear), ("Kalman filter", decoded[:, 2:])):
        scores = [r2_score(real[:, i], guess[:, i]) for i in range(2)]
        print(f"{name:<16}{scores[0]:>12.3f}{scores[1]:>12.3f}")
    print(f"Kalman filter: {per_slice:.3f} ms per {dc.BIN * 1000:.0f} ms slice, on average")

    n = min(int(20 / dc.BIN), len(real))
    sec = np.arange(n) * dc.BIN
    plt.figure(figsize=(11, 4.5))
    for v, name in ((real, "real"), (linear, "linear"), (decoded[:, 2:], "Kalman filter")):
        plt.plot(sec, v[:n, 0], label=name)
    plt.xlabel("time (s)")
    plt.ylabel("x velocity (mm/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("compare.png", dpi=130)
    print("Saved compare.png")


if __name__ == "__main__":
    main()
