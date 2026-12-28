import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import decode_cursor as dc
import kalman as kf


def run_kalman(counts, states, train, test):
    """Fit on the train slices, decode the test slices, return states and ms per slice."""
    keep = counts[train].std(axis=0) > 0             # a silent neuron would break the math
    counts = counts[:, keep]
    s_mean, c_mean = states[train].mean(axis=0), counts[train].mean(axis=0)
    A, W, C, Q = kf.fit_model(states[train] - s_mean, counts[train] - c_mean)
    # Inputs with identical counts make Q impossible to invert. Adding a little extra
    # noise to every input (1% of the average) fixes that and barely changes the rest.
    Q = Q + 0.01 * np.mean(np.diag(Q)) * np.eye(len(Q))
    model = A, W, C, Q
    began = time.perf_counter()
    decoded = kf.decode(counts[test] - c_mean, model, np.zeros(4)) + s_mean
    return decoded, (time.perf_counter() - began) / len(decoded) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--demo", action="store_true", help="use made-up data")
    ap.add_argument("--lag", type=int, default=0, choices=range(dc.HISTORY),
                    help="slices between a spike and the movement it is matched with")
    ap.add_argument("--tune", action="store_true", help="try every lag on training data only")
    args = ap.parse_args()
    if args.demo:
        args.file = "demo_session.mat"
        dc.make_demo(args.file)
    if not args.file:
        ap.error("give a .mat file, or use --demo")

    counts, vel, pos = dc.bin_session(*dc.load_session(args.file))
    H = dc.HISTORY
    X = dc.add_history(counts)                       # simple decoder: recent slices
    lagged = [counts[H - 1 - g: len(counts) - g].astype(float) for g in range(H)]
    vel = vel[H - 1:]
    states = np.hstack([pos[H:], vel])               # state at the end of each slice
    cut = int(len(vel) * dc.TRAIN_PART)
    train, test = slice(0, cut), slice(cut + H, None)

    if args.tune:
        # Choose the lag inside the training data, so the test data stays unseen.
        inner = int(cut * dc.TRAIN_PART)
        fit, check = slice(0, inner), slice(inner + H, cut)
        for g in range(H):
            guess, _ = run_kalman(lagged[g], states, fit, check)
            sx, sy = (r2_score(vel[check][:, i], guess[:, 2 + i]) for i in range(2))
            print(f"lag {g} ({g * dc.BIN * 1000:3.0f} ms): "
                  f"x {sx:.3f}  y {sy:.3f}  average {(sx + sy) / 2:.3f}")
        return

    scaler = StandardScaler().fit(X[train])
    ridge = Ridge(alpha=100.0).fit(scaler.transform(X[train]), vel[train])
    linear = ridge.predict(scaler.transform(X[test]))

    decoded, per_slice = run_kalman(lagged[args.lag], states, train, test)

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