import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

import kalman as kf
import pairs
import signaldrift as sd


def steady_gain(A, W, C, Q):
    P, K = W.copy(), None
    for _ in range(10000):
        P = A @ P @ A.T + W
        new_K = np.linalg.solve(C @ P @ C.T + Q, C @ P).T
        P = (np.eye(len(P)) - new_K @ C) @ P
        if K is not None and np.abs(new_K - K).max() < 1e-13 * np.abs(new_K).max():
            return new_K
        K = new_K
    raise RuntimeError("the gain did not settle")


def write(path, *blocks):
    with open(path, "w") as f:
        for block in blocks:
            np.savetxt(f, np.atleast_2d(block), fmt="%.17g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", default="indy_20161005_06")
    name = ap.parse_args().session.removesuffix(".mat")

    _, counts, states = pairs.load(name)
    h = len(counts) // 2
    d = sd.train(counts[:h], states[:h])
    A, W, C, Q = d["model"]
    K = steady_gain(A, W, C, Q)
    M = (np.eye(len(A)) - K @ C) @ A

    test = counts[h:, d["keep"]]
    x, steady = np.zeros(len(A)), []
    for z in test - d["c_mean"]:
        x = M @ x + K @ z
        steady.append(x + d["s_mean"])
    steady = np.array(steady)
    full = kf.decode(test - d["c_mean"], d["model"], np.zeros(len(A))) + d["s_mean"]
    for label, guess in (("full filter", full), ("fixed gain", steady)):
        r2 = [r2_score(states[h:, i], guess[:, i]) for i in (2, 3)]
        print(f"{label:<12} x {r2[0]:.3f}  y {r2[1]:.3f}")

    out = Path("realtime")
    out.mkdir(exist_ok=True)
    write(out / "model.txt", np.array([len(A), test.shape[1]]), M, K, d["c_mean"], d["s_mean"])
    write(out / "counts.txt", np.array(test.shape), test)
    write(out / "expected.txt", np.array(steady.shape), steady)
    print("Saved model.txt, counts.txt and expected.txt in realtime/")


if __name__ == "__main__":
    main()