 #keep a best guess of the cursor's state and how unsure we are about that guess
#For every time slice we 1) predict by "moving" the guess forward using how cursors normally move, and then 2) update by correcting the guess using the spikes that just arrived

import numpy as np


def fit_model(states, counts):
    # Learn A, W, C, Q from training data
    A = np.linalg.lstsq(states[:-1], states[1:], rcond=None)[0].T
    err_s = states[1:] - states[:-1] @ A.T
    W = err_s.T @ err_s / len(err_s)

    C = np.linalg.lstsq(states, counts, rcond=None)[0].T
    err_c = counts - states @ C.T
    Q = err_c.T @ err_c / len(err_c)

    return A, W, C, Q


def predict(x, P, A, W):
    """
    Move the guess forward one slice before seeing any spikes

        new x = A x
        new P = A P A^T + W  (more uncertain, we don't know future)
    """
    new_x = A @ x
    new_P = A @ P @ A.T + W
    return new_x, new_P


def update(x, P, z, C, Q):
    """
    Correct the guess using this slice's spike counts z.

        S = C P C^T + Q    how uncertain the predicted spikes are
        K = P C^T S^-1       how much to trust the spikes
        new x = x + K (z - C x)   (z - C x) is surprise
        new P = (I - K C) P   uncertainty shrinks
    """
    CP = C @ P
    S = CP @ C.T + Q
    K = np.linalg.solve(S, CP).T
    innovation = z - C @ x
    new_x = x + K @ innovation
    I = np.eye(len(x))
    new_P = (I - K @ C) @ P
    return new_x, new_P

def decode(counts, model, x0):
    A, W, C, Q = model
    x, P = x0, W.copy()
    out = np.empty((len(counts), len(x0)))
    for i, z in enumerate(counts):
        x, P = predict(x, P, A, W)
        x, P = update(x, P, z, C, Q)
        out[i] = x
    return out
