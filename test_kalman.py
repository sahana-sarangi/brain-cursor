import numpy as np

import kalman as kf


def simulate(T=20000, seed=1):
    rng = np.random.default_rng(seed)
    A = np.array([[0.95, 0.20], [-0.10, 0.90]])
    C = np.array([[1.0, 0.0], [0.5, -1.0], [0.0, 2.0]])
    W, Q = np.diag([0.10, 0.20]), np.diag([1.0, 2.0, 1.5])
    x, X = np.zeros(2), np.empty((T, 2))
    for t in range(T):
        x = A @ x + rng.multivariate_normal([0, 0], W)
        X[t] = x
    return X, X @ C.T + rng.multivariate_normal(np.zeros(3), Q, T), (A, W, C, Q)


def test_predict():
    x, P = kf.predict(np.array([1.0, 2.0]), np.eye(2),
                      np.array([[1.0, 0.5], [0.0, 1.0]]), 0.1 * np.eye(2))
    np.testing.assert_allclose(x, [2.0, 2.0])
    np.testing.assert_allclose(P, [[1.35, 0.5], [0.5, 1.1]])


def test_update():
    x, P = kf.update(np.array([0.0]), np.eye(1), np.array([2.0]), np.eye(1), np.eye(1))
    np.testing.assert_allclose(x, [1.0])
    np.testing.assert_allclose(P, [[0.5]])


def test_update_with_more_neurons_than_states():
    C = np.array([[1.0], [1.0], [1.0]])
    x, P = kf.update(np.array([0.0]), np.eye(1), np.array([4.0, 4.0, 4.0]), C, np.eye(3))
    np.testing.assert_allclose(x, [3.0])
    np.testing.assert_allclose(P, [[0.25]])


def test_fit_model():
    X, Z, truth = simulate()
    for name, got, want in zip("AWCQ", kf.fit_model(X, Z), truth):
        np.testing.assert_allclose(got, want, atol=0.08, err_msg=f"{name} is off")


def test_filter_beats_spikes_alone():
    X, Z, truth = simulate(T=3000, seed=2)
    filtered = kf.decode(Z, truth, np.zeros(2))
    spikes_only = Z @ np.linalg.pinv(truth[2]).T
    assert np.mean((filtered - X) ** 2) < 0.6 * np.mean((spikes_only - X) ** 2)


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("PASS ", name)
            except NotImplementedError as e:
                failed += 1
                print("TODO ", name, f"(needs {e})")
            except Exception as e:
                failed += 1
                print("FAIL ", name, "\n", e)
    print("\nAll passed!" if not failed else f"\n{failed} left to go")
    raise SystemExit(bool(failed))
