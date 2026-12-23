"""Reference values for TabularRlReferenceTests (issue #2981).

A seeded transcript on a 5-state stochastic chain (state 5 terminal) is replayed through textbook implementations:
value iteration on the count-based empirical model (Sutton & Barto 2018, Sec. 4.4), n-step SARSA (S&B 2018, Sec. 7.2),
Watkins's Q(lambda) (S&B 1998, Fig. 7.14), LSTD-Q (Lagoudakis & Parr 2003, Fig. 5) and semi-gradient SARSA
(S&B 2018, Sec. 10.1). From the repository root, run:
python tools/reference-data/tabular_rl_reference.py > tests/AiDotNet.Tests/ReinforcementLearning/ReferenceData/tabular_rl_reference.json
"""
import json
import numpy as np

GAMMA, ALPHA, LAMBDA, N = 0.9, 0.3, 0.7, 3
NS, NA = 5, 2
PHI = np.array([[1.0, 0.0, 0.2], [0.8, 0.3, 0.1], [0.5, 0.6, 0.4], [0.2, 0.9, 0.3], [0.1, 0.4, 1.0]])


def transcript(seed=7, episodes=25):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(episodes):
        s = 0
        while True:
            a = int(rng.integers(2))
            u = rng.random()
            move = (1 if a == 1 else -1) if u < 0.75 else (0 if u < 0.85 else (-1 if a == 1 else 1))
            s2 = min(max(s + move, 0), 5)
            done = s2 == 5
            r = 1.0 if done else -0.01
            out.append((s, a, r, s2, done))
            s = s2
            if done:
                break
    return out


def value_iteration(tr):
    n = np.zeros((NS, NA)); rsum = np.zeros((NS, NA)); cnt = np.zeros((NS, NA, 6))
    for s, a, r, s2, d in tr:
        n[s, a] += 1; rsum[s, a] += r
        if not d:
            cnt[s, a, s2] += 1
    V = np.zeros(6)
    for _ in range(100000):
        Q = np.where(n > 0, (rsum + GAMMA * cnt @ V) / np.maximum(n, 1), 0.0)
        Vn = V.copy(); Vn[:NS] = Q.max(1)
        if np.abs(Vn - V).max() < 1e-13:
            V = Vn; break
        V = Vn
    Q = np.where(n > 0, (rsum + GAMMA * cnt @ V) / np.maximum(n, 1), 0.0)
    return V[:NS].tolist(), Q.argmax(1).tolist()


def nstep_sarsa(tr):
    Q = np.zeros((6, NA)); ep = []
    episodes = []
    for t in tr:
        ep.append(t)
        if t[4]:
            episodes.append(ep); ep = []
    for ep in episodes:
        T = len(ep)
        for tau in range(T):
            G = sum(GAMMA ** (i - tau) * ep[i][2] for i in range(tau, min(tau + N, T)))
            if tau + N < T:
                G += GAMMA ** N * Q[ep[tau + N][0], ep[tau + N][1]]
            s, a = ep[tau][0], ep[tau][1]
            Q[s, a] += ALPHA * (G - Q[s, a])
    return Q[:NS].tolist()


def watkins(tr):
    Q = np.zeros((6, NA)); e = np.zeros((6, NA))
    for i, (s, a, r, s2, d) in enumerate(tr):
        # Fig. 7.14: a' is the next action taken; a* = argmax_b Q(s', b) BEFORE this update (a' wins ties).
        # The traces are cut after the update iff a' is not greedy by that measure.
        cut = (not d) and i + 1 < len(tr) and Q[s2, tr[i + 1][1]] < Q[s2].max()
        target = r if d else r + GAMMA * Q[s2].max()
        delta = target - Q[s, a]
        e[s, a] += 1
        Q += ALPHA * delta * e
        e *= GAMMA * LAMBDA
        if d or cut:
            e[:] = 0
    return Q[:NS].tolist()


def lstdq(tr, w, reg=0.01):
    k = PHI.shape[1]
    def f(s, a):
        v = np.zeros(NA * k); v[a * k:(a + 1) * k] = PHI[s]; return v
    A = reg * np.eye(NA * k); b = np.zeros(NA * k)
    for s, a, r, s2, d in tr:
        p = f(s, a)
        nxt = np.zeros(NA * k) if d else f(s2, int(np.argmax(w @ PHI[s2])))
        A += np.outer(p, p - GAMMA * nxt); b += p * r
    return np.linalg.solve(A, b).reshape(NA, k)


def linear_sarsa(tr, alpha=0.1):
    W = np.zeros((NA, PHI.shape[1]))
    for i, (s, a, r, s2, d) in enumerate(tr):
        if d:
            target = r
        else:
            a2 = tr[i + 1][1]
            target = r + GAMMA * W[a2] @ PHI[s2]
        W[a] += alpha * (target - W[a] @ PHI[s]) * PHI[s]
    return W.tolist()


tr = transcript()
w0 = np.zeros((NA, PHI.shape[1]))
w1 = lstdq(tr, w0); w2 = lstdq(tr, w1)
V, pi = value_iteration(tr)
print(json.dumps({
    "phi": PHI.tolist(),
    "transitions": [[s, a, r, s2, int(d)] for s, a, r, s2, d in tr],
    "valueIteration": {"values": V, "policy": pi},
    "nStepSarsa": nstep_sarsa(tr),
    "watkins": watkins(tr),
    "lstdq": [w1.tolist(), w2.tolist()],
    "linearSarsa": linear_sarsa(tr),
}, indent=1))
